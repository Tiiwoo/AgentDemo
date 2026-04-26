"""自定义 SQLite Checkpointer —— 学习用实现。

LangGraph 的 checkpointer 接口定义在 `langgraph.checkpoint.base.BaseCheckpointSaver`。
本文件演示如何把一个 agent 的 state 快照持久化到本地 SQLite 数据库文件。

设计要点：
- 两张表：checkpoints（快照本体）+ writes（中间写入，崩溃恢复用）
- 序列化复用父类注入的 self.serde（默认 JsonPlusSerializer），
  它能正确处理 LangChain message、dict 等复杂对象。
- 单连接 + threading.Lock 串行化访问，简单够用。
- 只实现同步方法；异步方法由基类默认用线程池兜底。
"""

# 从 __future__ 导入 annotations，以便在类型注解中使用未定义的类型名，
# 避免在 Python 3.9 及更早版本中出现 NameError。
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)


# 从 BaseCheckpointSaver 继承而来
class SimpleSqliteSaver(BaseCheckpointSaver):
    """把 checkpoint 存到本地 SQLite 文件的 saver 实现。

    这里的 "Saver" 是 LangGraph 生态里的历史命名；传给 agent 时仍然作为
    `checkpointer` 使用，不代表 Checkpointer 之外还有另一层存储。

    用法：
        saver = SimpleSqliteSaver("data/checkpoints.db")
        agent = create_agent(..., checkpointer=saver)
    """

    # __init__ 是构造函数，self 是关键字，代表这个 class 对象，
    # db_path 是传入的参数，用于指定 SQLite 数据库文件的路径，| 是 str 或 Path (python3.10+语法)
    # None 代表函数没有返回值
    def __init__(self, db_path: str | Path) -> None:
        # 调父类 __init__：父类会把 self.serde（默认 JsonPlusSerializer）注入进来。
        # 我们后面所有的序列化/反序列化都通过 self.serde 走，避免自己写复杂逻辑。
        # 调用父类的构造函数，初始化父类构造逻辑
        super().__init__()

        # 构造 Path 这个对象，Path 对象是 Python 中用于操控路径文件等，并且创建对应文件目录
        self.db_path = Path(db_path)
        # 父目录可能不存在（比如 data/ 还没建），先创好
        # parent 是获取到这个 Path 对象的父目录
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # check_same_thread=False：允许跨线程使用同一个连接。
        # 代价是必须自己加锁保证串行写入，否则 SQLite 会报错或数据损坏。
        # 打开一个 sqlite db 的连接对象
        # _xxx 这样的属性或者方法是代表是这个 Python 类对象的私有属性或方法，外部不应该直接访问
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        # 用于线程安全的锁，防止并发写入时数据损坏
        self._lock = threading.Lock()

        # 首次使用时建表（IF NOT EXISTS，幂等，重复调用无副作用）
        self._setup()

    # ------------------------------------------------------------------
    # 内部辅助函数，用于创建表结构
    # ------------------------------------------------------------------
    def _setup(self) -> None:
        """创建表结构。"""
        with self._lock:
            self._conn.executescript(
                """
                -- checkpoints 表：每一行是一个完整的 state 快照
                CREATE TABLE IF NOT EXISTS checkpoints (
                    thread_id            TEXT NOT NULL,             -- 业务层会话 ID
                    checkpoint_ns        TEXT NOT NULL DEFAULT '',  -- 命名空间（subgraph 用）
                    checkpoint_id        TEXT NOT NULL,             -- 快照自身 ID（ULID，字典序=时间序）
                    parent_checkpoint_id TEXT,                      -- 上一个快照 ID，串成链
                    checkpoint_type      TEXT,                      -- serde 序列化器写入的类型标记
                    checkpoint_blob      BLOB,                      -- 序列化后的 checkpoint 主体
                    metadata_type        TEXT,                      -- metadata 的类型标记
                    metadata_blob        BLOB,                      -- 序列化后的 metadata
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                );

                -- writes 表：记录某一步的"中间写入"，用于崩溃恢复
                -- 节点产生的输出会先通过 put_writes 落盘，再合并进下一个 checkpoint。
                CREATE TABLE IF NOT EXISTS writes (
                    thread_id     TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,           -- 关联到哪个 checkpoint
                    task_id       TEXT NOT NULL,           -- 哪个任务（节点）产生的
                    idx           INTEGER NOT NULL,        -- 同一个 task 内的写入顺序
                    channel       TEXT NOT NULL,           -- 写到 state 的哪个字段
                    value_type    TEXT,
                    value_blob    BLOB,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                );

                -- 按 thread 取最新 checkpoint 是高频操作，加索引
                CREATE INDEX IF NOT EXISTS idx_checkpoints_thread
                    ON checkpoints (thread_id, checkpoint_ns, checkpoint_id DESC);
                """
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # put：写入一个完整的 checkpoint 快照
    # ------------------------------------------------------------------
    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """LangGraph 在每一步执行结束后调用，存这一步产生的快照。

        返回值是"更新后的 config"，里面带上新写入的 checkpoint_id，
        LangGraph 会把它作为下一步的 parent_config。
        """
        # 对 dict 调用 ["xxx"] 语法获取值，如果不存在会抛出 KeyError
        # 如果是 .get("xxx")，如果不存在会返回 None，不会抛出异常，这里是 thread_id 一定存在，所以可以放心使用
        # checkpoint_ns 是命名空间，用于区分不同的 checkpoint 集合，默认为空字符串
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")

        # checkpoint 本身带 id；父 checkpoint 的 id 在传入的 config 里
        checkpoint_id = checkpoint["id"]
        parent_checkpoint_id = config["configurable"].get("checkpoint_id")

        # 用父类注入的 serde 序列化。dumps_typed 返回 (type_str, bytes)，
        # 反序列化时 type_str 必须配套传回去。
        checkpoint_type, checkpoint_blob = self.serde.dumps_typed(checkpoint)
        metadata_type, metadata_blob = self.serde.dumps_typed(metadata)

        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO checkpoints
                    (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                     checkpoint_type, checkpoint_blob, metadata_type, metadata_blob)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    checkpoint_ns,
                    checkpoint_id,
                    parent_checkpoint_id,
                    checkpoint_type,
                    checkpoint_blob,
                    metadata_type,
                    metadata_blob,
                ),
            )
            self._conn.commit()

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    # ------------------------------------------------------------------
    # get_tuple：按 config 读出一个 checkpoint + 关联的 pending_writes
    # ------------------------------------------------------------------
    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        """恢复 state 时 LangGraph 调用此方法。

        - config 指定了 checkpoint_id → 取那个特定快照（time-travel 场景）
        - 没指定 → 取该 thread 的最新快照（普通续聊场景）
        - 该 thread 完全没有快照 → 返回 None，LangGraph 当作新会话处理
        """
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"].get("checkpoint_id")

        with self._lock:
            if checkpoint_id is not None:
                row = self._conn.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id,
                           checkpoint_type, checkpoint_blob,
                           metadata_type, metadata_blob
                    FROM checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                    """,
                    (thread_id, checkpoint_ns, checkpoint_id),
                ).fetchone()
            else:
                # checkpoint_id 是 ULID，字典序就是时间序，所以 DESC LIMIT 1 = 最新
                row = self._conn.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id,
                           checkpoint_type, checkpoint_blob,
                           metadata_type, metadata_blob
                    FROM checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ?
                    ORDER BY checkpoint_id DESC
                    LIMIT 1
                    """,
                    (thread_id, checkpoint_ns),
                ).fetchone()

            if row is None:
                return None

            (
                found_checkpoint_id,
                parent_checkpoint_id,
                checkpoint_type,
                checkpoint_blob,
                metadata_type,
                metadata_blob,
            ) = row

            # 反序列化
            checkpoint = self.serde.loads_typed((checkpoint_type, checkpoint_blob))
            metadata = self.serde.loads_typed((metadata_type, metadata_blob))

            # 顺手把这个 checkpoint 关联的 pending_writes 也查出来
            write_rows = self._conn.execute(
                """
                SELECT task_id, channel, value_type, value_blob
                FROM writes
                WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                ORDER BY task_id, idx
                """,
                (thread_id, checkpoint_ns, found_checkpoint_id),
            ).fetchall()

        pending_writes = [
            (task_id, channel, self.serde.loads_typed((value_type, value_blob)))
            for task_id, channel, value_type, value_blob in write_rows
        ]

        # 当前快照的"标准 config"（带上实际找到的 checkpoint_id）
        resolved_config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": found_checkpoint_id,
            }
        }

        # 父快照的 config，可能为 None（首个 checkpoint 没有父）
        parent_config: Optional[RunnableConfig] = None
        if parent_checkpoint_id is not None:
            parent_config = {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": parent_checkpoint_id,
                }
            }

        return CheckpointTuple(
            config=resolved_config,
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_config,
            pending_writes=pending_writes,
        )

    # ------------------------------------------------------------------
    # list：列出某 thread 的所有 checkpoint（time-travel / 调试用）
    # ------------------------------------------------------------------
    def list(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[dict[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        """按时间倒序返回 checkpoints。

        - filter：按 metadata 过滤（学习版先不实现，传了也不报错只是忽略）
        - before：只返回比这个 checkpoint 更早的（用于分页）
        - limit：最多返回多少条
        """
        thread_id = config["configurable"]["thread_id"] if config else None
        checkpoint_ns = (
            config["configurable"].get("checkpoint_ns", "") if config else ""
        )
        before_id = before["configurable"]["checkpoint_id"] if before else None

        # 动态拼 SQL，全部用参数化避免注入
        sql = (
            "SELECT checkpoint_id, parent_checkpoint_id, "
            "checkpoint_type, checkpoint_blob, metadata_type, metadata_blob "
            "FROM checkpoints WHERE 1=1"
        )
        params: list[Any] = []
        if thread_id is not None:
            sql += " AND thread_id = ? AND checkpoint_ns = ?"
            params.extend([thread_id, checkpoint_ns])
        if before_id is not None:
            # ULID 字典序 = 时间序，所以"更早" = 字典序更小
            sql += " AND checkpoint_id < ?"
            params.append(before_id)
        sql += " ORDER BY checkpoint_id DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        for (
            checkpoint_id,
            parent_checkpoint_id,
            checkpoint_type,
            checkpoint_blob,
            metadata_type,
            metadata_blob,
        ) in rows:
            checkpoint = self.serde.loads_typed((checkpoint_type, checkpoint_blob))
            metadata = self.serde.loads_typed((metadata_type, metadata_blob))
            yield CheckpointTuple(
                config={
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": checkpoint_id,
                    }
                },
                checkpoint=checkpoint,
                metadata=metadata,
                parent_config=(
                    {
                        "configurable": {
                            "thread_id": thread_id,
                            "checkpoint_ns": checkpoint_ns,
                            "checkpoint_id": parent_checkpoint_id,
                        }
                    }
                    if parent_checkpoint_id
                    else None
                ),
                pending_writes=[],  # list 场景一般用不到 writes，留空简化
            )

    # ------------------------------------------------------------------
    # put_writes：写入"中间结果"
    # ------------------------------------------------------------------
    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """节点执行产生输出时，LangGraph 先调这个落盘。

        作用：如果节点跑到一半进程挂了，重启后可以读出已写入的 writes，
        只重做没完成的部分，避免重复执行有副作用的操作（比如已发出的 API 调用）。
        """
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"]["checkpoint_id"]

        with self._lock:
            for idx, (channel, value) in enumerate(writes):
                value_type, value_blob = self.serde.dumps_typed(value)
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO writes
                        (thread_id, checkpoint_ns, checkpoint_id,
                         task_id, idx, channel, value_type, value_blob)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        thread_id,
                        checkpoint_ns,
                        checkpoint_id,
                        task_id,
                        idx,
                        channel,
                        value_type,
                        value_blob,
                    ),
                )
            self._conn.commit()

    # ------------------------------------------------------------------
    # 资源管理
    # ------------------------------------------------------------------
    def close(self) -> None:
        """显式关闭连接。脚本结束前调用一下比较优雅。"""
        with self._lock:
            self._conn.close()
