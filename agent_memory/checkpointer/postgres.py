"""PostgreSQL Checkpointer —— 基于连接池的分布式实现。

继承 BaseCustomCheckpointer，使用 psycopg2 + ThreadedConnectionPool
将 checkpoint 持久化到 PostgreSQL。

设计要点：
- 连接池：psycopg2.pool.ThreadedConnectionPool(minconn=2, maxconn=20)，
  线程安全，自动管理连接生命周期。
- 序列化：复用父类 self.serde（JsonPlusSerializer），
  dumps_typed / loads_typed 配套使用。
- BYTEA 列：使用 psycopg2.Binary() 包装 bytes 数据。
- 写入冲突：INSERT ... ON CONFLICT ... DO UPDATE（UPSERT 语义）。
- 健康检查：SELECT 1。
- 只实现同步方法；异步方法由基类默认用线程池兜底。
"""

from __future__ import annotations

from typing import Any, Iterator, Optional, Sequence

import psycopg2
import psycopg2.pool
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)

from agent_memory.checkpointer.base import BaseCustomCheckpointer

# ------------------------------------------------------------------
# 建表 DDL（PostgreSQL 版，BYTEA 替代 SQLite 的 BLOB）
# ------------------------------------------------------------------
_SETUP_SQL = """
CREATE TABLE IF NOT EXISTS checkpoints (
    thread_id            TEXT NOT NULL,
    checkpoint_ns        TEXT NOT NULL DEFAULT '',
    checkpoint_id        TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    checkpoint_type      TEXT,
    checkpoint_blob      BYTEA,
    metadata_type        TEXT,
    metadata_blob        BYTEA,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);

CREATE INDEX IF NOT EXISTS idx_cp_thread
    ON checkpoints (thread_id, checkpoint_ns, checkpoint_id DESC);

CREATE TABLE IF NOT EXISTS writes (
    thread_id     TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id       TEXT NOT NULL,
    idx           INTEGER NOT NULL,
    channel       TEXT NOT NULL,
    value_type    TEXT,
    value_blob    BYTEA,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);
"""


class PostgresCheckpointer(BaseCustomCheckpointer):
    """将 checkpoint 持久化到 PostgreSQL 的 Checkpointer 实现。

    使用 psycopg2 的 ThreadedConnectionPool 管理连接，支持多线程并发。

    用法::

        saver = PostgresCheckpointer("postgresql://user:pass@host:5432/db")
        with saver:                       # 调用 setup() 建表
            agent = create_agent(..., checkpointer=saver)
            ...
        # 退出 with 自动调用 close() 释放连接池
    """

    def __init__(
        self,
        dsn: str,
        *,
        pool_min: int = 2,
        pool_max: int = 20,
    ) -> None:
        """初始化 PostgreSQL Checkpointer。

        Best practice：连接池**不**在 ``__init__`` 创建，避免：
        - import 阶段就连 DB（不利于单元测试和延迟初始化）
        - 配置错误时 import 整个崩溃

        实际连接池在 ``setup()`` 中创建，并保证幂等（重复调用返回同一池）。

        Args:
            dsn: PostgreSQL 连接字符串。
            pool_min: 连接池最小连接数，默认 2。
            pool_max: 连接池最大连接数，默认 20。
        """
        super().__init__()
        self._dsn = dsn
        self._pool_min = pool_min
        self._pool_max = pool_max
        self._pool: psycopg2.pool.ThreadedConnectionPool | None = None

    # ==================================================================
    # BaseCustomCheckpointer 抽象方法实现
    # ==================================================================

    def setup(self) -> None:
        """初始化连接池并建表（幂等）。

        重复调用安全：连接池只创建一次，DDL 用 IF NOT EXISTS。
        """
        if self._pool is None:
            self._pool = psycopg2.pool.ThreadedConnectionPool(
                minconn=self._pool_min,
                maxconn=self._pool_max,
                dsn=self._dsn,
            )
        conn = self._require_pool().getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(_SETUP_SQL)
            conn.commit()
        finally:
            self._putconn(conn)

    def _require_pool(self) -> psycopg2.pool.ThreadedConnectionPool:
        """获取已初始化的连接池，未 setup 时给出明确错误。"""
        if self._pool is None:
            raise RuntimeError(
                "PostgresCheckpointer 尚未初始化，请先调用 setup() 或使用 with 语句"
            )
        return self._pool

    def _putconn(self, conn: Any) -> None:
        """归还连接前清理事务状态，避免污染连接池。"""
        pool = self._require_pool()
        close = False
        try:
            conn.rollback()
        except Exception:
            close = True
        pool.putconn(conn, close=close)

    def ping(self) -> bool:
        """健康检查，执行 SELECT 1 确认数据库可达。"""
        conn = self._require_pool().getconn()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
            return True
        except Exception:
            return False
        finally:
            self._putconn(conn)

    def close(self) -> None:
        """关闭连接池，释放所有连接（幂等）。"""
        if self._pool is not None:
            self._pool.closeall()
            self._pool = None

    # ==================================================================
    # BaseCheckpointSaver 核心方法实现
    # ==================================================================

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
        """写入 checkpoint 快照。

        LangGraph 在每一步执行结束后调用，存这一步产生的快照。
        返回带有新 checkpoint_id 的 RunnableConfig。
        """
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = checkpoint["id"]
        parent_checkpoint_id = config["configurable"].get("checkpoint_id")

        # 序列化：dumps_typed 返回 (type_str, bytes_data)
        checkpoint_type, checkpoint_blob = self.serde.dumps_typed(checkpoint)
        metadata_type, metadata_blob = self.serde.dumps_typed(metadata)

        conn = self._require_pool().getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO checkpoints
                        (thread_id, checkpoint_ns, checkpoint_id,
                         parent_checkpoint_id,
                         checkpoint_type, checkpoint_blob,
                         metadata_type, metadata_blob)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id)
                    DO UPDATE SET
                        parent_checkpoint_id = EXCLUDED.parent_checkpoint_id,
                        checkpoint_type      = EXCLUDED.checkpoint_type,
                        checkpoint_blob      = EXCLUDED.checkpoint_blob,
                        metadata_type        = EXCLUDED.metadata_type,
                        metadata_blob        = EXCLUDED.metadata_blob
                    """,
                    (
                        thread_id,
                        checkpoint_ns,
                        checkpoint_id,
                        parent_checkpoint_id,
                        checkpoint_type,
                        psycopg2.Binary(checkpoint_blob),
                        metadata_type,
                        psycopg2.Binary(metadata_blob),
                    ),
                )
            conn.commit()
        finally:
            self._putconn(conn)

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
        """读取 checkpoint 快照。

        - config 指定了 checkpoint_id -> 取该特定快照（time-travel 场景）
        - 没指定 -> 取该 thread 的最新快照（普通续聊场景）
        - 该 thread 完全没有快照 -> 返回 None，LangGraph 当作新会话处理
        """
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"].get("checkpoint_id")

        conn = self._require_pool().getconn()
        try:
            with conn.cursor() as cur:
                if checkpoint_id is not None:
                    # 取指定 checkpoint
                    cur.execute(
                        """
                        SELECT checkpoint_id, parent_checkpoint_id,
                               checkpoint_type, checkpoint_blob,
                               metadata_type, metadata_blob
                        FROM checkpoints
                        WHERE thread_id = %s
                          AND checkpoint_ns = %s
                          AND checkpoint_id = %s
                        """,
                        (thread_id, checkpoint_ns, checkpoint_id),
                    )
                else:
                    # 取最新 checkpoint（ULID 字典序 = 时间序）
                    cur.execute(
                        """
                        SELECT checkpoint_id, parent_checkpoint_id,
                               checkpoint_type, checkpoint_blob,
                               metadata_type, metadata_blob
                        FROM checkpoints
                        WHERE thread_id = %s AND checkpoint_ns = %s
                        ORDER BY checkpoint_id DESC
                        LIMIT 1
                        """,
                        (thread_id, checkpoint_ns),
                    )

                row = cur.fetchone()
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

                # 查询关联的 pending_writes
                cur.execute(
                    """
                    SELECT task_id, channel, value_type, value_blob
                    FROM writes
                    WHERE thread_id = %s
                      AND checkpoint_ns = %s
                      AND checkpoint_id = %s
                    ORDER BY task_id, idx
                    """,
                    (thread_id, checkpoint_ns, found_checkpoint_id),
                )
                write_rows = cur.fetchall()
        finally:
            self._putconn(conn)

        # 反序列化 checkpoint 和 metadata
        # psycopg2 从 BYTEA 列读取的数据类型是 memoryview，
        # 需要转换为 bytes 以兼容 serde.loads_typed
        checkpoint_data = self.serde.loads_typed(
            (checkpoint_type, bytes(checkpoint_blob))
        )
        metadata_data = self.serde.loads_typed(
            (metadata_type, bytes(metadata_blob))
        )

        # 反序列化 pending_writes
        pending_writes = [
            (task_id, channel, self.serde.loads_typed((vt, bytes(vb))))
            for task_id, channel, vt, vb in write_rows
        ]

        # 当前快照的 config
        resolved_config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": found_checkpoint_id,
            }
        }

        # 父快照的 config（首个 checkpoint 没有父）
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
            checkpoint=checkpoint_data,
            metadata=metadata_data,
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

        Args:
            config: 指定 thread_id 和 checkpoint_ns。
            filter: 按 metadata 过滤（暂不实现，传了忽略）。
            before: 只返回比此 checkpoint 更早的（分页用）。
            limit: 最多返回多少条。
        """
        thread_id = config["configurable"]["thread_id"] if config else None
        checkpoint_ns = (
            config["configurable"].get("checkpoint_ns", "") if config else ""
        )
        before_id = before["configurable"]["checkpoint_id"] if before else None

        # 动态拼 SQL，使用 %s 参数化占位符防注入
        sql = (
            "SELECT checkpoint_id, parent_checkpoint_id, "
            "checkpoint_type, checkpoint_blob, "
            "metadata_type, metadata_blob "
            "FROM checkpoints WHERE 1=1"
        )
        params: list[Any] = []

        if thread_id is not None:
            sql += " AND thread_id = %s AND checkpoint_ns = %s"
            params.extend([thread_id, checkpoint_ns])
        if before_id is not None:
            # ULID 字典序 = 时间序，"更早" = 字典序更小
            sql += " AND checkpoint_id < %s"
            params.append(before_id)
        sql += " ORDER BY checkpoint_id DESC"
        if limit is not None:
            sql += " LIMIT %s"
            params.append(limit)

        conn = self._require_pool().getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
        finally:
            self._putconn(conn)

        for (
            checkpoint_id,
            parent_checkpoint_id,
            checkpoint_type,
            checkpoint_blob,
            metadata_type,
            metadata_blob,
        ) in rows:
            checkpoint_data = self.serde.loads_typed(
                (checkpoint_type, bytes(checkpoint_blob))
            )
            metadata_data = self.serde.loads_typed(
                (metadata_type, bytes(metadata_blob))
            )
            yield CheckpointTuple(
                config={
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": checkpoint_id,
                    }
                },
                checkpoint=checkpoint_data,
                metadata=metadata_data,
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
    # put_writes：写入中间结果（崩溃恢复用）
    # ------------------------------------------------------------------
    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """写入节点的中间输出。

        节点执行产生输出时，LangGraph 先调此方法落盘。
        如果节点执行到一半进程挂了，重启后可以读出已写入的 writes，
        避免重复执行有副作用的操作。
        """
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"]["checkpoint_id"]

        conn = self._require_pool().getconn()
        try:
            with conn.cursor() as cur:
                for idx, (channel, value) in enumerate(writes):
                    value_type, value_blob = self.serde.dumps_typed(value)
                    cur.execute(
                        """
                        INSERT INTO writes
                            (thread_id, checkpoint_ns, checkpoint_id,
                             task_id, idx, channel, value_type, value_blob)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id,
                                     task_id, idx)
                        DO UPDATE SET
                            channel    = EXCLUDED.channel,
                            value_type = EXCLUDED.value_type,
                            value_blob = EXCLUDED.value_blob
                        """,
                        (
                            thread_id,
                            checkpoint_ns,
                            checkpoint_id,
                            task_id,
                            idx,
                            channel,
                            value_type,
                            psycopg2.Binary(value_blob),
                        ),
                    )
            conn.commit()
        finally:
            self._putconn(conn)
