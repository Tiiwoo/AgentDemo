"""基于 Redis 的分布式 Checkpointer 实现。

利用 Redis Hash 存储 checkpoint 和 writes 数据，
Sorted Set 维护时间索引，支持 TTL 自动过期。
"""

from __future__ import annotations

import time
from typing import Any, Iterator, Optional, Sequence

import redis
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)

from agent_memory.checkpointer.base import BaseCustomCheckpointer


class RedisCheckpointer(BaseCustomCheckpointer):
    """基于 Redis 的 Checkpointer。

    数据结构设计：
    - checkpoint → Redis Hash:  cp:{thread_id}:{ns}:{cp_id}
      字段: checkpoint_type, checkpoint_blob, metadata_type, metadata_blob,
            parent_checkpoint_id
    - 时间索引 → Sorted Set: cp_idx:{thread_id}:{ns}
      member=cp_id, score=timestamp
    - writes → Redis Hash: wr:{thread_id}:{ns}:{cp_id}:{task_id}
      field=idx, value=序列化后的 (channel, value) 字节

    连接池：默认 max_connections=20，decode_responses=False（直接存储字节）。
    TTL：默认 7 天，所有 checkpoint 和 writes 键均设置过期时间。
    """

    def __init__(
        self,
        redis_url: str,
        max_connections: int = 20,
        ttl_days: int = 7,
    ) -> None:
        """初始化 Redis Checkpointer。

        Args:
            redis_url: Redis 连接地址，例如 "redis://localhost:6379/0"。
            max_connections: 连接池最大连接数，默认 20。
            ttl_days: 数据过期天数，默认 7 天。
        """
        super().__init__()
        self._redis_url = redis_url
        self._max_connections = max_connections
        self._ttl_seconds = ttl_days * 86400  # 转换为秒
        self._pool: Optional[redis.ConnectionPool] = None
        self._redis: Optional[redis.Redis] = None

    # ── 分布式接口 ──

    def setup(self) -> None:
        """初始化 Redis 连接池并验证连接。

        Redis 无需建表，只需确保连接可用。
        """
        self._pool = redis.ConnectionPool.from_url(
            self._redis_url,
            max_connections=self._max_connections,
            decode_responses=False,  # 直接存储字节
        )
        self._redis = redis.Redis(connection_pool=self._pool)
        # 验证连接是否正常
        self._redis.ping()

    def ping(self) -> bool:
        """健康检查，向 Redis 发送 PING 命令。"""
        try:
            return self._redis.ping()
        except Exception:
            return False

    def close(self) -> None:
        """关闭 Redis 连接池，释放所有连接。"""
        if self._pool is not None:
            self._pool.disconnect()

    # ── 辅助方法 ──

    @staticmethod
    def _cp_hash_key(thread_id: str, ns: str, cp_id: str) -> str:
        """生成 checkpoint Hash 的 Redis 键名。"""
        return f"cp:{thread_id}:{ns}:{cp_id}"

    @staticmethod
    def _cp_index_key(thread_id: str, ns: str) -> str:
        """生成 checkpoint 时间索引 Sorted Set 的 Redis 键名。"""
        return f"cp_idx:{thread_id}:{ns}"

    @staticmethod
    def _wr_hash_key(
        thread_id: str, ns: str, cp_id: str, task_id: str
    ) -> str:
        """生成 writes Hash 的 Redis 键名。"""
        return f"wr:{thread_id}:{ns}:{cp_id}:{task_id}"

    @staticmethod
    def _decode_redis_str(value: bytes | str) -> str:
        """将 Redis 返回的 bytes 字段解码为 str。"""
        return value.decode("utf-8") if isinstance(value, bytes) else value

    @staticmethod
    def _redis_field(
        raw_data: dict[bytes | str, bytes | str],
        field: str,
    ) -> bytes | str:
        """兼容 decode_responses=True/False 的 Hash 字段读取。"""
        encoded = field.encode("utf-8")
        if encoded in raw_data:
            return raw_data[encoded]
        return raw_data[field]

    def _extract_config_ids(
        self, config: RunnableConfig
    ) -> tuple[str, str, Optional[str]]:
        """从 config 中提取 thread_id、checkpoint_ns 和 checkpoint_id。

        Returns:
            (thread_id, checkpoint_ns, checkpoint_id) 三元组，
            其中 checkpoint_id 可能为 None。
        """
        configurable = config.get("configurable", {})
        thread_id = configurable["thread_id"]
        ns = configurable.get("checkpoint_ns", "")
        cp_id = configurable.get("checkpoint_id")
        return thread_id, ns, cp_id

    def _fetch_pending_writes(
        self, thread_id: str, ns: str, cp_id: str
    ) -> list[tuple[str, str, Any]]:
        """获取指定 checkpoint 的所有待处理 writes。

        扫描匹配 wr:{thread_id}:{ns}:{cp_id}:* 的所有 Hash 键，
        反序列化每条 write 记录。每条 write 存为三个字段：
        {idx}:channel, {idx}:value_type, {idx}:value_blob。

        Returns:
            [(task_id, channel, value), ...] 列表。
        """
        writes: list[tuple[str, str, Any]] = []
        pattern = f"wr:{thread_id}:{ns}:{cp_id}:*"
        for key in self._redis.scan_iter(match=pattern):
            key_str = key.decode() if isinstance(key, bytes) else key
            task_id = key_str.rsplit(":", 1)[-1]
            raw_data = self._redis.hgetall(key)
            # 收集所有 idx
            indices: set[str] = set()
            for field_name in raw_data:
                field_str = field_name.decode() if isinstance(field_name, bytes) else field_name
                idx_str = field_str.split(":")[0]
                indices.add(idx_str)
            for idx_str in sorted(indices, key=int):
                channel = self._decode_redis_str(
                    self._redis_field(raw_data, f"{idx_str}:channel")
                )
                value_type = self._decode_redis_str(
                    self._redis_field(raw_data, f"{idx_str}:value_type")
                )
                value_blob = self._redis_field(raw_data, f"{idx_str}:value_blob")
                value = self.serde.loads_typed((value_type, value_blob))
                writes.append((task_id, channel, value))
        return writes

    def _hash_to_tuple(
        self,
        thread_id: str,
        ns: str,
        cp_id: str,
        data: dict[bytes, bytes],
        *,
        fetch_writes: bool = True,
    ) -> Optional[CheckpointTuple]:
        """将 Redis Hash 数据转换为 CheckpointTuple。

        Args:
            thread_id: 线程 ID。
            ns: checkpoint 命名空间。
            cp_id: checkpoint ID。
            data: 从 Redis Hash 读取的原始字段数据。
            fetch_writes: 是否同时获取 pending_writes，默认 True。

        Returns:
            CheckpointTuple 或 None（data 为空时）。
        """
        if not data:
            return None

        # 反序列化 checkpoint 和 metadata
        cp_type = self._decode_redis_str(
            self._redis_field(data, "checkpoint_type")
        )
        cp_blob = self._redis_field(data, "checkpoint_blob")
        checkpoint = self.serde.loads_typed((cp_type, cp_blob))

        md_type = self._decode_redis_str(
            self._redis_field(data, "metadata_type")
        )
        md_blob = self._redis_field(data, "metadata_blob")
        metadata = self.serde.loads_typed((md_type, md_blob))

        parent_cp_id_raw = data.get(b"parent_checkpoint_id") or data.get(
            "parent_checkpoint_id", b""
        )
        parent_cp_id = (
            self._decode_redis_str(parent_cp_id_raw)
            if parent_cp_id_raw
            else None
        )

        # 构造当前 config
        config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": ns,
                "checkpoint_id": cp_id,
            }
        }

        # 构造 parent_config（如果有父 checkpoint）
        parent_config: Optional[RunnableConfig] = None
        if parent_cp_id:
            parent_config = {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": ns,
                    "checkpoint_id": parent_cp_id,
                }
            }

        # 获取待处理写入
        pending_writes = (
            self._fetch_pending_writes(thread_id, ns, cp_id)
            if fetch_writes
            else []
        )

        return CheckpointTuple(
            config=config,
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_config,
            pending_writes=pending_writes,
        )

    # ── BaseCheckpointSaver 核心方法 ──

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """持久化一个 checkpoint 快照到 Redis。

        将 checkpoint 和 metadata 序列化后存入 Redis Hash，
        同时在 Sorted Set 中记录时间索引，并设置 TTL。

        Args:
            config: 包含 thread_id、checkpoint_ns 等的运行配置。
            checkpoint: 完整的状态快照。
            metadata: 关联的元数据。
            new_versions: 通道版本信息（本实现中未使用）。

        Returns:
            更新后的 RunnableConfig，包含新的 checkpoint_id。
        """
        thread_id, ns, _ = self._extract_config_ids(config)
        cp_id = checkpoint["id"]

        # 序列化 checkpoint 和 metadata
        cp_type, cp_blob = self.serde.dumps_typed(checkpoint)
        md_type, md_blob = self.serde.dumps_typed(metadata)

        # 父 checkpoint ID
        parent_cp_id = (
            config.get("configurable", {}).get("checkpoint_id", "") or ""
        )

        # 写入 Redis Hash
        hash_key = self._cp_hash_key(thread_id, ns, cp_id)
        self._redis.hset(
            hash_key,
            mapping={
                "checkpoint_type": cp_type,
                "checkpoint_blob": cp_blob,
                "metadata_type": md_type,
                "metadata_blob": md_blob,
                "parent_checkpoint_id": parent_cp_id,
            },
        )

        # 添加到时间索引 Sorted Set
        index_key = self._cp_index_key(thread_id, ns)
        score = time.time()
        self._redis.zadd(index_key, {cp_id: score})

        # 设置 TTL
        self._redis.expire(hash_key, self._ttl_seconds)
        self._redis.expire(index_key, self._ttl_seconds)

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": ns,
                "checkpoint_id": cp_id,
            }
        }

    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        """获取单个 checkpoint 快照。

        如果 config 中指定了 checkpoint_id，则直接读取对应 Hash；
        否则通过 Sorted Set 的 ZREVRANGE 获取最新的 checkpoint。

        Args:
            config: 包含 thread_id 以及可选 checkpoint_id 的配置。

        Returns:
            CheckpointTuple 或 None（未找到时）。
        """
        thread_id, ns, cp_id = self._extract_config_ids(config)

        if not cp_id:
            # 未指定 checkpoint_id，获取最新的一条
            index_key = self._cp_index_key(thread_id, ns)
            latest = self._redis.zrevrange(index_key, 0, 0)
            if not latest:
                return None
            cp_id = (
                latest[0].decode()
                if isinstance(latest[0], bytes)
                else latest[0]
            )

        hash_key = self._cp_hash_key(thread_id, ns, cp_id)
        data = self._redis.hgetall(hash_key)
        return self._hash_to_tuple(thread_id, ns, cp_id, data)

    def list(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[dict[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        """按时间倒序列出 checkpoint 记录。

        利用 Sorted Set 的 ZREVRANGEBYSCORE 实现反向时间序遍历，
        支持 before（基于分数上界过滤）和 limit 参数。

        Args:
            config: 包含 thread_id 的配置。
            filter: 过滤条件（本实现暂不支持）。
            before: 截止 checkpoint 配置，列出该 checkpoint 之前的记录。
            limit: 最大返回数量。

        Yields:
            CheckpointTuple 对象，按时间从新到旧排列。
        """
        if config is None:
            return

        thread_id, ns, _ = self._extract_config_ids(config)
        index_key = self._cp_index_key(thread_id, ns)

        # 确定分数上界（before 参数）
        max_score = "+inf"
        if before is not None:
            before_cp_id = before.get("configurable", {}).get("checkpoint_id")
            if before_cp_id:
                score = self._redis.zscore(index_key, before_cp_id)
                if score is not None:
                    # 用 "(" 表示开区间，排除 before 本身
                    max_score = f"({score}"

        # 查询 Sorted Set，按分数从大到小
        kwargs: dict[str, Any] = {}
        if limit is not None:
            kwargs["start"] = 0
            kwargs["num"] = limit
        members = self._redis.zrevrangebyscore(
            index_key, max_score, "-inf", **kwargs,
        )

        for member in members:
            cp_id = (
                member.decode() if isinstance(member, bytes) else member
            )
            hash_key = self._cp_hash_key(thread_id, ns, cp_id)
            data = self._redis.hgetall(hash_key)
            tup = self._hash_to_tuple(thread_id, ns, cp_id, data)
            if tup is not None:
                yield tup

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: Optional[str] = None,
    ) -> None:
        """记录节点的中间输出（writes）到 Redis。

        每条 write 存入 Hash wr:{thread_id}:{ns}:{cp_id}:{task_id}，
        字段名为序号（idx），值为序列化后的 (channel, value) 字节。

        Args:
            config: 运行配置。
            writes: [(channel, value), ...] 写入列表。
            task_id: 任务 ID。
            task_path: 任务路径（本实现暂不使用）。
        """
        thread_id, ns, cp_id = self._extract_config_ids(config)
        if not cp_id:
            return

        hash_key = self._wr_hash_key(thread_id, ns, cp_id, task_id)

        mapping: dict[str, bytes] = {}
        for idx, (channel, value) in enumerate(writes):
            value_type, value_blob = self.serde.dumps_typed(value)
            mapping[f"{idx}:channel"] = channel.encode("utf-8")
            mapping[f"{idx}:value_type"] = (
                value_type.encode("utf-8")
                if isinstance(value_type, str) else value_type
            )
            mapping[f"{idx}:value_blob"] = value_blob

        if mapping:
            self._redis.hset(hash_key, mapping=mapping)
            self._redis.expire(hash_key, self._ttl_seconds)
