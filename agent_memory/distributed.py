"""基于 Redis 的分布式锁，防止同一 thread 被多个 Agent 实例并发处理。"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import redis


class ConcurrentRequestError(Exception):
    """同一 thread 正在被其他实例处理。"""


class DistributedLock:
    """基于 Redis 的分布式锁。

    使用 redis-py 内置的 Lock 实现，支持自动过期防死锁。
    """

    def __init__(self, redis_client: "redis.Redis", prefix: str = "agent:lock"):
        self._redis = redis_client
        self._prefix = prefix

    def _lock_name(self, thread_id: str) -> str:
        return f"{self._prefix}:{thread_id}"

    @contextmanager
    def acquire(self, thread_id: str, timeout: int = 30, blocking_timeout: int = 5):
        """获取分布式锁。

        参数：
            thread_id: 锁定的 thread 标识
            timeout: 锁自动过期时间（秒），防死锁
            blocking_timeout: 等待获取锁的超时（秒）

        抛出：
            ConcurrentRequestError: 无法在超时时间内获取锁
        """
        lock = self._redis.lock(
            self._lock_name(thread_id),
            timeout=timeout,
            blocking_timeout=blocking_timeout,
        )
        acquired = lock.acquire(blocking=True)
        if not acquired:
            raise ConcurrentRequestError(
                f"thread {thread_id!r} 正在被其他实例处理，请稍后重试"
            )
        try:
            yield lock
        finally:
            try:
                lock.release()
            except Exception:
                pass
