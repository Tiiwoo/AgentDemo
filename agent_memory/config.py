# config.py
# 统一配置模块，管理 PostgreSQL、Redis、Embedding 等参数

from dataclasses import dataclass
import os


@dataclass
class MemoryConfig:
    """统一配置。"""

    # PostgreSQL
    pg_dsn: str = "postgresql://agent:agent_pass@localhost:5432/agent_memory"
    pg_pool_min: int = 2
    pg_pool_max: int = 20

    # Redis
    redis_url: str = "redis://localhost:6379/0"
    redis_max_connections: int = 20

    # Embedding
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384

    # 分布式锁
    lock_timeout: int = 30
    lock_blocking_timeout: int = 5

    # Redis Checkpointer TTL
    checkpoint_ttl_days: int = 7

    @classmethod
    def from_env(cls) -> "MemoryConfig":
        """从环境变量加载配置。

        读取以 AGENT_MEMORY_ 为前缀的环境变量，例如：
          - AGENT_MEMORY_PG_DSN
          - AGENT_MEMORY_REDIS_URL
          - AGENT_MEMORY_PG_POOL_MIN
        如果环境变量未设置，则使用 dataclass 中定义的默认值。
        整型字段会自动解析为 int。
        """
        # 先构造一个带默认值的实例，用于获取字段名和默认值
        defaults = cls()
        kwargs: dict = {}
        for f in cls.__dataclass_fields__.values():
            env_key = f"AGENT_MEMORY_{f.name.upper()}"
            env_val = os.environ.get(env_key)
            if env_val is not None:
                # 如果默认值是 int 类型，将环境变量解析为 int
                if isinstance(f.default, int):
                    kwargs[f.name] = int(env_val)
                else:
                    kwargs[f.name] = env_val
        return cls(**kwargs)
