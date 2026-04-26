"""可运行演示脚本 —— 展示分布式 Memory 系统的完整组装流程。

用法：
    # 先启动 PG + Redis
    docker-compose up -d

    # 运行演示
    uv run python -m agent_memory.demo

Best practice 演示要点：
- Checkpointer / Store 都在 setup() 中初始化连接池
- pre_model_hook 用 llm_input_messages 投影，不污染 state
- 分布式锁通过 with_distributed_lock 包裹 invoke，不挂在 agent 上
"""

from __future__ import annotations

import os
from dotenv import load_dotenv

from agent_memory.config import MemoryConfig


def main():
    load_dotenv()

    config = MemoryConfig.from_env()
    print(f"配置加载完成：PG={config.pg_dsn}, Redis={config.redis_url}")

    # ── 1. 初始化 Checkpointer（best practice：用 with 自动 setup/close）──
    from agent_memory.checkpointer.postgres import PostgresCheckpointer

    checkpointer = PostgresCheckpointer(
        dsn=config.pg_dsn,
        pool_min=config.pg_pool_min,
        pool_max=config.pg_pool_max,
    )
    checkpointer.setup()
    assert checkpointer.ping(), "PostgreSQL 连接失败"
    print("✓ PostgresCheckpointer 初始化成功")

    # ── 2. 初始化 Store ──
    from agent_memory.store.postgres import PostgresStore

    store = PostgresStore(
        dsn=config.pg_dsn,
        pool_min=config.pg_pool_min,
        pool_max=config.pg_pool_max,
    )
    store.setup()
    assert store.ping(), "Store 连接失败"
    print("✓ PostgresStore 初始化成功")

    # ── 3. 初始化分布式锁 ──
    import redis as redis_lib
    from agent_memory.distributed import DistributedLock
    from agent_memory.agent import with_distributed_lock

    redis_client = redis_lib.from_url(config.redis_url)
    lock = DistributedLock(redis_client)
    print("✓ DistributedLock 初始化成功")

    # ── 4. 演示 Store 基础操作 ──
    print("\n── Store 基础操作演示 ──")
    store.put(("user-demo", "preferences"), "theme", {"text": "暗色主题", "lang": "zh"})
    item = store.get(("user-demo", "preferences"), "theme")
    print(f"  写入并读取：key={item.key}, value={item.value}")

    items = store.list_keys(("user-demo", "preferences"))
    print(f"  命名空间下共 {len(items)} 条记录")

    namespaces = store.list_namespaces(prefix=("user-demo",))
    print(f"  命名空间列表：{namespaces}")

    # ── 5. 演示 Checkpointer 操作 ──
    print("\n── Checkpointer 操作演示 ──")
    from langgraph.checkpoint.base import empty_checkpoint

    test_config = {"configurable": {"thread_id": "demo-thread", "checkpoint_ns": ""}}
    cp = empty_checkpoint()
    new_config = checkpointer.put(test_config, cp, {"source": "demo"}, {})
    print(f"  写入 checkpoint：{new_config['configurable']['checkpoint_id']}")

    restored = checkpointer.get_tuple(test_config)
    print(f"  恢复 checkpoint：found={restored is not None}")

    # ── 6. 演示分布式锁（best practice：with_distributed_lock 包裹 invoke）──
    print("\n── 分布式锁演示 ──")
    with with_distributed_lock(lock, "demo-thread", timeout=10):
        print("  成功获取锁，模拟处理中...")
    print("  锁已释放")

    # ── 7. 清理 ──
    store.delete(("user-demo", "preferences"), "theme")
    checkpointer.close()
    store.close()
    redis_client.close()
    print("\n✓ 演示完成，资源已清理")


if __name__ == "__main__":
    main()
