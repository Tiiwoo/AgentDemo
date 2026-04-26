"""共享测试 fixtures。"""

import os
import pytest
import psycopg2
import redis

PG_DSN = os.getenv("PG_DSN", "postgresql://agent:agent_pass@localhost:5432/agent_memory")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")


@pytest.fixture
def pg_conn():
    """提供一个 PG 连接，测试后回滚。"""
    conn = psycopg2.connect(PG_DSN)
    conn.autocommit = False
    yield conn
    conn.rollback()
    conn.close()


@pytest.fixture
def redis_client():
    """提供一个 Redis 客户端，测试后清理。"""
    client = redis.from_url(REDIS_URL, decode_responses=False)
    yield client
    client.flushdb()
    client.close()


def pg_available() -> bool:
    """检查 PG 是否可用。"""
    try:
        conn = psycopg2.connect(PG_DSN)
        conn.close()
        return True
    except Exception:
        return False


def redis_available() -> bool:
    """检查 Redis 是否可用。"""
    try:
        client = redis.from_url(REDIS_URL)
        client.ping()
        client.close()
        return True
    except Exception:
        return False


requires_pg = pytest.mark.skipif(not pg_available(), reason="PostgreSQL 不可用")
requires_redis = pytest.mark.skipif(not redis_available(), reason="Redis 不可用")
