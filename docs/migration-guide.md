# 迁移到公司内部实现指南

> 面向接手开发：把 PG + Redis 骨架对接到公司内部组件
> 关联代码：`agent_memory/`

---

## 一、迁移哲学

### 抽象基类就是合同

```
BaseCustomCheckpointer ← 短期记忆合同
BaseCustomStore        ← 长期记忆合同
EmbeddingBackend       ← 向量检索合同
```

PG / Redis 实现是**参考答案，不是必选项**。你的目标是写出符合合同的公司内部实现。

### Best practice：先复制再改

```
❌ 反例：从零开始照着设计文档写
   问题：会漏掉 LangGraph 的隐式契约（ULID 排序、serde 配对、idempotent put_writes）

✅ 正解：cp postgres.py company_db.py，然后逐行改方言
   参考实现里每一行都对应一个真实踩过的坑
```

---

## 二、迁移前的体检清单

把公司内部组件按下面表格过一遍，提前发现障碍：

| 能力 | 必须 | 推荐 | 没有怎么办 |
|---|---|---|---|
| 单表 UPSERT 原子性 | ✅ | | 退化为 SELECT + INSERT/UPDATE 必须事务 |
| 二进制大字段 | ✅ | | 用 base64 + TEXT，体积 ×1.33 |
| 单字段 ≥ 16 MB | | ✅ | 大对象拆块或走对象存储 |
| JSON / JSONB 类型 | | ✅ | 用 TEXT + 应用层 json.dumps/loads |
| 复合主键 | ✅ | | 用唯一索引 + 唯一冲突处理 |
| 客户端连接池 | | ✅ | 用 DBUtils.PooledDB 自己包 |
| 分布式锁 | | ✅ | 退化为 DB 行锁 SELECT FOR UPDATE |
| Embedding 服务 | | ✅ | 自动降级 ILIKE 文本匹配 |
| 向量库（Milvus/ES）| | ✅ | 同上 |

---

## 三、替换 Checkpointer：分步迁移

### Step 1：复制 PostgresCheckpointer

```bash
cp agent_memory/checkpointer/postgres.py agent_memory/checkpointer/company.py
```

类名改为 `CompanyCheckpointer`，然后逐项改方言：

#### 3.1 SQL 方言

```sql
-- ❌ PG
ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id)
DO UPDATE SET checkpoint_blob = EXCLUDED.checkpoint_blob

-- ✅ MySQL 8.0+
INSERT INTO ... AS new
ON DUPLICATE KEY UPDATE
    checkpoint_blob = new.checkpoint_blob

-- ✅ MySQL 5.7（VALUES() 已弃用但还能用）
ON DUPLICATE KEY UPDATE
    checkpoint_blob = VALUES(checkpoint_blob)
```

#### 3.2 二进制大字段

| DB | 类型 | 上限 | 推荐 |
|---|---|---|---|
| PG | BYTEA | 1 GB | ✅ |
| MySQL | BLOB | 64 KB | ❌ 太小 |
| MySQL | MEDIUMBLOB | 16 MB | ⚠️ 临界 |
| MySQL | LONGBLOB | 4 GB | ✅ |

**Why LONGBLOB**：单个 checkpoint 可能超 64KB（多轮长消息 + tool calls + 工具响应）。

#### 3.3 占位符

```python
# psycopg2: %s
cur.execute("SELECT * WHERE id = %s", (id,))

# 公司 SDK 可能是 ?, :param, $1
cur.execute("SELECT * WHERE id = ?", (id,))
```

抽出常量：

```python
P = "?"  # 改这一行就能换驱动
cur.execute(f"SELECT * WHERE id = {P}", (id,))
```

### Step 2：连接池

如果公司 SDK 没有内置连接池：

```python
from dbutils.pooled_db import PooledDB
import company_db_driver

pool = PooledDB(
    creator=company_db_driver,
    mincached=2,
    maxcached=20,
    blocking=True,
    host="...", user="...", password="...",
)
```

**Best practice**：

```python
✅ try:
       conn = pool.connection()
       # ...
   finally:
       conn.close()  # PooledDB 会归还到池

❌ conn = pool.connection()
   # ... 业务逻辑
   conn.close()  # 异常时漏掉 → 连接泄漏
```

如果驱动是事务型连接池，归还前还要清理失败事务：

```python
def putconn(conn):
    try:
        conn.rollback()      # 清掉上一次失败 SQL 的事务状态
        pool.putconn(conn)
    except Exception:
        pool.putconn(conn, close=True)  # 坏连接不要回池
```

**Why**：一次 SQL 报错后连接可能保持 failed transaction 状态。直接回池会让下一次正常请求也失败。

### Step 3：MySQL 字符集与排序（关键坑！）

```
❌ CREATE TABLE checkpoints (
       checkpoint_id VARCHAR(26)     -- 默认 utf8mb4_general_ci
   );
   问题：大小写不敏感 → ULID 中 'A' 和 'a' 视为相等
   后果：ORDER BY checkpoint_id DESC 排序错乱
        get_tuple 取最新返回错误的 checkpoint
        线上发现时已经写了 100w 行数据

✅ CREATE TABLE checkpoints (
       checkpoint_id VARCHAR(26) COLLATE utf8mb4_bin NOT NULL
   );
```

### Step 4：实现 setup / ping / close

```python
def ping(self) -> bool:
    try:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("/* ping */ SELECT 1")  # 注释让某些代理识别
        return True
    except Exception:
        return False
```

**Why 注释**：公司内部 DB 代理（类似 ProxySQL）会把 `/* ping */` 当心跳，不计入慢查询日志。

### Step 5：单元测试要点

```python
def test_concurrent_put_idempotent():
    """同 thread 并发 put 不应数据损坏。"""
    cp = CompanyCheckpointer(...)
    cp.setup()

    # 模拟两个线程同时 put 同 thread
    with ThreadPoolExecutor(2) as ex:
        f1 = ex.submit(cp.put, config, checkpoint, metadata, {})
        f2 = ex.submit(cp.put, config, checkpoint, metadata, {})
        f1.result(); f2.result()

    # 验证数据完整
    assert cp.get_tuple(config) is not None

def test_serde_round_trip():
    """写入再读取必须还原原始对象。"""
    cp = CompanyCheckpointer(...); cp.setup()
    cp.put(config, original_checkpoint, metadata, {})
    restored = cp.get_tuple(config)
    assert restored.checkpoint == original_checkpoint  # 包含 LangChain 类型

def test_large_object():
    """>1MB checkpoint 必须正常落盘。"""
    big_cp = make_checkpoint_with_messages(1000)  # ~5MB
    cp.put(config, big_cp, metadata, {})
    assert cp.get_tuple(config).checkpoint == big_cp
```

---

## 四、替换 Store

### 4.1 MySQL JSON 替代 JSONB

```python
# MySQL 5.7+ 有 JSON 类型，但功能弱于 PG JSONB
# - 没有 GIN 索引
# - 路径查询语法不同（$.foo.bar）
# - 不支持 @> 包含运算符

# 老版本 MySQL：用 TEXT
value TEXT NOT NULL  # 应用层 json.dumps/loads
```

### 4.2 抽出 _serialize_value 辅助方法

```python
class CompanyStore(BaseCustomStore):
    @staticmethod
    def _serialize_value(value: dict) -> str:
        return json.dumps(value, ensure_ascii=False)

    @staticmethod
    def _deserialize_value(raw: str | bytes) -> dict:
        if isinstance(raw, bytes):
            raw = raw.decode()
        return json.loads(raw)
```

**Why**：未来切换 JSON / TEXT / 自研格式只改这两个方法。

### 4.3 UPSERT

```sql
-- MySQL 8.0+ 推荐
INSERT INTO store_items (namespace_path, key, value)
VALUES (?, ?, ?) AS new
ON DUPLICATE KEY UPDATE
    value = new.value,
    updated_at = NOW();
```

### 4.4 保持 LangGraph BaseStore 兼容

公司自定义 Store 仍然要继承 `BaseCustomStore`，而不是只写普通 DAO。这样它才能作为
`create_config_assistant(..., store=store)` 的 `store` 参数传给 LangGraph。

至少要确认：

- `put/get/delete/list_keys/list_namespaces` 的业务接口可用。
- `batch` / `abatch` 没有被子类破坏。
- `search(namespace_prefix, query=None, *, filter, limit, offset)` 支持 LangGraph memory tool 的调用方式。
- 如果不支持 TTL，显式忽略 `ttl` / `refresh_ttl` 参数；如果支持 TTL，则落库 `expires_at` 并在所有读路径过滤。

### 4.5 降级搜索

MySQL 没有 ILIKE：

```sql
-- 选项 1：LOWER + LIKE（性能差）
WHERE namespace_path = ? AND LOWER(value) LIKE LOWER(?)

-- 选项 2：COLLATE 强制大小写不敏感
WHERE namespace_path = ? AND value LIKE ? COLLATE utf8mb4_general_ci

-- 选项 3：FULLTEXT + NGRAM（中文场景必备）
ALTER TABLE store_items ADD FULLTEXT(value) WITH PARSER NGRAM;
WHERE namespace_path = ? AND MATCH(value) AGAINST(? IN BOOLEAN MODE)
```

性能差距：10x（FULLTEXT >> COLLATE LIKE >> LOWER LIKE）。

---

## 五、接入公司向量库

### 5.1 实现 EmbeddingBackend

```python
class CompanyEmbeddingBackend(EmbeddingBackend):
    def __init__(self, embed_endpoint: str, vector_db: CompanyVectorClient):
        self._embed_endpoint = embed_endpoint
        self._vector_db = vector_db

    def embed(self, texts: list[str]) -> list[list[float]]:
        # 批量调用，降低 RTT
        resp = httpx.post(
            self._embed_endpoint,
            json={"texts": texts},
            timeout=3.0,
        )
        return resp.json()["embeddings"]

    def index(self, namespace: str, key: str, embedding: list[float]) -> None:
        self._vector_db.upsert(
            collection=namespace,
            id=key,
            vector=embedding,
        )

    def remove(self, namespace: str, key: str) -> None:
        self._vector_db.delete(collection=namespace, id=key)

    def search(self, namespace: str, query_embedding: list[float],
               limit: int = 5) -> list[str]:
        results = self._vector_db.search(
            collection=namespace,
            vector=query_embedding,
            limit=limit,
        )
        return [r.id for r in results]
```

### 5.2 关键注意点

| 项 | 推荐 | Why |
|---|---|---|
| 向量维度 | 建库时锁定 | 维度变更前所有索引失效 |
| 批量 embed | 一次 ≥10 条 | RTT 是瓶颈 |
| 超时 | 3s | embedding 服务抖动很常见 |
| 重试 | 1 次 | 太多放大故障 |
| 降级 | 自动走 ILIKE | BaseCustomStore.search 已实现 |

### 5.3 异步索引（高吞吐场景）

```python
✅ 默认（开发友好）：
   PostgresStore(..., sync_index=True)
   put() 同步索引：写入即可搜，但 embed() 服务抖动会卡 KV 写入

✅ 生产高吞吐：
   PostgresStore(..., sync_index=False)
   put() 只写 KV，索引扔队列异步消费
   一致性：偶尔搜不到刚写入的，可接受（最终一致）
```

异步消费示例：

```python
def consume_index_queue():
    while True:
        msg = queue.consume()
        ns, key, value = msg
        text = value.get("text")
        if text:
            embedding = embed_backend.embed([text])[0]
            embed_backend.index(ns, key, embedding)
        msg.ack()
```

---

## 六、分布式锁迁移

### 6.1 公司 Redis 拓扑

| 拓扑 | 单节点 Lock 是否可用 | 说明 |
|---|---|---|
| 单实例 Redis | ✅ | 直接用 redis-py `lock()` |
| Codis | ✅ | 同 hash slot 落到同节点 |
| Redis Cluster | ✅ | 单 key 落同 slot，没问题 |
| 多机房 RedLock | ⚠️ | 大多数场景不需要，不要过度设计 |

**Best practice**：内部场景**单节点锁足够**，不要上 RedLock（运维复杂、调试困难）。

### 6.2 没有 Redis 的兜底

用 DB 行锁：

```python
class DbDistributedLock:
    @contextmanager
    def acquire(self, thread_id: str, timeout: int = 30):
        conn = self._pool.connection()
        try:
            cur = conn.cursor()
            cur.execute("BEGIN")
            cur.execute(
                "SELECT 1 FROM lock_table WHERE thread_id = ? FOR UPDATE NOWAIT",
                (thread_id,),
            )
            yield
        finally:
            cur.execute("COMMIT")
            conn.close()
```

❌ **延迟比 Redis 高**（1-10ms vs <1ms）
❌ **占用 DB 连接**

但是 **宁可用 DB 锁也不要不锁** —— lost update 比慢一点严重得多。

---

## 七、配置中心集成

### 7.1 增加 from_apollo / from_nacos

```python
@classmethod
def from_apollo(cls, namespace: str = "agent-memory") -> "MemoryConfig":
    raw = apollo_client.get_config(namespace)
    return cls(
        pg_dsn=raw["pg.dsn"],
        pg_pool_max=int(raw.get("pg.pool.max", 20)),
        redis_url=raw["redis.url"],
        ...
    )
```

### 7.2 热更 vs 冷更

| 字段 | 热更 | 实现方式 |
|---|---|---|
| `pg_pool_max` | ✅ | 监听变更 → `pool.resize()` |
| `redis_max_connections` | ✅ | 同上 |
| `checkpoint_ttl_days` | ✅ | 仅影响新写入 |
| `lock_timeout` | ✅ | 全局变量改一下 |
| `pg_dsn` | ❌ | 必须重启 pod |
| `redis_url` | ❌ | 同上 |

**Why DSN 不能热更**：运行中重建连接池会让 in-flight 请求失败，体验比重启 pod 还差。

---

## 八、灰度上线策略

```
Phase 1（双写 + 读旧）：
   Checkpointer → 同时写 PG 和公司 DB
   读仍走 PG
   持续 1 周观察一致性

Phase 2（双写 + 读新）：
   写仍双写
   读切到公司 DB
   持续 3 天观察读路径

Phase 3（停旧写）：
   只写公司 DB
   PG 进入只读，作为应急回滚

Phase 4（清理）：
   完全下线 PG
```

**Why 这个顺序**：
- 任何阶段都可以一键回滚到 Phase 1
- 最大风险窗口是 Phase 2（读新）：如果新 DB 数据有问题，立即切回 Phase 1
- 每个 Phase 至少观察一个完整业务周期

---

## 九、常见坑总览

### 坑 1：dumps_typed 返回 tuple

```python
❌ blob = self.serde.dumps_typed(checkpoint)  # 实际是 tuple
   db.write(blob)  # TypeError

✅ type_str, blob = self.serde.dumps_typed(checkpoint)
```

### 坑 2：psycopg2 BYTEA 返回 memoryview

```python
✅ self.serde.loads_typed((type_str, bytes(blob)))
```

公司 DB 驱动可能直接返回 bytes（更友好），写代码时统一加 `bytes(...)` 防御。

### 坑 3：MySQL 大小写不敏感导致 ULID 排序错

已在 Step 3 详述。**总是显式 COLLATE utf8mb4_bin**。

### 坑 4：DATETIME 精度差异

| DB | 类型 | 精度 |
|---|---|---|
| PG | TIMESTAMPTZ | 微秒 |
| MySQL | DATETIME | 秒（默认）|
| MySQL | DATETIME(6) | 微秒 |

短时间内多次写入 + 用时间戳排序可能撞车。**Best practice**：用 ULID 不依赖时间戳。

### 坑 5：没有 ON CONFLICT 等价语句

```python
# 退化方案（必须事务）
conn.begin()
cur.execute("SELECT 1 FROM table WHERE pk = ?", (pk,))
if cur.fetchone():
    cur.execute("UPDATE table SET ... WHERE pk = ?", (...))
else:
    cur.execute("INSERT INTO table VALUES (?, ?, ...)", (...))
conn.commit()
```

❌ 不开事务 → 并发下两个 SELECT 都返回空，都执行 INSERT，主键冲突
✅ 必须 BEGIN / COMMIT 包裹

### 坑 6：连接池跨 fork 失效

```python
# gunicorn / uwsgi 多 worker 场景
# master 进程创建连接池 → fork → child 继承文件描述符
# 多个 child 共用同一连接 → 数据混乱

✅ 在 worker 启动 hook 里重建连接池（gunicorn 的 post_fork）
```

### 坑 7：锁 timeout 太短

```
timeout=10s
   单次 invoke 平均 8s，长尾到 30s
   业务还在跑 → 锁过期 → 实例 #2 拿到锁 → lost update
   业务跑完 → 释放锁 → 误释放别人的锁

✅ timeout = max(invoke_p99 × 2, 60s)
```

### 坑 8：embedding 维度不匹配

```
旧索引：text-embedding-ada-002，1536 维
切到 bge-large-zh-v1.5，1024 维
→ 索引重建之前所有 search 失败（维度不一致）

✅ 维度变更必须：
   1. 创建 v2 collection（新维度）
   2. 后台批量重建（embed 全表 → 写 v2）
   3. 切流到 v2
   4. 删 v1
```

---

## 十、回归测试清单

迁移完成后必跑的测试：

### 功能性

- [ ] 同 thread 多轮续聊，第 5 轮能引用第 1 轮内容
- [ ] 跨 thread 状态隔离（thread A 改的不影响 thread B）
- [ ] 长期记忆持久化：进程重启后 Store 数据还在
- [ ] StoreItem 的 created_at / updated_at 正确

### 并发

- [ ] 模拟同 thread 并发 10 个请求 → 锁正常工作，no lost update
- [ ] 模拟不同 thread 并发 100 个请求 → 不互相阻塞

### 边界

- [ ] 大对象（消息总长 >1MB）正常落盘 + 恢复
- [ ] 空 thread `get_tuple` 返回 None 不抛异常
- [ ] `put_writes` 同 task_id 重复调用 idempotent

### 故障

- [ ] DB 临时抖动（断网 5s）→ Agent 报错，不静默丢数据
- [ ] embedding 服务挂掉 → 自动降级 ILIKE，打 metric
- [ ] Redis Lock 拿不到 → 报 ConcurrentRequestError

### 性能

- [ ] put P99 < 50ms（PG）/ < 5ms（Redis）
- [ ] get_tuple P99 < 30ms / < 3ms
- [ ] 锁等待 P99 < 100ms

---

## 十一、迁移 Checklist 总览

迁移完成的标准：

- [ ] CompanyCheckpointer 通过所有单元测试
- [ ] CompanyStore 通过所有单元测试
- [ ] CompanyEmbeddingBackend 通过所有单元测试
- [ ] 灰度 Phase 1（双写）观察 1 周无一致性问题
- [ ] 灰度 Phase 2（读新）观察 3 天无回归
- [ ] 监控指标接入 Prometheus（ping / 池占用 / P99）
- [ ] K8s liveness probe 接 ping()
- [ ] 文档更新：DSN 配置示例、回滚预案
- [ ] 同事 Code Review 通过
- [ ] 应急回滚流程演练通过

完成后即可下线 PG / Redis 实现，正式投入公司内部组件。
