# Checkpointer 自定义实现指南

> 面向后端开发：实现公司内部 DB / 缓存的 Checkpointer 子类
> 关联代码：`agent_memory/checkpointer/{base,postgres,redis}.py`

---

## 一、Checkpointer 是什么 / 为什么需要它

Checkpointer 不只是"对话历史存哪里"。它是 LangGraph 实现 **事件溯源 + 状态机快照** 的核心机制。

术语上，很多官方或社区实现会叫 `SomethingSaver`（如 `MemorySaver`、`SqliteSaver`），框架参数则叫 `checkpointer`。在本文里，**Saver 和 Checkpointer 指同一类组件**：实现 `BaseCheckpointSaver` 协议、负责保存/读取 checkpoint 的适配器。`Saver` 不是 Checkpointer 之外的第二套存储。

它解决三类问题：

| 问题 | 没有 Checkpointer 时 | 有 Checkpointer |
|---|---|---|
| 进程重启后用户继续问"刚才说的 X..." | 失忆，回答不上来 | 从最新 checkpoint 恢复 state，无缝续聊 |
| 调试某次错误回答 | 只能看日志 | time-travel 到当时的 checkpoint，重放 |
| 节点跑到一半进程崩了（已发出 API 调用）| 重启后整个 super-step 重跑 → API 重复调用 | writes 表记录已完成的输出，重启后跳过 |

❌ **常见误解**："这就是个 session store / Redis 缓存"。
✅ **正确定位**：是图执行的中间态持久化层，存的是 LangGraph state 的二进制快照，不是对话历史本身。

---

## 二、为什么 Checkpointer/Saver 必须存全量历史（best practice）

**核心原则：Checkpointer/Saver 是真相，Hook 是视图。**

```
❌ 反例：写入前裁剪
    user → trim_messages → save → LLM
    问题：丢失上下文，无法恢复，time-travel 失效

✅ 正解：存全量，调用 LLM 前投影
    user → save (full) → pre_model_hook (project) → LLM
    好处：存储完整、视图按需、互不影响
```

这是 CQRS 模式（Command/Query Responsibility Segregation）的经典应用。

**Best practice**：在实现 `put()` 时，绝不要做任何"裁剪 / 摘要 / 过滤"。原样存储，让 hook 决定 LLM 看什么。

---

## 三、为什么用两张表（checkpoints + writes）

LangGraph 一个 super-step 里可能并发执行多个 node。如果只有 checkpoints 表：

```
节点 A 调用 send_email() 成功
节点 B 调用 LLM 失败
   ↓
进程崩溃，无 checkpoint 写入
   ↓
重启 → 重跑整个 super-step → A 再次发邮件 ❌
```

`writes` 表的作用：每个 task 完成时立即落盘自己的输出。

```
节点 A 完成 → put_writes(task_a, [...])  落盘
节点 B 失败 → 进程崩溃
重启 → get_tuple 读出 checkpoint + 已有 writes → 跳过 A，只重跑 B ✓
```

**Best practice 契约：`put_writes` 必须 idempotent**（同 task_id 多次调用结果一致）。
- PG：`INSERT ... ON CONFLICT DO UPDATE`
- SQLite：`INSERT OR REPLACE`
- Redis：直接 `HSET`（天然覆盖）

---

## 四、为什么 checkpoint_id 用 ULID 而不是 UUID

ULID 设计上 **字典序 = 时间序**：

```
01ARZ3NDEKTSV4RRFFQ69G5FAV   ← 较早（前缀是时间戳）
01ARZ3NDEKTSV4RRFFQ69G5FB1   ← 较晚
```

→ "取该 thread 最新 checkpoint" 直接 `ORDER BY checkpoint_id DESC LIMIT 1`，**不需要单独维护 created_at 索引**。

UUID v4 完全随机：必须额外加 `(thread_id, created_at)` 组合索引才能取最新，写入开销翻倍。

**Best practice**：分布式生成 ID 时优先选有序 ID（ULID / Snowflake / KSUID），减少索引维护成本。

---

## 五、接口契约：BaseCustomCheckpointer

七个必须实现的方法：4 核心（继承自 `BaseCheckpointSaver`）+ 3 生命周期（本基类新增）。

### 5.1 核心方法

#### `put(config, checkpoint, metadata, new_versions) -> RunnableConfig`

- **何时调用**：LangGraph 在每个 super-step 结束时调用，存这一步产生的快照。
- **入参**：
  - `config["configurable"]["thread_id"]`：会话 ID
  - `config["configurable"]["checkpoint_id"]`（可选）：父 checkpoint ID
  - `checkpoint["id"]`：本次要写入的 checkpoint ID（已生成的 ULID）
- **返回值**：必须返回带新 `checkpoint_id` 的 config，LangGraph 用它作为下一步的 `parent_config`
- **关键点**：`parent_checkpoint_id` 取自**入参 config**，不是 checkpoint 对象本身

```python
return {
    "configurable": {
        "thread_id": thread_id,
        "checkpoint_ns": checkpoint_ns,
        "checkpoint_id": checkpoint["id"],   # ← 新写入的
    }
}
```

#### `get_tuple(config) -> Optional[CheckpointTuple]`

- **何时调用**：恢复 state 时（开始一次 invoke / time-travel）。
- **语义**：
  - `config` 指定了 `checkpoint_id` → 取那个特定快照
  - 没指定 → 取该 thread 最新（`ORDER BY checkpoint_id DESC LIMIT 1`）
  - 都没找到 → **返回 `None`**（这是 LangGraph 区分新会话 / 旧会话的契约）
- **必须**同时返回关联的 `pending_writes`，否则崩溃恢复失效

#### `list(config, *, filter, before, limit) -> Iterator[CheckpointTuple]`

- 按时间倒序返回 checkpoints，用于 time-travel UI / 调试
- `before`：分页用，只返回比该 checkpoint 早的（`checkpoint_id < before_id`）
- `filter`：按 metadata 过滤，初期可不实现

#### `put_writes(config, writes, task_id, task_path) -> None`

- 节点产生输出时先调此方法落盘，再合入下一个 checkpoint
- **必须 idempotent**：同 task_id 多次调用必须等价于最后一次
- 不返回值

### 5.2 生命周期方法（本基类新增）

| 方法 | 语义 | 必须 |
|---|---|---|
| `setup()` | 初始化（建表 / 创建连接池），**幂等** | 是 |
| `ping()` | 健康检查，返回 `bool`，不抛异常 | 是 |
| `close()` | 释放资源，幂等 | 是 |

---

## 六、序列化：为什么必须用 self.serde

```python
checkpoint = {
    "id": "01ARZ3...",
    "channel_values": {
        "messages": [
            HumanMessage(content="hi"),                  # ← LangChain 对象
            AIMessage(content="hello", tool_calls=[...])  # ← 嵌套复杂结构
        ],
        "agent_scratchpad": {...}
    }
}

❌ json.dumps(checkpoint)  → TypeError: Object of type HumanMessage is not JSON serializable
✅ self.serde.dumps_typed(checkpoint)  → ("msgpack", b"\x82\xa2id...")
```

`self.serde`（`JsonPlusSerializer`）由父类 `BaseCheckpointSaver.__init__` 注入，能识别所有 LangChain 类型。

**Best practice**：
- `dumps_typed` 返回 `(type_str, bytes)` 二元组
- 反序列化必须把 `type_str` 一起传回：`self.serde.loads_typed((type_str, blob))`
- 不要尝试自己写序列化逻辑（嵌套类型多、版本兼容性麻烦）

---

## 七、PostgreSQL 实现：为什么这样选

### 7.1 ThreadedConnectionPool 而不是单连接

```python
✅ self._pool = ThreadedConnectionPool(minconn=2, maxconn=20, dsn=...)
❌ self._conn = psycopg2.connect(dsn)  # 单连接，多线程瓶颈
```

**Why**：分布式部署下 Agent 进程是多线程（FastAPI / uvicorn），单连接成为序列化瓶颈。

### 7.2 ON CONFLICT DO UPDATE 而不是 INSERT

```sql
INSERT INTO checkpoints (...) VALUES (...)
ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id)
DO UPDATE SET checkpoint_blob = EXCLUDED.checkpoint_blob, ...
```

**Why**：网络重试、负载均衡可能导致同一 checkpoint_id 写两次。`INSERT` 会冲突报错；UPSERT 保证幂等。

### 7.3 BYTEA + psycopg2.Binary()

```python
✅ cur.execute("INSERT ... VALUES (%s)", (psycopg2.Binary(blob),))
❌ cur.execute("INSERT ... VALUES (%s)", (blob,))  # 可能被当字符串编码失败
```

**读出来时**：psycopg2 返回 `memoryview`，必须 `bytes(...)` 转换才能给 `serde.loads_typed`：

```python
checkpoint = self.serde.loads_typed((cp_type, bytes(cp_blob)))
```

### 7.4 复合主键 (thread_id, ns, cp_id)

天然支持按 thread 范围扫描；同时索引 `(thread_id, ns, cp_id DESC)` 优化"取最新"查询。

### 7.5 setup() 中创建连接池（不是 __init__）

```python
✅ def __init__(self, dsn): self._pool = None
   def setup(self): self._pool = ThreadedConnectionPool(...)

❌ def __init__(self, dsn): self._pool = ThreadedConnectionPool(...)
```

**Why**：
- `__init__` 应当无副作用，便于单元测试 mock
- import 时不连 DB，避免配置错时整个应用挂
- `setup()` 必须幂等（重复调用安全）

### 7.6 归还连接前必须清理事务状态

psycopg2 连接在 SQL 执行或 `commit()` 抛异常后，会进入 `InFailedSqlTransaction` 状态。
如果此时直接把连接放回池里，下一次无关请求拿到同一连接也会继续失败。

```python
def _putconn(self, conn):
    close = False
    try:
        conn.rollback()      # 成功路径 rollback 是 no-op，失败路径清理事务状态
    except Exception:
        close = True         # rollback 都失败，说明连接可能坏了，丢弃
    self._pool.putconn(conn, close=close)
```

**原则**：连接池里的连接必须永远是“干净”的。所有 `put` / `put_writes` /
`setup` / `get_tuple` / `list` / `ping` 路径都应在 `finally` 中走统一的 `_putconn()`。

---

## 八、Redis 实现：为什么这样选

### 8.1 Hash + Sorted Set 组合

```
checkpoint 本体     → Hash    cp:{thread_id}:{ns}:{cp_id}
                              字段：checkpoint_type, checkpoint_blob,
                                   metadata_type, metadata_blob,
                                   parent_checkpoint_id

时间索引            → Sorted Set  cp_idx:{thread_id}:{ns}
                              member=cp_id, score=timestamp

writes              → Hash    wr:{thread_id}:{ns}:{cp_id}:{task_id}
                              字段：{idx}:channel, {idx}:value_type, {idx}:value_blob
```

**Why Hash 不是 String + JSON**：
- Hash 支持原子读写多字段（HMGET / HMSET）
- 增量更新只动一个字段不用整体反序列化
- 内存占用更紧凑（小 hash 用 ziplist 压缩）

**Why Sorted Set 做时间索引**：
- ZREVRANGE 取最新 O(log N + M)
- ZREVRANGEBYSCORE 支持 before 分页
- 不需要扫所有 key（生产 Redis SCAN 是大忌）

### 8.2 TTL 默认 7 天

```python
self._redis.expire(hash_key, ttl_seconds)
self._redis.expire(index_key, ttl_seconds)   # 索引也要 TTL！
```

**Why 7 天**：
- 内部用户回访周期 1-3 天
- 7 天覆盖周末未读
- 不让长尾会话占满 Redis 内存

❌ **常见错误**：只给 hash key 设 TTL，sorted set 索引不设 → 索引泄漏，内存仍涨

✅ **Best practice**：每个相关 key 都要 expire；或者上线时跑 `TYPE` + `TTL` 巡检。

### 8.3 decode_responses=False

```python
✅ redis.ConnectionPool.from_url(url, decode_responses=False)
❌ redis.ConnectionPool.from_url(url, decode_responses=True)
```

**Why**：checkpoint blob 是二进制（msgpack）。`decode_responses=True` 会试图按 utf-8 解码 → 报错或数据损坏。

注意：`decode_responses=False` 会让 Redis Hash 里读出的字段和值都变成 `bytes`。blob 必须保留
`bytes`，但 `dumps_typed()` 返回的类型标签（如 `"msgpack"` / `"json"`）在传给
`loads_typed()` 前必须解码回 `str`：

```python
cp_type = raw[b"checkpoint_type"].decode("utf-8")
cp_blob = raw[b"checkpoint_blob"]
checkpoint = self.serde.loads_typed((cp_type, cp_blob))
```

pending writes 的 `value_type` 也同理。否则 serializer 会看到 `b"msgpack"` 这样的标签，
无法匹配它写入时使用的字符串类型名。

---

## 九、PG vs Redis：什么场景选哪个

| 维度 | PostgreSQL | Redis |
|---|---|---|
| 持久性 | 强（fsync）| 弱（默认 RDB/AOF 异步）|
| 单次延迟 | 1-10 ms | < 1 ms |
| 容量上限 | TB 级（可分片）| 受内存限制 |
| TTL 内置 | 否（需 cron）| 是 |
| 复杂查询 | 强（SQL）| 弱（KV）|
| 适用 | 长会话 / 合规审计 / 内部用户 | 短会话 / 高 QPS / 闲聊 |

### 选型 Best Practice

- **配置助手 / 内部用户**：PG 为主（长会话、合规）
- **闲聊机器人 / C 端高 QPS**：Redis 热路径 + PG 异步备份冷路径
- **混合方案**：Redis 7 天热数据，过期后自动从 PG 拉回（实现一个 `LayeredCheckpointer`）

❌ **不要双写**：选一个为主，另一个仅作缓存或备份；同时写两边一致性问题极难处理。

---

## 十、自定义实现检查清单（每条都解释 Why）

实现公司内部 DB / 缓存的子类时按这个清单核对：

### 必须项

- [ ] 实现 4 个核心方法（put / get_tuple / list / put_writes）
  - *Why*：`BaseCheckpointSaver` 接口契约
- [ ] 实现 3 个生命周期方法（setup / ping / close）
  - *Why*：分布式部署下需要明确的初始化和健康检查
- [ ] 序列化只用 `self.serde.dumps_typed` / `loads_typed`
  - *Why*：LangChain 类型只能由它处理
- [ ] `get_tuple` 无 `checkpoint_id` 时返回最新
  - *Why*：LangGraph 续聊场景的隐式契约
- [ ] `get_tuple` 找不到时返回 `None`，不抛异常
  - *Why*：LangGraph 用 `None` 区分"新会话"
- [ ] `put` 返回的 config 必须带新 `checkpoint_id`
  - *Why*：LangGraph 用它作为下一步的 `parent_config`
- [ ] 所有连接池实现归还连接前 rollback 或丢弃坏连接
  - *Why*：避免一个失败事务污染后续正常请求
- [ ] `put_writes` 必须 idempotent（同 task_id 多次调用等价）
  - *Why*：网络重试不能产生重复数据
- [ ] `setup` 必须幂等（重复调用安全）
  - *Why*：服务重启 / 多实例同时启动时不能报错
- [ ] `ping` 不抛异常，永远返回 bool
  - *Why*：接 K8s liveness probe，异常会让 probe 误判

### 推荐项

- [ ] 连接池在 `setup()` 而不是 `__init__` 创建
  - *Why*：便于单元测试和延迟初始化
- [ ] 使用 ULID（或同等有序 ID）作为 `checkpoint_id`
  - *Why*：字典序 = 时间序，省一个索引
- [ ] 复合主键 `(thread_id, ns, cp_id)`
  - *Why*：天然支持 thread 范围扫描
- [ ] `close()` 幂等
  - *Why*：异常路径上多次调用不出错

---

## 十一、常见坑

### 坑 1：dumps_typed 返回 tuple 不是 bytes

```python
❌ blob = self.serde.dumps_typed(checkpoint)
   redis.hset(key, "blob", blob)  # TypeError: tuple is not bytes-like

✅ type_str, blob = self.serde.dumps_typed(checkpoint)
   redis.hset(key, mapping={"blob": blob, "type": type_str})
```

### 坑 2：psycopg2 BYTEA 返回 memoryview

```python
❌ self.serde.loads_typed((type_str, blob))  # TypeError if blob is memoryview

✅ self.serde.loads_typed((type_str, bytes(blob)))
```

### 坑 3：Redis Hash 字段值不能是 int

```python
❌ redis.hset(key, mapping={0: "value"})  # int field 报错

✅ redis.hset(key, mapping={"0": "value"})
```

### 坑 4：Redis type tag 不能直接用 bytes

```python
❌ self.serde.loads_typed((raw[b"type"], raw[b"blob"]))
   # raw[b"type"] 是 b"msgpack"，不是 "msgpack"

✅ type_str = raw[b"type"].decode("utf-8")
   self.serde.loads_typed((type_str, raw[b"blob"]))
```

### 坑 5：parent_checkpoint_id 取错地方

```python
❌ parent = checkpoint.get("parent_id")  # checkpoint 对象没这个字段

✅ parent = config["configurable"].get("checkpoint_id")  # 来自入参 config
```

### 坑 6：锁的位置

```python
❌ class MyCheckpointer:
       def put(self, config, ...):
           with self.lock:  # 锁在 Checkpointer 内 → 粒度错位（保护不到 LLM 调用）
               ...

✅ # 锁在 invoke 外面包
   with distributed_lock.acquire(thread_id):
       agent.invoke(...)
```

### 坑 7：utf8 不敏感排序导致 ULID 错乱（MySQL 迁移）

MySQL 默认 `utf8mb4_general_ci` 大小写不敏感 → ULID 中 `A` 和 `a` 视为相等 → 排序错乱。

```sql
✅ checkpoint_id VARCHAR(26) COLLATE utf8mb4_bin NOT NULL
```

---

## 十二、附：与 SQLite 学习版的对照

参考实现 `saver/sqlite_saver.py` 是单进程学习版，分布式场景的差异：

| 维度 | SQLite 学习版 | 分布式版 |
|---|---|---|
| 连接 | 单连接 + threading.Lock | 连接池 |
| 写入冲突 | INSERT OR REPLACE | ON CONFLICT DO UPDATE |
| 生命周期 | `_setup()` 私有方法 | 公开 `setup()` 接口 |
| 健康检查 | 无 | `ping()` |
| TTL | 无 | Redis 默认 7 天 |
| 多实例 | 不支持 | 支持任意水平扩容 |

迁移路径：先理解学习版的核心逻辑，再加上 "连接池 + UPSERT + 生命周期" 三件套。
