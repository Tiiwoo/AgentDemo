# Store 自定义实现指南

本文面向后端开发者，讲解如何在本项目中自定义 `BaseCustomStore` 与 `EmbeddingBackend`，
以满足不同公司基础设施（PostgreSQL / MySQL / Redis / 自研 KV）的接入需求。

参考实现位于：

- `agent_memory/store/base.py` —— 抽象基类与数据结构
- `agent_memory/store/postgres.py` —— PostgreSQL + JSONB 参考实现
- `agent_memory/store/embedding.py` —— Embedding 抽象与内存实现

---

## 1. 职责

Store 在本项目中扮演**跨 thread 的长期记忆 KV 存储**角色，与 Checkpointer 的定位完全不同：

| 维度       | Checkpointer                      | Store                              |
| ---------- | --------------------------------- | ---------------------------------- |
| 作用域     | 单个 thread 内的状态快照          | 跨 thread / 跨用户的持久知识       |
| 写入时机   | 每个图节点执行后自动写入          | 由业务代码显式 `put`               |
| 主键       | `(thread_id, ns, checkpoint_id)`  | `(namespace, key)`                 |
| 典型用途   | 中断恢复、时间旅行                | 用户偏好、长期事实、知识库         |

Store 的核心能力：

- **KV 持久化**：`namespace + key → JSON value`，支持任意嵌套结构。
- **命名空间分层**：用 `tuple[str, ...]` 表达多级隔离（用户、团队、全局）。
- **可选语义检索**：通过注入 `EmbeddingBackend` 在不修改 KV 表结构的前提下叠加向量搜索。
- **可选降级搜索**：未配置向量后端时退化为 SQL 文本匹配（ILIKE / LIKE）。

> **设计原则**：KV 存储与向量索引解耦。许多公司内部 DB 不支持 `pgvector` 或向量类型，
> 因此本项目把向量能力放在独立的 `EmbeddingBackend` 抽象里，可以分别落地到不同存储。

---

## 2. `BaseCustomStore` 接口契约

完整接口定义见 `agent_memory/store/base.py`。下面逐个方法说明语义与必须遵守的约束。

### 2.1 KV 操作

```python
def put(
    self,
    namespace: tuple[str, ...],
    key: str,
    value: dict,
    *,
    index: Any = None,
    ttl: float | None = None,
) -> None: ...
```

- 语义：UPSERT。已存在则覆盖 `value` 并刷新 `updated_at`，不存在则插入。
- `value` **必须是可 JSON 序列化的 dict**。请勿传入 `datetime`、`bytes`、自定义类等。
- 如果 `self.embedding_backend` 不为空，且 `value` 中存在键 `text`（默认 `embed_key`），
  默认同步调用 `embedding_backend.embed()` 与 `index()`；生产高吞吐场景可用
  `sync_index=False` 改为异步索引。

```python
def get(
    self,
    namespace: tuple[str, ...],
    key: str,
    *,
    refresh_ttl: bool = True,
) -> StoreItem | None: ...
```

- 不存在时返回 `None`，**不要抛异常**。调用方依赖 None 判断。

```python
def delete(self, namespace: tuple[str, ...], key: str) -> None: ...
```

- 删除 KV 行后，必须级联从向量索引中移除（`embedding_backend.remove`）。
- 对不存在的 key 调用应静默成功（幂等）。

```python
def list_keys(self, namespace, limit=100, offset=0) -> list[StoreItem]: ...
```

- 仅列出**精确匹配** `namespace` 的项，不含子命名空间。
- 必须支持稳定排序（推荐按 `key` 升序），以保证分页一致。

```python
def list_namespaces(
    self,
    prefix: tuple[str, ...] = (),
    *,
    match_conditions: tuple[Any, ...] | None = None,
    max_depth: int | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[tuple[str, ...]]: ...
```

- 用前缀过滤所有已存在的 namespace；空 prefix 表示全量。
- 返回结果应去重。

### 2.2 搜索

`search()` 已在基类提供默认实现，**子类一般无需重写**：

```python
def search(
    self,
    namespace_prefix: tuple[str, ...] | None = None,
    query: str | None = None,
    *,
    namespace: tuple[str, ...] | None = None,
    filter: dict[str, Any] | None = None,
    limit: int = 10,
    offset: int = 0,
    refresh_ttl: bool = True,
    embed_key: str = "text",
) -> list[StoreItem]:
    """有 embedding_backend 且 query 非空时走语义搜索，否则走文本降级。"""
```

子类只需实现 `_fallback_search()`（无向量或无 query 时如何匹配）。`BaseCustomStore`
已经继承 LangGraph `BaseStore`，并提供 `batch` / `abatch` 桥接实现。

### 2.3 LangGraph `BaseStore` 兼容

`create_react_agent(..., store=store)` 期望拿到的是 LangGraph `BaseStore`。因此
`BaseCustomStore` 不是普通业务 DAO，而是一个兼容层：

| LangGraph 操作 | 桥接到本项目方法 | 返回 |
|---|---|---|
| `GetOp` | `get(namespace, key, refresh_ttl=...)` | `StoreItem | None` |
| `PutOp` | `put(namespace, key, value, index=..., ttl=...)` 或 `delete(...)` | `None` |
| `SearchOp` | `search(namespace_prefix, query, filter, limit, offset)` | `list[StoreItem]` |
| `ListNamespacesOp` | `list_namespaces(match_conditions, max_depth, limit, offset)` | `list[tuple[str, ...]]` |

当前 `PostgresStore` 不实现 TTL 行过期，`ttl` / `refresh_ttl` 参数只是为了兼容
LangGraph API；如果公司实现需要 TTL，请新增 `expires_at` 字段并在 `get/search/list`
路径过滤过期数据。`index` 参数也不直接暴露到底层向量库，项目统一通过 `embed_key`
和 `embedding_backend` 控制索引策略。

### 2.4 生命周期

| 方法      | 何时调用             | 必须做的事                                |
| --------- | -------------------- | ----------------------------------------- |
| `setup()` | 应用启动 / 首次使用  | 建立连接池、建表建索引、调用 backend setup |
| `ping()`  | 健康检查             | 一次轻量请求，异常吞掉返回 False           |
| `close()` | 应用关闭             | 释放连接池、关闭后端                       |

基类还实现了上下文管理协议：

```python
with PostgresStore(dsn=...) as store:
    store.put(("user-42",), "lang", {"value": "zh"})
```

---

## 3. `StoreItem` 数据结构

```python
@dataclass
class StoreItem:
    """Store 中的一条记录。"""
    namespace: tuple[str, ...]
    key: str
    value: dict[str, Any]
    created_at: datetime
    updated_at: datetime
```

字段说明：

- **namespace**：`tuple[str, ...]`，多级命名空间。注意是元组而非字符串，便于 `len()`、切片。
- **key**：字符串主键，namespace 内唯一。
- **value**：任意 JSON 可序列化字典。
- **created_at / updated_at**：必须是 timezone-aware 的 `datetime`（PostgreSQL 用 `TIMESTAMPTZ`）。

**约束**：`StoreItem` 是返回给调用方的不可变视图。子类不要在内部存储这个对象，
应当存储原始行数据，需要时通过 `_row_to_item()` 类似的辅助函数构造。

---

## 4. namespace 设计与最佳实践

### 4.1 元组到字符串的存储约定

为了让任何关系型数据库都能高效索引，namespace 在落库时统一拼接成字符串：

```python
@staticmethod
def _ns_to_str(namespace: tuple[str, ...]) -> str:
    return ".".join(namespace)

@staticmethod
def _str_to_ns(namespace_path: str) -> tuple[str, ...]:
    return tuple(namespace_path.split("."))
```

这意味着 namespace 各级**禁止包含 `.` 字符**。如果业务 ID 中可能含点，请在写入前替换为 `_`。

### 4.2 推荐的命名空间分层

| 层级     | 示例                                  | 用途                       |
| -------- | ------------------------------------- | -------------------------- |
| 用户级   | `("user-42",)`                        | 个人偏好、对话摘要         |
| 用户子域 | `("user-42", "preferences")`          | 类别化的用户配置           |
| 团队级   | `("team-acme",)`                      | 团队共享知识               |
| 团队子域 | `("team-acme", "playbooks")`          | 团队 SOP / 模板            |
| 全局     | `("global", "facts")`                 | 公司级常识、术语表         |

### 4.3 前缀查询

由于使用 `.` 拼接，前缀过滤可以直接用 SQL `LIKE`：

```sql
SELECT DISTINCT namespace_path
FROM store_items
WHERE namespace_path = 'user-42'
   OR namespace_path LIKE 'user-42.%';
```

对应 Python 调用：

```python
store.list_namespaces(prefix=("user-42",))
# → [("user-42", "preferences"), ("user-42", "summary"), ...]
```

> **性能提示**：前缀查询利用 B-tree 的左前缀匹配，`idx_store_ns` 单列索引即可加速。
> 如果命名空间层级超过 4 层，考虑额外维护一张 `namespaces` 表减少 `DISTINCT` 扫描。

---

## 5. PostgreSQL 实现详解

参考实现：`agent_memory/store/postgres.py`。下面拆解关键设计。

### 5.1 基础 DDL 与可选索引

```sql
CREATE TABLE IF NOT EXISTS store_items (
    namespace_path TEXT NOT NULL,
    key            TEXT NOT NULL,
    value          JSONB NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (namespace_path, key)
);

CREATE INDEX IF NOT EXISTS idx_store_ns
    ON store_items (namespace_path);
```

要点：

- **主键 `(namespace_path, key)`** 已经覆盖 `WHERE namespace = ? AND key = ?` 的场景，
  额外的 `idx_store_ns` 是为了 `list_keys` / `list_namespaces` 的范围扫描。
- 参考实现默认只创建基础索引；如果生产环境大量使用 JSON filter，可额外创建
  `GIN (value jsonb_path_ops)` 索引。
- **JSONB** 而非 JSON：JSONB 解析为二进制结构，查询快、支持 GIN 索引。
- **GIN + `jsonb_path_ops`**：仅在使用 `value @> '{"k":"v"}'` 等包含查询时才需要，
  默认不建可减少写入开销。

### 5.2 `psycopg2.extras.Json` 包装

直接传 `dict` 给 psycopg2 不会自动序列化为 JSONB。**必须**用 `Json` 适配器：

```python
import psycopg2.extras
cur.execute(
    "INSERT ... VALUES (%s, %s, %s)",
    (ns_str, key, psycopg2.extras.Json(value)),
)
```

读取时 psycopg2 会把 JSONB 自动反序列化为 `dict`，但保险起见 `_row_to_item` 仍做一次类型判断：

```python
        namespace_path, key, value, created_at, updated_at = row
        # value 可能已经被 psycopg2 自动反序列化为 dict，
        # 也可能是 JSON 字符串，需要兼容处理
        if isinstance(value, str):
            value = json.loads(value)
        return StoreItem(
            namespace=PostgresStore._str_to_ns(namespace_path),
            key=key,
            value=value,
            created_at=created_at,
            updated_at=updated_at,
        )
```

### 5.3 UPSERT

PostgreSQL 9.5+ 的 `ON CONFLICT` 是实现 `put()` 的最佳方式：

```sql
INSERT INTO store_items (namespace_path, key, value)
VALUES (%s, %s, %s)
ON CONFLICT (namespace_path, key)
DO UPDATE SET value = EXCLUDED.value,
              updated_at = NOW();
```

- `EXCLUDED` 引用试图插入的行，避免再次绑定参数。
- `created_at` 不在 `DO UPDATE` 中，自然保留首次写入时间。

### 5.4 连接池

使用 `ThreadedConnectionPool`，因为 LangGraph 的同步执行与 `BaseCheckpointSaver`
的异步线程池兜底都可能从多个线程访问 Store：

```python
self._pool = ThreadedConnectionPool(pool_min, pool_max, dsn)
```

每次操作的标准模板：

```python
conn = self._getconn()
try:
    with conn.cursor() as cur:
        cur.execute(...)
    conn.commit()
finally:
    self._putconn(conn)
```

> **注意**：不要把 `with conn:` 当成自动归还。`with conn:` 只是事务上下文，
> 必须显式调用 `putconn()` 才会归还到池中。

失败路径也要清理事务状态。psycopg2 连接在任意 SQL 报错后会停留在 failed transaction
状态，如果直接归还池里，下一次正常查询也会失败：

```python
def _putconn(self, conn):
    close = False
    try:
        conn.rollback()
    except Exception:
        close = True
    self._pool.putconn(conn, close=close)
```

成功路径上 `rollback()` 没有副作用；失败路径上它把连接恢复到可复用状态。如果连
`rollback()` 都失败，说明连接本身可能坏了，应该 `close=True` 丢弃。

---

## 6. `EmbeddingBackend` 抽象与协作流程

### 6.1 接口

```python
class EmbeddingBackend(ABC):
    """向量检索抽象，独立于 Store 的 KV 存储。"""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """文本转向量。"""

    @abstractmethod
    def index(self, namespace: str, key: str, embedding: list[float]) -> None:
        """将一条记录的向量加入索引。"""

    @abstractmethod
    def remove(self, namespace: str, key: str) -> None:
        """从索引中移除。"""

    @abstractmethod
    def search(self, namespace: str, query_embedding: list[float],
               limit: int = 5) -> list[str]:
        """返回最相似的 key 列表（按相似度降序）。"""
```

注意：

- `namespace` 这里是**字符串**（已经被 Store 拼接过），后端无需关心元组语义。
- `search` 返回 **key 列表**，不返回完整 value。Store 会自己回查 KV 表。

### 6.2 与 Store 的协作时序

**写入流程 `put()`**：

```
caller ──put(ns,key,value)──▶ Store
                               │
                               ├── INSERT ... ON CONFLICT  (KV 表)
                               │
                               └── if backend and value["text"]:
                                       embedding = backend.embed([text])[0]
                                       backend.index(ns_str, key, embedding)
```

**搜索流程 `search()`**：

```
caller ──search(ns, query)──▶ Store
                               │
                               ├── q_emb = backend.embed([query])[0]
                               │
                               ├── keys = backend.search(ns_str, q_emb, limit)
                               │
                               └── for k in keys: get(ns, k) → StoreItem
                                   ──返回 list[StoreItem]──▶ caller
```

### 6.3 为何与 KV 解耦

许多公司的生产环境只允许使用受管 PostgreSQL / MySQL，无法启用 `pgvector` 等扩展。
解耦后可以灵活组合：

| Store              | EmbeddingBackend             | 适用场景                     |
| ------------------ | ---------------------------- | ---------------------------- |
| `PostgresStore`    | `None`                       | 仅 KV，搜索退化为 ILIKE      |
| `PostgresStore`    | `SimpleEmbeddingBackend`     | 单机 demo / 单元测试         |
| `PostgresStore`    | `RedisEmbeddingBackend`      | KV 在 PG，向量在 Redis Stack |
| `PostgresStore`    | `PgvectorEmbeddingBackend`   | 同库不同表，事务隔离         |
| `MySQLStore` (自写)| `MilvusEmbeddingBackend`     | 大规模向量                   |

---

## 7. `SimpleEmbeddingBackend` 参考实现

`embedding.py` 提供的内存实现，可直接用于本地开发与单测：

```python
class SimpleEmbeddingBackend(EmbeddingBackend):
    """纯内存 embedding 后端，用于开发和测试。

    使用 sentence-transformers 本地模型做 embedding，
    numpy 余弦相似度做检索。不需要外部服务。
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self._model_name = model_name
        self._model = None
        # namespace -> {key: embedding_vector}
        self._index: dict[str, dict[str, np.ndarray]] = {}
```

要点：

- **延迟加载模型**：首次 `embed()` 时才下载/加载，避免 import 时阻塞。
- **`normalize_embeddings=True`**：sentence-transformers 已归一化，
  此时余弦相似度等价于点积，可省一次范数计算（实现里仍写了完整公式以备替换模型时正确）。
- **进程内字典存储**：进程重启后向量丢失，仅适合开发；生产请用 Pgvector / Milvus / Redis。

---

## 8. 降级搜索

当 Store 没有注入 `embedding_backend`，或没有传入 `query` 时，`search()` 走子类的 `_fallback_search()`。
PostgreSQL 实现使用 `ILIKE` 在 `value::text` 上做模糊匹配：

```python
        ns_str = self._ns_to_str(namespace)
        pattern = f"%{query}%" if query else None
        conn = self._getconn()
        try:
            with conn.cursor() as cur:
                clauses = ["namespace_path = %s"]
                params: list[Any] = [ns_str]
                if pattern is not None:
                    clauses.append("value::text ILIKE %s")
                    params.append(pattern)
                if filter:
                    clauses.append("value @> %s")
                    params.append(psycopg2.extras.Json(filter))
                params.extend([limit, offset])
                cur.execute(
                    f"""
                    SELECT namespace_path, key, value, created_at, updated_at
                    FROM store_items
                    WHERE {' AND '.join(clauses)}
                    ORDER BY updated_at DESC, key
                    LIMIT %s OFFSET %s
                    """,
                    params,
                )
```

特性与代价：

- **优点**：零额外依赖，开箱即用。
- **缺点**：`value::text ILIKE '%xxx%'` 无法走索引，全表 / 全 namespace 扫描。
- **优化**：业务量大时可在常用文本字段上建表达式索引，例如：

  ```sql
  CREATE INDEX idx_store_value_text
      ON store_items USING GIN ((value->>'text') gin_trgm_ops);
  ```

  并启用 `pg_trgm` 扩展即可加速 `ILIKE`。

---

## 9. `PgvectorEmbeddingBackend` 设计要点

虽然项目尚未提供该实现，下面给出推荐的落地方式，供有 pgvector 环境的团队参考。

### 9.1 表结构

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS store_embeddings (
    namespace_path TEXT     NOT NULL,
    key            TEXT     NOT NULL,
    embedding      VECTOR(384) NOT NULL,   -- 维度匹配模型
    PRIMARY KEY (namespace_path, key)
);

-- IVFFlat 适合 10万~千万 级向量
CREATE INDEX IF NOT EXISTS idx_store_emb_ivfflat
    ON store_embeddings
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);
```

### 9.2 关键 SQL

写入：

```sql
INSERT INTO store_embeddings (namespace_path, key, embedding)
VALUES (%s, %s, %s)
ON CONFLICT (namespace_path, key)
DO UPDATE SET embedding = EXCLUDED.embedding;
```

检索（`<=>` 是 pgvector 提供的余弦距离算子，距离越小越相似）：

```sql
SELECT key
FROM store_embeddings
WHERE namespace_path = %s
ORDER BY embedding <=> %s::vector
LIMIT %s;
```

> 算子速查：`<->` 欧氏距离，`<#>` 负内积，`<=>` 余弦距离。
> 与索引 `vector_cosine_ops` / `vector_l2_ops` / `vector_ip_ops` 必须匹配，否则不走索引。

### 9.3 实现骨架

```python
class PgvectorEmbeddingBackend(EmbeddingBackend):
    def __init__(self, dsn: str, dim: int = 384, model_name: str = ...):
        self._dsn = dsn
        self._dim = dim
        self._model_name = model_name
        self._model = None
        self._pool: ThreadedConnectionPool | None = None

    def embed(self, texts):
        # 与 SimpleEmbeddingBackend 相同
        ...

    def index(self, namespace, key, embedding):
        # UPSERT 到 store_embeddings
        ...

    def remove(self, namespace, key):
        # DELETE
        ...

    def search(self, namespace, query_embedding, limit=5):
        # ORDER BY embedding <=> query LIMIT n
        ...
```

注意：embedding 维度必须与模型输出一致，模型替换时需要数据迁移或重新索引。

---

## 10. 自定义实现检查清单

### 10.1 自定义 `BaseCustomStore`

- [ ] 继承 `BaseCustomStore` 并在 `__init__` 中调用 `super().__init__(embedding_backend=...)`
- [ ] `put` 实现 UPSERT 语义，且当 `value["text"]` 存在时调用 `embedding_backend.index`
- [ ] `get` 不存在时返回 `None`，不抛异常
- [ ] `delete` 同步调用 `embedding_backend.remove`，对不存在的 key 静默成功
- [ ] `list_keys` 仅匹配精确 namespace，提供稳定排序与 `limit/offset` 分页
- [ ] `list_namespaces` 支持前缀过滤、LangGraph `match_conditions`、`limit/offset`，结果去重
- [ ] `_fallback_search(namespace, query, *, limit, offset, filter)` 提供合理的文本匹配实现（或返回空列表）
- [ ] 继承 `BaseCustomStore` 后确认 `batch` / `abatch` 可用，以便能作为 LangGraph `store` 传入 agent
- [ ] 明确 TTL 策略：不支持就忽略兼容参数；支持就落 `expires_at` 并过滤过期数据
- [ ] 归还数据库连接前 rollback，失败则丢弃坏连接
- [ ] `setup` 创建表/索引，并调用 `embedding_backend.setup()`
- [ ] `close` 释放连接池，并调用 `embedding_backend.close()`
- [ ] `ping` 捕获所有异常并返回 bool
- [ ] 多线程安全：使用连接池或锁保护共享连接
- [ ] `StoreItem.created_at / updated_at` 为 timezone-aware
- [ ] namespace 拼接策略与查询策略一致（默认 `.` 分隔，禁用包含 `.` 的段）

### 10.2 自定义 `EmbeddingBackend`

- [ ] `embed` 输入 `list[str]` 输出等长 `list[list[float]]`，向量维度固定
- [ ] `index` 实现 UPSERT，重复 key 直接覆盖
- [ ] `remove` 对不存在的 key 静默成功
- [ ] `search` 返回**按相似度降序**的 `list[str]` key，长度 ≤ `limit`
- [ ] 距离/相似度方向与索引算子一致（pgvector `<=>` 升序、内积降序）
- [ ] `setup` / `close` 管理外部资源（连接池、模型句柄）
- [ ] 模型懒加载，避免 import 阶段下载权重
- [ ] 维度变更时提供迁移文档或脚本
- [ ] 大批量写入提供批接口（可选，性能优化）

完成上述检查后，新的 Store / Backend 即可无缝替换 `PostgresStore` 与 `SimpleEmbeddingBackend`，
应用层代码无需任何改动。

---

## 十一、为什么这样设计 Store（Why & Best Practice）

### 11.1 为什么需要独立的"长期记忆"模块（不是把所有东西塞进 Checkpointer）

很多团队第一反应是"消息历史 + 用户偏好都存 Checkpointer 不就行了"。这是地雷。

| 问题 | Checkpointer 视角 | Store 视角 |
|---|---|---|
| 用户偏好（暗色主题、语言）| 每个 thread 都要复制一遍 | 一次写入，所有 thread 共享 |
| 历史配置模板 | 跨 thread 找不到 | 按用户 namespace 命名查询 |
| 团队共享知识 | 不可能（thread 私有）| `("team-x", "patterns")` 命名空间 |
| 数据生命周期 | 跟 thread 走，TTL 模糊 | 显式生命周期管理 |

**核心原则**：**事实属于用户/团队，不属于会话。**

❌ 反例：把"用户偏好暗色主题"写进 system message 里持久化到 Checkpointer
- 用户开新对话又要重新设置
- 跨 5 个 agent 调用要复制 5 遍

✅ 正解：写进 Store 的 `("user-42", "preferences")` namespace
- 任何 agent / 任何 thread 都能取到
- 用户改偏好只改一处

### 11.2 为什么 namespace 用 tuple 不用单字符串

```python
❌ namespace = "user-42:preferences:theme"   # 字符串拼接
   问题：分隔符冲突（用户名包含冒号）；不能强制层级语义

✅ namespace = ("user-42", "preferences")    # tuple
   key = "theme"
   好处：层级清晰，前缀查询天然（list_namespaces(prefix=("user-42",))）
```

**Best practice**：约定 namespace 的层级语义，全公司统一：
- `("user-{id}", "<bucket>")` — 用户私有
- `("team-{id}", "<bucket>")` — 团队共享
- `("global", "<bucket>")` — 系统级
- 禁用第二段为 `*` 等通配符（保留给查询语法）

### 11.3 为什么搜索接口默认有降级路径

`BaseCustomStore.search()` 设计成：
1. 有 `embedding_backend` 且传入 `query` → 走语义搜索
2. 没有向量后端或 `query` 为空 → 调 `_fallback_search()`（默认 ILIKE / 列表匹配）

**Why**：
- 公司可能没接入向量库，但 Store 的基础 KV 功能必须能用
- embedding 服务抖动时（很常见！）系统不能整体瘫痪
- 一行代码切换：构造时不传 embedding_backend，文本搜索就生效

❌ 反例：search() 强制依赖 embedding，没有 backend 就抛异常
- 用户新建 demo 项目要先部署 embedding 服务才能跑

✅ 正解：渐进式增强（progressive enhancement），向量是锦上添花
- 关闭 embedding 仍可用文本搜索
- 加上 embedding 自动升级为语义搜索

### 11.4 为什么 value 用 JSONB 不用单独的列

❌ 反例：每个业务字段一列
```sql
CREATE TABLE store_items (
    namespace_path TEXT,
    key TEXT,
    theme TEXT,
    language TEXT,
    timezone TEXT,
    ...
);
```
- 加新字段要 DDL，灰度发布有风险
- 不同 namespace 字段不一致导致大量 NULL

✅ 正解：JSONB 列存任意结构
```sql
CREATE TABLE store_items (
    namespace_path TEXT,
    key TEXT,
    value JSONB,
    ...
);
```
- 加字段无需 DDL
- 不同 namespace 各自定义结构
- PG JSONB 支持 GIN 索引、`->` `->>` 查询

**Best practice**：
- value 必须有约定的 schema（建议在应用层用 Pydantic 校验）
- 字段命名稳定（embed_key 默认 "text"，约定俗成）
- 大对象（>1MB）单独走对象存储，value 里只放引用

### 11.5 为什么 EmbeddingBackend 接口故意小（4 个方法）

```python
embed(texts) → vectors
index(ns, key, vector)
remove(ns, key)
search(ns, query_vector, limit) → keys
```

**Why**：
- 接口越小，可替换的实现越多
- 不暴露索引内部细节（HNSW 参数、量化策略）→ 实现可任意优化
- 不返回向量本身（只返回 key），避免大对象往返

**Best practice**：
- 实现里**不要**做 KV 查询（用户传 key 进来 → 自己只查向量库）
- KV 查询由 Store 模块做，因为 Store 才有 KV 连接
- 这样 EmbeddingBackend 实现可以纯无状态部署在 GPU 节点

### 11.6 Best Practice 速查清单

| 场景 | 推荐做法 |
|---|---|
| 用户偏好 | `Store("user-{id}", "preferences")` |
| 跨会话事实 | Store，**不要** Checkpointer |
| 当前会话临时变量 | Checkpointer 自动覆盖，**不需要**单独操作 |
| 长文本搜索 | embedding_backend + `value["text"]` 字段约定 |
| 没有向量库 | 不传 embedding_backend，自动走 ILIKE 降级 |
| 团队共享配置 | `("team-{id}", "config_templates")` |
| 大对象 | 对象存储 + value 存引用 |
| 多语言搜索 | embed_key 改名（如 `text_zh` / `text_en`），分别索引 |
| 删除用户数据（GDPR）| `delete()` + `embedding_backend.remove()` 双删 |

### 11.7 反例集合

**反例 1：用 Checkpointer 存用户偏好**
- 现象：用户在第 5 个 thread 又要重新选主题
- 修复：迁到 Store

**反例 2：namespace 用单字符串拼接**
- 现象：用户名 "user.foo" 导致前缀查询拿到 "user.foo.bar" 也命中
- 修复：tuple + "." 拼接，禁止段内含 "."

**反例 3：search 必须依赖 embedding**
- 现象：embedding 服务挂掉，所有 RAG 路径全挂
- 修复：用 BaseCustomStore.search 的 fallback 机制，加 metric

**反例 4：在 EmbeddingBackend 里自己查 KV 表**
- 现象：迁移到 GPU 集群时 Backend 还要连 PG，部署耦合
- 修复：Backend 只管向量；Store 拿到 keys 后回填
