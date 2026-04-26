# Agent 分布式 Memory & Context 管理系统 — 设计文档

> 日期：2026-04-26
> 状态：待实现

---

## 一、背景与目标

### 问题

我们有一个面向内部用户的"系统配置助手 Agent"，用户分多轮提供信息，Agent 结合文档/经验/MCP 工具来加速复杂系统的接入配置。当前实现处于初期，缺少：

1. **可靠的短期记忆**：当前用本地 SQLite，不适合分布式部署
2. **长期记忆**：无法跨会话记住用户偏好和历史配置模板
3. **上下文管理**：配置类对话容易很长，没有防溢出机制
4. **可替换性**：公司有自有分布式 DB（类 MySQL，不支持向量搜索）和缓存组件（类 Redis），需要能方便地替换底层存储

### 目标

在现有 LangChain/LangGraph 体系上，搭建一个**模块化、可替换**的 memory/context 管理骨架：

- 提供自定义 Checkpointer 和 Store 基类，明确接口契约
- 用 PostgreSQL + Redis 做参考实现，方便对照移植到公司内部组件
- 向量检索与 KV 存储解耦，适配"DB 不支持向量搜索"的约束
- 包含完整的 Agent 组装示例和中文文档

### 约束

- 语言：Python 3.12+，框架基于 LangChain（公司内部有封装层）
- 部署：分布式，Agent 实例无状态，所有状态外置到集中式存储
- 同步优先：只实现 sync 方法，async 由 BaseCheckpointSaver 线程池兜底
- 公司 DB 不支持向量搜索，需要独立的向量检索后端
- 代码注释和文档使用中文

---

## 二、架构总览

```
┌─────────────────────────────────────────────────────┐
│                    负载均衡                           │
└──────┬──────────────┬──────────────┬────────────────┘
       ▼              ▼              ▼
  ┌─────────┐   ┌─────────┐   ┌─────────┐
  │ Agent#1 │   │ Agent#2 │   │ Agent#3 │   ← 完全无状态
  │(无状态) │   │(无状态) │   │(无状态) │
  └────┬────┘   └────┬────┘   └────┬────┘
       │              │              │
       ▼              ▼              ▼
┌─────────────────────────────────────────────────────┐
│                   集中式基础设施                        │
│                                                     │
│  ┌───────────────────┐  ┌─────────────────────────┐ │
│  │ Redis/缓存         │  │ PostgreSQL/分布式DB      │ │
│  │ · Checkpointer    │  │ · Store (长期记忆 KV)    │ │
│  │ · 分布式锁         │  │ · Checkpointer (备选)   │ │
│  └───────────────────┘  └─────────────────────────┘ │
│                                                     │
│  ┌─────────────────────────────────────────────────┐ │
│  │ 向量检索后端（独立）                               │ │
│  │ · Milvus / ES / pgvector / 内存                  │ │
│  └─────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────┘
```

### 四个模块职责

这些模块是职责划分，不是上下级调用链。Checkpointer 和 Store 是并列的持久化入口：前者服务 LangGraph thread 内状态，后者服务跨 thread 长期记忆。

| 模块 | 职责 | 对应目录 |
|---|---|---|
| Context 管理 | 控制送给 LLM 的消息量，防上下文溢出 | `middleware/` |
| 短期记忆 | thread 内 state 快照，支持续聊和崩溃恢复 | `checkpointer/` |
| 长期记忆 | 跨 thread 的用户偏好、配置模板等 | `store/` |
| 向量检索 | 语义搜索能力，独立于 KV 存储 | `store/embedding.py` |

### 核心原则

1. **Agent 实例完全无状态**：所有状态外置，请求可落到任意实例
2. **每个模块独立可替换**：替换公司 DB 时只改对应实现文件
3. **Checkpointer/Saver 存全量，Hook 投影**：完整历史存储，按需裁剪送给 LLM
4. **向量检索与 KV 解耦**：Store 的 KV 操作不依赖向量能力

---

## 三、Checkpointer 模块（短期记忆）

### 3.1 自定义基类

在 LangGraph 的 `BaseCheckpointSaver` 协议之上提供自定义基类，增加分布式场景必需的生命周期接口。

```python
# checkpointer/base.py

class BaseCustomCheckpointer(BaseCheckpointSaver, ABC):
    """分布式 Checkpointer 基类。

    子类必须实现：
    ── 继承自 BaseCheckpointSaver 的 4 个核心方法 ──
    - put(config, checkpoint, metadata, new_versions) -> RunnableConfig
    - get_tuple(config) -> Optional[CheckpointTuple]
    - list(config, *, filter, before, limit) -> Iterator[CheckpointTuple]
    - put_writes(config, writes, task_id, task_path) -> None

    ── 本基类新增的分布式接口 ──
    - setup() -> None        # 初始化存储（建表等），必须幂等
    - ping() -> bool         # 健康检查
    - close() -> None        # 释放连接/连接池
    """
```

### 3.2 表结构（PG 和 Redis 共用逻辑模型）

与现有 SQLite 版本一致，两张表：

**checkpoints 表**：
```sql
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
```

**writes 表**：
```sql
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
```

### 3.3 PostgreSQL 实现要点

- 连接池：`psycopg2.pool.ThreadedConnectionPool(minconn=2, maxconn=20)`
- 写入：`INSERT ... ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id) DO UPDATE`
- 序列化：复用父类 `self.serde.dumps_typed()` / `loads_typed()`
- 健康检查：`SELECT 1`

### 3.4 Redis 实现要点

- 连接池：`redis.ConnectionPool(max_connections=20)`
- 数据结构：
  - checkpoint → Redis Hash：`cp:{thread_id}:{ns}:{cp_id}` → 各字段
  - 时间索引 → Sorted Set：`cp_idx:{thread_id}:{ns}` → member=cp_id, score=时间戳
  - writes → Redis Hash：`wr:{thread_id}:{ns}:{cp_id}:{task_id}` → idx→序列化值
- TTL：可配置，默认 7 天，防止 Redis 内存无限增长
- 序列化：同样复用 `self.serde`

### 3.5 实现自定义 Checkpointer 的检查清单

供公司内部对接时参考：

- [ ] 实现 4 个核心方法 + 3 个生命周期方法
- [ ] 序列化必须用 `self.serde.dumps_typed()` / `loads_typed()` 配对
- [ ] `get_tuple` 无指定 checkpoint_id 时返回最新（按 ULID 字典序 DESC）
- [ ] `get_tuple` 返回 None 表示新会话
- [ ] `put` 返回的 config 必须包含新写入的 checkpoint_id
- [ ] `put_writes` 支持同一 task_id 多次调用（INSERT OR REPLACE 语义）
- [ ] 连接池大小根据实例数和 DB 连接上限计算
- [ ] 健康检查接入公司监控体系

---

## 四、Store 模块（长期记忆）

### 4.1 自定义基类

```python
# store/base.py

@dataclass
class StoreItem:
    """Store 中的一条记录。"""
    namespace: tuple[str, ...]   # 命名空间路径，如 ("user-42", "memories")
    key: str                     # 主键
    value: dict[str, Any]        # 任意 JSON 值
    created_at: datetime
    updated_at: datetime

class BaseCustomStore(BaseStore, ABC):
    """分布式 Store 基类。

    职责：跨 thread 的长期记忆 KV 存储。
    向量检索通过 embedding_backend 可选注入，不影响 KV 基础功能。
    """

    def __init__(self, embedding_backend: EmbeddingBackend | None = None): ...

    # ── KV 基础操作 ──
    @abstractmethod
    def put(
        self,
        namespace: tuple[str, ...],
        key: str,
        value: dict,
        *,
        index=None,
        ttl: float | None = None,
    ) -> None: ...

    @abstractmethod
    def get(
        self,
        namespace: tuple[str, ...],
        key: str,
        *,
        refresh_ttl: bool = True,
    ) -> StoreItem | None: ...

    @abstractmethod
    def delete(self, namespace: tuple[str, ...], key: str) -> None: ...

    @abstractmethod
    def list_keys(self, namespace: tuple[str, ...],
                  limit: int = 100, offset: int = 0) -> list[StoreItem]: ...

    @abstractmethod
    def list_namespaces(
        self,
        prefix: tuple[str, ...] = (),
        *,
        match_conditions=None,
        max_depth: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[tuple[str, ...]]: ...

    # ── 搜索（语义 or 关键词） ──
    def search(
        self,
        namespace_prefix: tuple[str, ...] | None = None,
        query: str | None = None,
        *,
        namespace: tuple[str, ...] | None = None,
        filter: dict[str, Any] | None = None,
        limit: int = 10,
        offset: int = 0,
        embed_key: str = "text",
    ) -> list[StoreItem]:
        """有 embedding_backend 且 query 非空时走语义搜索，否则走文本降级。

        embed_key: value dict 中用于 embedding 的字段名，默认 "text"。
        降级方案：无 embedding_backend 时，用 SQL 的
        value::text ILIKE '%query%' 做简单文本匹配。
        """

    # ── 生命周期 ──
    @abstractmethod
    def setup(self) -> None: ...
    @abstractmethod
    def ping(self) -> bool: ...
    @abstractmethod
    def close(self) -> None: ...
```

### 4.2 PG Store 表结构

```sql
CREATE TABLE IF NOT EXISTS store_items (
    namespace_path TEXT NOT NULL,       -- namespace 用 "." 拼接，如 "user-42.memories"
    key            TEXT NOT NULL,
    value          JSONB NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (namespace_path, key)
);
CREATE INDEX IF NOT EXISTS idx_store_ns ON store_items (namespace_path);
```

### 4.3 namespace 设计

namespace 是一个 tuple，用于隔离不同用户/不同类型的记忆：

```python
# 用户级记忆
("user-42", "preferences")       # 用户偏好
("user-42", "config_templates")  # 历史配置模板

# 团队级共享
("team-dev", "common_patterns")  # 团队通用配置模式

# 全局
("global", "system_defaults")    # 系统默认值
```

存储时用 `"."` 拼接为字符串，查询时用 `LIKE 'user-42.%'` 做前缀匹配。

---

## 五、向量检索模块（Embedding Backend）

### 5.1 抽象接口

```python
# store/embedding.py

class EmbeddingBackend(ABC):
    """向量检索抽象，独立于 Store 的 KV 存储。

    职责：文本 → 向量 → 索引 → 检索。
    Store 在 put/search 时按需调用。
    """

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
        """返回最相似的 key 列表。"""

    def setup(self) -> None: ...
    def close(self) -> None: ...
```

### 5.2 参考实现

**SimpleEmbeddingBackend**（开发/测试用）：
- 纯内存存储，numpy 余弦相似度
- 使用 `sentence-transformers` 本地模型做 embedding
- 不需要外部服务，开箱即用

**PgvectorEmbeddingBackend**（PG 参考实现）：
- 依赖 `pgvector` 扩展
- 额外表 `store_embeddings(namespace_path, key, embedding vector(dim))`
- 用 `<=>` 余弦距离算子做近似搜索

### 5.3 Store 与 Embedding 的协作流程

```
store.put(namespace, key, value)
    │
    ├─ 1. 写入 KV 表（store_items）
    │
    └─ 2. 如果有 embedding_backend：
         ├─ embed(value[embed_key])    # 默认取 value["text"] 做 embedding
         └─ index(namespace, key, embedding)

store.search(namespace, query, limit)
    │
    ├─ 有 embedding_backend：
    │   ├─ embed(query)
    │   ├─ search(namespace, query_embedding, limit) → keys
    │   └─ 用 keys 从 KV 表批量 get
    │
    └─ 无 embedding_backend：
        └─ value::text ILIKE '%query%'（JSONB 文本匹配降级方案）
```

### 5.4 实现自定义 EmbeddingBackend 的检查清单

- [ ] `embed()` 支持批量输入，返回与输入等长的向量列表
- [ ] `index()` 和 `remove()` 必须幂等
- [ ] `search()` 返回的 key 列表按相似度降序
- [ ] 考虑 embedding 维度与模型匹配（如 text-embedding-3-small = 1536 维）
- [ ] 对接外部向量库时注意连接池和超时配置

---

## 六、Middleware 模块（Context 管理）

### 6.1 设计思路

通过 `pre_model_hook` 在每次调用 LLM 前裁剪/压缩消息，防止上下文溢出。
Checkpointer/Saver 始终存全量历史，hook 只影响"这次送给 LLM 的内容"。

### 6.2 消息裁剪（Trimming）

```python
# middleware/trimming.py

def create_trimming_hook(
    max_tokens: int = 4000,
    strategy: str = "last",        # "last" = 保留最近的
    keep_system: bool = True,      # 始终保留 system prompt
    start_on: str = "human",       # 截断后开头必须是 human 消息
) -> Callable:
    """创建消息裁剪 hook。

    用法：
        agent = create_agent(
            model=...,
            pre_model_hook=create_trimming_hook(max_tokens=4000),
        )
    """
```

实现要点：
- 使用 `langchain_core.messages.utils.trim_messages` + `count_tokens_approximately`
- 注意 AIMessage 和 ToolMessage 必须配对，不能砍掉 AI 留下孤儿 Tool
- `keep_system=True` 确保 system prompt 永远在

### 6.3 摘要压缩（Summarization）

```python
# middleware/summarization.py

def create_summarization_hook(
    summary_model,                  # 用小模型做摘要，省成本
    trigger_threshold: int = 10,    # 消息数超过此值触发摘要
    keep_recent: int = 6,           # 保留最近 N 条不摘要
) -> Callable:
    """创建摘要压缩 hook。

    流程：
    1. 消息数 <= trigger_threshold → 不处理
    2. 超过阈值 → 把老消息（除最近 keep_recent 条）送给 summary_model 生成摘要
    3. 返回 system + 摘要 + 最近消息到 llm_input_messages，不污染持久 state
    """
```

实现要点：
- 摘要结果作为 `SystemMessage(f"之前的对话摘要：{summary}")` 投影给本次 LLM 调用
- 默认不使用 `RemoveMessage` 写回 state；需要永久压缩时再显式实现删除语义
- 摘要模型建议用小模型（如 gpt-4o-mini / 公司内部小模型）

### 6.4 两种策略的选择建议

| 场景 | 推荐策略 |
|---|---|
| 配置对话（信息密度高，每条都重要） | Summarization |
| 闲聊/问答（老消息价值递减） | Trimming |
| 混合场景 | 先 Trimming 粗裁，再 Summarization 兜底 |

---

## 七、分布式辅助

### 7.1 分布式锁

防止同一 thread 的请求被多个实例并发处理。

```python
# distributed.py

class DistributedLock:
    """基于 Redis 的分布式锁。

    用法：
        lock = DistributedLock(redis_client)
        with lock.acquire("thread-123", timeout=30):
            result = agent.invoke(...)
    """

    def __init__(self, redis_client, prefix: str = "agent:lock"): ...

    @contextmanager
    def acquire(self, thread_id: str, timeout: int = 30,
                blocking_timeout: int = 5):
        """获取锁，超时抛 ConcurrentRequestError。"""
```

实现要点：
- 使用 `redis-py` 内置的 `redis.lock.Lock`
- timeout：锁自动过期时间（防死锁）
- blocking_timeout：等待获取锁的超时（防长时间阻塞）
- 配置类场景并发冲突概率低，但锁是必要的安全网

### 7.2 连接池管理

```python
# config.py

@dataclass
class MemoryConfig:
    """统一配置。"""

    # PostgreSQL
    pg_dsn: str = "postgresql://user:pass@localhost:5432/agent"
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
        """从环境变量加载配置。"""
```

连接池大小计算公式：
```
单实例 pool_max = DB_max_connections / Agent_实例数 * 0.8
```
例：PG max_connections=100，3 个 Agent 实例 → 每个实例 pool_max ≈ 26

---

## 八、Agent 组装

### 8.1 组装入口

```python
# agent.py

def create_config_assistant(
    model,
    tools: list,
    checkpointer: BaseCustomCheckpointer,
    store: BaseStore | None = None,
    hook: Callable | None = None,
    distributed_lock: DistributedLock | None = None,
) -> CompiledGraph:
    """组装完整的配置助手 Agent。

    参数：
        model: LLM 模型实例
        tools: 工具列表（含 MCP 工具 + RAG 检索工具）
        checkpointer: 短期记忆（Checkpointer 实现）
        store: 长期记忆（Store 实现）
        hook: pre_model_hook（trimming 或 summarization）
        distributed_lock: 可选的分布式锁
    """
```

### 8.2 调用示例

```python
# demo.py

config = MemoryConfig.from_env()

# 初始化各层
checkpointer = RedisCheckpointer(config.redis_url, ...)
store = PostgresStore(config.pg_dsn, ...)
lock = DistributedLock(redis_client)
hook = create_summarization_hook(summary_model, trigger_threshold=10)

# 组装
agent = create_config_assistant(
    model=your_model,
    tools=[search_config_docs, *mcp_tools],
    checkpointer=checkpointer,
    store=store,
    hook=hook,
    distributed_lock=lock,
)

# 调用
with lock.acquire(thread_id):
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "帮我配置 X 系统"}]},
        {"configurable": {"thread_id": thread_id}},
    )
```

---

## 九、完整文件结构

```
agent_memory/
├── __init__.py
├── config.py                    # MemoryConfig 统一配置
├── distributed.py               # DistributedLock 分布式锁
│
├── checkpointer/
│   ├── __init__.py              # 导出 BaseCustomCheckpointer + 实现
│   ├── base.py                  # BaseCustomCheckpointer 基类
│   ├── postgres.py              # PostgresCheckpointer
│   └── redis.py                 # RedisCheckpointer
│
├── store/
│   ├── __init__.py              # 导出 BaseCustomStore + 实现
│   ├── base.py                  # BaseCustomStore + StoreItem
│   ├── postgres.py              # PostgresStore
│   └── embedding.py             # EmbeddingBackend + Simple/Pgvector 实现
│
├── middleware/
│   ├── __init__.py
│   ├── trimming.py              # create_trimming_hook
│   └── summarization.py         # create_summarization_hook
│
├── agent.py                     # create_config_assistant 组装入口
└── demo.py                      # 可运行演示脚本

docs/
├── architecture.md              # 架构总览
├── checkpointer-guide.md        # Checkpointer 自定义实现指南
├── store-guide.md               # Store 自定义实现指南
├── distributed-guide.md         # 分布式部署指南
└── migration-guide.md           # 迁移到公司内部实现的指引

docker-compose.yml               # PG + Redis 本地开发环境
pyproject.toml                   # 依赖
.env.example                     # 环境变量模板
```

---

## 十、依赖

```toml
[project]
dependencies = [
    "langchain>=1.2.15",
    "langchain-openai>=0.2.0",
    "langgraph>=0.4.0",
    "python-dotenv>=1.0.0",
    # Checkpointer / Store
    "psycopg2-binary>=2.9.0",     # PostgreSQL
    "redis>=5.0.0",                # Redis
    # Embedding（可选）
    "numpy>=1.26.0",
    "sentence-transformers>=3.0.0",
    # pgvector（可选）
    # "pgvector>=0.3.0",
]
```

---

## 十一、文档规划

| 文档 | 内容 | 目标读者 |
|---|---|---|
| `architecture.md` | 模块架构、数据流图、部署拓扑、设计决策 | 架构师/Tech Lead |
| `checkpointer-guide.md` | 接口契约、表结构、PG/Redis 实现详解、自定义检查清单 | 后端开发 |
| `store-guide.md` | KV 接口、namespace 设计、向量检索集成、自定义检查清单 | 后端开发 |
| `distributed-guide.md` | 无状态设计、连接池计算、分布式锁、并发控制、监控 | 运维/SRE |
| `migration-guide.md` | 从骨架到公司内部实现的 step-by-step、常见坑 | 接手开发 |

---

## 十二、验证方案

1. **本地验证**：`docker-compose up` 启动 PG + Redis，运行 `demo.py` 验证完整流程
2. **短期记忆**：同一 thread 多轮对话，验证续聊能力
3. **长期记忆**：跨 thread 验证用户偏好持久化
4. **Context 管理**：发送大量消息，验证 trimming/summarization 生效
5. **分布式锁**：模拟并发请求同一 thread，验证锁机制
6. **可替换性**：用 SimpleEmbeddingBackend 替换 PgvectorEmbeddingBackend，验证接口兼容
