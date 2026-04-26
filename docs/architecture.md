# Agent 分布式 Memory 架构设计

> 面向架构师 / Tech Lead 的系统级设计文档
> 关联代码：`agent_memory/`
> 关联规范：`docs/superpowers/specs/2026-04-26-agent-memory-design.md`

---

## 一、总览

本系统在 LangChain / LangGraph 之上构建了一套 **分层、可替换、面向分布式部署** 的 Agent 记忆与上下文管理骨架。整体划分为四个可替换模块，分别承担：上下文裁剪、短期状态、长期记忆、语义检索。

图中上下排列只是阅读顺序，不代表调用链或依赖链。尤其是 **Checkpointer 和 Store 是并列的持久化入口**：Checkpointer 负责 LangGraph thread 内状态恢复，Store 负责跨 thread 的长期记忆。

### 1.1 四个模块架构图

```
┌──────────────────────────────────────────────────────────────────┐
│                        Application / Caller                       │
│                  (HTTP / RPC / IM Bot / CLI)                      │
└─────────────────────────────┬────────────────────────────────────┘
                              │ invoke(messages, config)
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                         Agent Runtime                             │
│        agent_memory/agent.py · build_agent(...)                   │
│   ┌─────────────────────────────────────────────────────────┐    │
│   │ ① Context 层（middleware/）                              │    │
│   │   · TrimmingMiddleware    -> 按 token 裁剪              │    │
│   │   · SummarizationMiddleware -> 历史摘要折叠             │    │
│   │   职责：决定真正喂给 LLM 的消息子集（投影）              │    │
│   └─────────────────────────────────────────────────────────┘    │
│   ┌─────────────────────────────────────────────────────────┐    │
│   │ ② Checkpointer 模块（checkpointer/）                     │    │
│   │   · BaseCustomCheckpointer (base.py)                    │    │
│   │   · PostgresCheckpointer   (postgres.py)                │    │
│   │   · RedisCheckpointer      (redis.py)                   │    │
│   │   职责：thread 内 state 全量快照 + writes 中间结果       │    │
│   └─────────────────────────────────────────────────────────┘    │
│   ┌─────────────────────────────────────────────────────────┐    │
│   │ ③ Store 模块（store/）                                   │    │
│   │   · BaseCustomStore (base.py) · StoreItem               │    │
│   │   · PostgresStore   (postgres.py)                       │    │
│   │   职责：跨 thread 的长期 KV 记忆 (namespace, key)→value │    │
│   └─────────────────────────────────────────────────────────┘    │
│   ┌─────────────────────────────────────────────────────────┐    │
│   │ ④ Embedding 层（store/embedding.py）                     │    │
│   │   · EmbeddingBackend                                    │    │
│   │   · SimpleEmbeddingBackend / 可替换 Milvus、ES、pgvector │   │
│   │   职责：向量化 + 语义检索，独立于 KV 存储                │    │
│   └─────────────────────────────────────────────────────────┘    │
└─────────────────────────────┬────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                   集中式存储 / 基础设施                            │
│   PostgreSQL · Redis · Milvus/ES/pgvector · LLM Provider          │
└──────────────────────────────────────────────────────────────────┘
```

### 1.2 设计要旨

四个模块之间通过 **接口抽象 + 依赖注入** 解耦，任何一个模块的替换均不应触及其他模块：

- **Context 层** 是纯函数式的「消息投影器」，不持有状态。
- **Checkpointer 模块** 是 thread 维度的「状态机快照」，由 LangGraph runtime 自动读写，强一致、可恢复。
- **Store 模块** 是 user/tenant 维度的「KV 长期记忆」，由工具、middleware 或业务逻辑按需读写，最终一致、可命名空间隔离。
- **Embedding 层** 是 Store 的可选副本索引，纯读链路。

换句话说，Store 不是 Checkpointer 的下层，也不会从 Checkpointer 自动派生数据。它们只是都挂在 Agent Runtime 旁边：一个保存“这条 thread 运行到哪里了”，另一个保存“这个用户/团队长期知道什么”。

---

## 二、数据流图

下面给出一个完整 turn 的端到端数据流，覆盖请求进入、状态读取、LLM 调用、状态落盘、长期记忆写入的完整链路。

```
 用户请求 (thread_id="t1", user_id="u42", text="给我接入 Foo 系统")
   │
   ▼
┌───────────────────────────────────────────┐
│  ① 入口 / 路由（无状态 Agent 实例 N#i）     │
│     build_agent(...).invoke(input, config) │
└──────────┬────────────────────────────────┘
           │ config = {"configurable":{"thread_id":"t1","user_id":"u42"}}
           ▼
┌───────────────────────────────────────────┐
│  ② Checkpointer.get_tuple(config)          │
│     PG/Redis ──► 取最新 checkpoint (ULID)   │
│     还原 messages、scratchpad、step 等      │
└──────────┬────────────────────────────────┘
           │ state(restored)
           ▼
┌───────────────────────────────────────────┐
│  ③ Store.search(("u42","memories"), q)     │
│     可选：由工具 / middleware / 业务决定是否读取 │
│     · KV 直查：用户偏好、模板               │
│     · EmbeddingBackend.search(q) 取 top-k 语义记忆 │
│     合并进 system prompt                    │
└──────────┬────────────────────────────────┘
           │ enriched_state
           ▼
┌───────────────────────────────────────────┐
│  ④ Middleware 链（投影）                    │
│   Trimming(max_tokens=8k)                  │
│   └─► Summarization(threshold=12 turns)    │
│   产出 messages_to_llm（不写回 state）      │
└──────────┬────────────────────────────────┘
           │ projected_messages
           ▼
┌───────────────────────────────────────────┐
│  ⑤ LLM 调用 / Tool 调用循环                 │
│   每个 node 完成后：                        │
│     Checkpointer.put_writes(config, ...)   │
│     · 单节点中间结果先落 writes 表          │
│     · 防止崩溃后重复执行副作用 tool         │
└──────────┬────────────────────────────────┘
           │ node outputs
           ▼
┌───────────────────────────────────────────┐
│  ⑥ Checkpointer.put(config, ckpt, meta)    │
│     · 全量 state 快照 (ULID 单调递增)       │
│     · INSERT ... ON CONFLICT DO UPDATE     │
│     · 返回新 config，含 checkpoint_id       │
└──────────┬────────────────────────────────┘
           │
           ▼
┌───────────────────────────────────────────┐
│  ⑦ 长期记忆抽取（可选 hook / 工具调用）      │
│     Store.put(("u42","memories"), key, v)  │
│     EmbeddingBackend.index(namespace, key, vector) │
└──────────┬────────────────────────────────┘
           │ response
           ▼
        用户响应
```

### 2.1 关键不变量

- **写顺序**：先 `put_writes`（节点级）→ 再 `put`（图级），保证崩溃中点可恢复。
- **典型访问顺序**：先 Checkpointer 恢复 thread 内 state，再按需读 Store / Embedding 补充长期记忆；这是运行时顺序，不是模块依赖关系。
- **投影只读**：Middleware 不允许写回 state，否则破坏 checkpoint 的 replayability。

---

## 三、部署拓扑

```
                        ┌────────────────────────────┐
                        │       Public Ingress        │
                        │    (HTTPS / WebSocket)      │
                        └──────────────┬─────────────┘
                                       │
                       ┌───────────────▼───────────────┐
                       │   L7 LoadBalancer / API GW    │
                       │  · sticky?  → 否，纯轮询      │
                       │  · 路由键   → 无              │
                       └──┬──────────┬──────────┬─────┘
                          │          │          │
                ┌─────────▼─┐  ┌─────▼─────┐  ┌─▼────────┐
                │ Agent #1  │  │ Agent #2  │  │ Agent #N │
                │ (无状态)  │  │ (无状态)  │  │ (无状态) │
                │ Pod/容器  │  │ Pod/容器  │  │ Pod/容器 │
                └────┬──────┘  └────┬──────┘  └────┬─────┘
                     │              │              │
        ┌────────────┴──────────────┴──────────────┴─────────────┐
        │                  集中式存储平面                          │
        │                                                         │
        │  ┌──────────────────┐    ┌────────────────────────────┐ │
        │  │   Redis Cluster  │    │   PostgreSQL (HA / Patroni)│ │
        │  │  · Checkpointer  │    │   · Store (长期记忆 KV)     │ │
        │  │  · 分布式锁/限流  │    │   · Checkpointer (备选)    │ │
        │  │  · TTL=7d         │    │   · 连接池 2~20            │ │
        │  └──────────────────┘    └────────────────────────────┘ │
        │                                                         │
        │  ┌────────────────────────────────────────────────────┐ │
        │  │  Vector Backend (独立)                              │ │
        │  │   Milvus / Elasticsearch / pgvector / 内存(dev)     │ │
        │  └────────────────────────────────────────────────────┘ │
        │                                                         │
        │  ┌────────────────────────────────────────────────────┐ │
        │  │  Observability: Prometheus / OTel / Loki           │ │
        │  │   ping() 指标接入 SLO 看板                          │ │
        │  └────────────────────────────────────────────────────┘ │
        └─────────────────────────────────────────────────────────┘
                                       │
                              ┌────────▼─────────┐
                              │   LLM Provider   │
                              │  OpenRouter/自建  │
                              └──────────────────┘
```

### 3.1 拓扑要点

- Agent Pod 横向扩缩容由 HPA 驱动，CPU + 队列长度双指标。
- 不需要 sticky session：任何请求可路由到任意实例（详见 §4.1）。
- Redis 与 PostgreSQL 都建议跨 AZ 部署；Redis 用 Cluster + 主从，PG 用 Patroni / 公司 HA 方案。
- 向量后端独立伸缩，写入路径可异步化（`Store.put` 后投递到 `EmbeddingBackend.index`）。
- `BaseCustomCheckpointer.ping()` 与 `BaseCustomStore.ping()` 暴露给探针 / 监控（参考 `agent_memory/checkpointer/base.py`）。

---

## 四、核心设计决策

### 4.1 为什么 Agent 实例无状态

| 维度 | 有状态 | **无状态（本方案）** |
|---|---|---|
| 水平扩展 | 需 sticky session / 分片 | 任意实例可处理任意请求 |
| 故障恢复 | 实例宕机即丢内存 | 仅重放 checkpoint |
| 部署复杂度 | 需考虑 drain / 状态迁移 | rolling update 零成本 |
| 可观测性 | 状态散落在内存 | 状态可在 DB 中直接查询 |

实现上，`agent_memory/agent.py::build_agent` 每次 `invoke` 都通过传入的 `config.configurable.thread_id` 从 Checkpointer 反序列化 state，结束后再写回。**所有跨请求信息都强制经过外部存储**，使 Pod 完全可被替换。

### 4.2 为什么 Checkpointer/Saver 存全量、Hook 投影

LangGraph 的 `BaseCheckpointSaver` 语义要求 **可重放 (replayable)**：即任意历史 checkpoint + 后续 writes 必须能复现执行。如果 Checkpointer/Saver 只存裁剪过的消息，重放会丢失上下文，甚至触发不一致的工具调用。

这里的 Saver 不是额外一层，而是 `BaseCheckpointSaver` 实现类常见的历史命名。本文把 `Saver` 和 `Checkpointer` 视为同一类组件：它们都负责 checkpoint 的保存和恢复。

因此本系统坚持：

- **Checkpointer/Saver（`checkpointer/postgres.py`、`redis.py`）** 序列化 **完整 state**（含全部历史消息），通过 `self.serde.dumps_typed()` 配对存取。
- **Middleware（`middleware/trimming.py`、`summarization.py`）** 在调用 LLM 前对消息做 **只读投影**，结果不写回 state。

这种「**存储全量、消费投影**」模式带来：

- 历史可审计、可回放、可 fork。
- 投影策略（按 token 截断、摘要折叠）可在线灰度替换，无需迁移数据。
- 上下文窗口策略变更不会污染已有 checkpoint。

### 4.3 为什么向量检索独立于 KV

公司自有分布式 DB **不支持向量搜索**，且大多数企业向量库（Milvus、ES）有独立的运维、扩缩容节奏。

设计上：

- `BaseCustomStore` 的 KV 接口（`get` / `put` / `delete` / `list_keys` / `list_namespaces`）**不引用**任何向量类型。
- 向量能力通过 `embedding_backend: EmbeddingBackend | None` **可选注入** 到 Store 实现中。
- `Store.search(namespace_prefix, query)` 在 `embedding_backend is None` 或 `query` 为空时退化为文本 / 列表匹配，避免硬依赖。

收益：

- KV 可承载在公司既有 DB 上，向量可独立选型。
- 向量索引重建（换模型、换维度）不影响 KV 数据。
- 读链路可分级：先 KV 精确命中 → 再向量召回，节省成本。

### 4.4 为什么只实现 sync 方法

- LangGraph 的 `BaseCheckpointSaver` 已为 `aput / aget_tuple / alist / aput_writes` 提供 **基于线程池的 async 兜底**，sync 实现即可在 async 调用方下工作。
- 公司内部 DB / 缓存客户端多为 sync，硬写 async 反而引入 `asyncio.to_thread` 包装层。
- 调试、栈追踪、连接池行为更直观。
- 一旦未来确实需要 native async（如高并发 streaming），可在子类按需覆盖 `a*` 方法，**不破坏现有契约**。

权衡风险：在极高并发下线程池可能成为瓶颈，需通过 Pod 数量横向扩展弥补。

---

## 五、每层职责对照表

| 层 | 主要类 / 文件 | 写入触发 | 读取触发 | 一致性 | 失效域 | 替换成本 |
|---|---|---|---|---|---|---|
| Context | `middleware/trimming.py`、`middleware/summarization.py` | 不写 | 每次 LLM 调用前 | N/A（纯函数） | 进程内 | 极低，热替换 |
| Checkpointer | `checkpointer/base.py::BaseCustomCheckpointer`、`postgres.py`、`redis.py` | 每个节点 / 每个 turn | turn 开始 / 重放 | thread 内强一致 | thread | 实现 7 个接口 |
| Store | `store/base.py::BaseCustomStore`、`store/postgres.py` | 工具或 hook 显式写 | turn 开始 / 工具调用 | 跨 thread 最终一致 | namespace | 实现 KV + LangGraph BaseStore 接口 |
| Embedding | `store/embedding.py::EmbeddingBackend`、`SimpleEmbeddingBackend` | Store 写后异步上索引 | `Store.search` 时 | 异步、可重建 | 索引集合 | 替换后端 + 重建 |

### 5.1 接口契约速览

`BaseCustomCheckpointer`（继承 `BaseCheckpointSaver`）必须实现：

- 核心 4 件套：`put` / `get_tuple` / `list` / `put_writes`
- 生命周期 3 件套：`setup()` / `ping() -> bool` / `close()`

`BaseCustomStore` 必须实现：

- KV：`get` / `put` / `delete` / `list_keys` / `list_namespaces`
- 语义：`search(namespace_prefix, query=None, *, filter, limit, offset)`（可委托 embedding backend）
- LangGraph Store：`batch` / `abatch` 由 `BaseCustomStore` 提供默认桥接实现
- 生命周期：`setup()` / `ping()` / `close()`

`EmbeddingBackend` 必须实现：

- `embed(texts) -> list[Vector]`
- `index(namespace, key, embedding)`
- `search(namespace, query_embedding, *, limit) -> list[key]`
- `remove(namespace, key)`

---

## 六、存储选型权衡：Redis vs PostgreSQL 做 Checkpointer

两种实现在 `agent_memory/checkpointer/postgres.py` 与 `redis.py` 中并存，可在 `agent_memory/config.py` 中切换。下表对比关键维度：

| 维度 | **Redis Checkpointer** | **PostgreSQL Checkpointer** |
|---|---|---|
| 写入延迟 | P99 ~1–3 ms | P99 ~5–20 ms |
| 读取延迟 | 内存级，亚毫秒 | 索引命中 ~1–5 ms |
| 持久化 | RDB/AOF，可能秒级丢失 | WAL，提交即持久 |
| 容量 | 受内存限制，需 TTL | TB 级，按磁盘 |
| 历史回放 | TTL 过期即丢失 | 永久保留，可审计 |
| 事务 | 单 key 原子，多 key 需 Lua | 完整 ACID，跨表事务 |
| 索引能力 | Sorted Set 时间线 | B-Tree、复合索引、JSONB |
| 备份恢复 | RDB 快照 / AOF 重放 | pg_basebackup + WAL |
| 运维心智 | 内存监控、淘汰策略 | 连接池、vacuum、膨胀 |
| 成本 | 内存贵 | 磁盘便宜 |

### 6.1 Redis 适用场景

- **短生命周期会话**：如客服机器人、临时任务，TTL 7 天即可。
- **极低延迟要求**：用户体感交互（流式 typing）每个 token 都要快。
- **高并发轻负载**：QPS 上万、单 checkpoint 体积小（< 256 KB）。
- **配合分布式锁**：同一 thread 并发请求需互斥，Redis 天然合适。

不适合：长期审计、合规留存、需要复杂查询历史。

### 6.2 PostgreSQL 适用场景

- **配置助手类长会话**：单 thread 跨天/跨周，需要稳定持久化。
- **合规与审计**：要求完整保留每一步状态供回溯。
- **复杂查询**：按 metadata 维度过滤、按时间范围分析、跨 thread 聚合。
- **大体积 state**：单 checkpoint 上百 KB，Redis 内存代价过高。

不适合：极端低延迟（< 1 ms）的交互、临时会话占满 WAL 的场景。

### 6.3 混合策略（推荐）

生产环境可以两者并用，按 thread 分层：

```
            ┌────────────────────────┐
   写入  ──►│  RedisCheckpointer     │  热路径，TTL=24h
            └─────────┬──────────────┘
                      │ async flush
                      ▼
            ┌────────────────────────┐
            │  PostgresCheckpointer  │  冷路径，永久保留
            └────────────────────────┘
```

- Redis 作为 L1：服务在线读写。
- PG 作为 L2：异步双写或 CDC 落库，承担审计与冷查询。
- 故障切换时，新实例先查 Redis，未命中再回源 PG，并回填 Redis。

实现层面只需在 `BaseCustomCheckpointer` 之上再包一个 `LayeredCheckpointer`，保持上层 Agent 完全无感。

---

## 七、附录：扩展点速查

| 想替换 | 改这里 | 不需要改 |
|---|---|---|
| 短期记忆后端 | 新增 `checkpointer/<vendor>.py`，继承 `BaseCustomCheckpointer` | Agent / Store / Middleware |
| 长期记忆后端 | 新增 `store/<vendor>.py`，继承 `BaseCustomStore` | Agent / Checkpointer / Middleware |
| 向量后端 | 新增 `EmbeddingBackend` 实现，注入 Store | Store KV 逻辑 |
| 上下文裁剪策略 | 新增 `middleware/<strategy>.py` | Checkpointer / Store |
| LLM Provider | 改 `agent_memory/agent.py` 内的 model 构造 | 其他三层 |

> 任何新增实现都应同时补：`setup()` 幂等性测试、`ping()` 接监控、序列化往返测试（`dumps_typed` ↔ `loads_typed`）。

---

## 八、为什么这样设计 Context 与 Memory（核心思想）

### 8.1 Context（上下文）和 Memory（记忆）不是同一件事

很多团队混淆了这两个概念，结果系统要么"记不住"，要么"token 爆炸"。本设计明确拆分：

| 概念 | 本质 | 寿命 | 谁负责 |
|---|---|---|---|
| **Context** | 这次 LLM 调用真正看到的消息子集 | 单次 invoke | Middleware（trimming/summarization）|
| **Short-term Memory** | thread 内多轮 state 的快照链 | thread 生命周期 | Checkpointer |
| **Long-term Memory** | 跨 thread 的事实/偏好/模板 | 永久 | Store |

**Best practice**：在每个新功能上线前，先回答三个问题：
1. 这条信息在 thread 内多轮都要用 → Checkpointer 已自动覆盖
2. 这条信息要让用户下次新会话也能用 → 写 Store
3. 这条信息只对当前问题相关 → 临时塞进 prompt 即可，不用持久化

### 8.2 为什么"Checkpointer/Saver 存全量 + Hook 投影"是核心 best practice

```
❌ 反模式：Checkpointer 写入前裁剪
    user → trim → save → LLM
    问题：丢失上下文，无法恢复，无法 time-travel

✅ 正模式：Checkpointer 全量，Hook 投影
    user → save (full) → hook (project) → LLM
    好处：存储是真相，每次调用按需裁剪，互不影响
```

这本质是 **CQRS（写/读分离）** 模式：
- **写模型**（Checkpointer）追求完整性、可恢复性
- **读模型**（Hook）追求成本可控、贴近场景

不同 hook 可以从同一份数据投影出不同视图：
- 主对话用 trimming，留最近 4k token
- 调试面板用 full，看完整历史
- 摘要任务用 summarization，老消息折叠成 SystemMessage

### 8.3 为什么向量检索必须独立于 KV

很多团队把向量字段塞主表，看似省事，迁移时变成噩梦。

```
❌ 耦合：store_items(namespace, key, value, embedding vector(1536))
    问题：迁移到 MySQL/TiDB（不支持向量）→ 整个 Store 重写

✅ 解耦：
    store_items(namespace, key, value)            ← 事实表
    store_embeddings(namespace, key, vector)      ← 索引表（可选，可重建）
```

**核心原则**：**事实不能丢，索引可以重建**。把向量当作 KV 的"二级索引"，KV 写完后异步建索引；搜索失败时降级到 ILIKE 文本匹配（已在 `BaseCustomStore.search` 实现）。

### 8.4 为什么 Agent 必须无状态

```
❌ 反模式：Agent 进程内缓存 thread state
    LB 把 t1 的请求路由到 instance#2 → 找不到内存里的 state → 当成新会话
    扩缩容时丢数据，灰度发布有损

✅ 正模式：所有 mutable state 外置到集中存储
    任意请求落到任意实例，行为一致
    水平扩容零成本，故障切换无感
```

**Best practice 检查清单**：
- 进程内只放 **不可变** 数据：模型 client、连接池句柄、配置常量
- 任何 `self._cache_for_thread = ...` 都是危险信号
- 单元测试时 fork 一个新进程跑同一个 thread_id，结果应该一致

### 8.5 Best Practice 总览（10 条核心准则）

1. **拆开 Context 和 Memory**：先问"这次需要的视图"还是"持久的事实"
2. **存全量裁视图**：Checkpointer/Saver 永远存原始消息，Hook 决定送什么给 LLM
3. **短期靠 Checkpointer，长期靠 Store**：thread 内续聊和跨 thread 偏好用不同的层
4. **向量与 KV 解耦**：事实在 KV，向量是可重建索引
5. **降级要显式**：embedding 挂了自动走 ILIKE，但要打 metric/alert
6. **Agent 实例完全无状态**：任何进程内缓存都是地雷
7. **ID 用 ULID**：字典序 = 时间序，省一个 created_at 索引
8. **序列化用 self.serde**：LangChain 类型只有它能正确处理
9. **锁的粒度 = thread_id**：不要粗化到 user，会误伤并发会话
10. **同步先行**：BaseCheckpointSaver 的线程池兜底足够，async 等压测瓶颈再上

### 8.6 反例集合（生产事故复盘式）

**事故 1：直接在 Checkpointer/Saver 里裁消息**
- 现象：用户问"我们之前讨论过 X 吗？"，Agent 答不上来
- 根因：写入前已经把老消息丢了，Checkpointer 里就没存
- 修复：移除 Checkpointer 内的裁剪逻辑，改用 hook 在调用 LLM 前投影

**事故 2：向量字段塞主表**
- 现象：迁移到公司内部 DB（无 pgvector）时整个 Store 重写
- 根因：把可重建的索引和不可丢的事实耦合
- 修复：抽出 `EmbeddingBackend` 接口，主表不带向量字段

**事故 3：进程内缓存 state**
- 现象：扩容到 5 个实例后，每 5 次请求有 1 次"忘记"上下文
- 根因：state 缓存在进程内存，LB 路由到不同实例时丢失
- 修复：删掉所有进程内缓存，全部走 Checkpointer

**事故 4：Redis Checkpointer 不设 TTL**
- 现象：上线 3 个月后 Redis OOM
- 根因：长尾会话占满内存
- 修复：默认 7 天 TTL，长期数据走 PG 兜底

**事故 5：锁粒度过粗（user_id 而非 thread_id）**
- 现象：用户开两个对话窗口时第二个窗口卡死
- 根因：锁住 user 导致同一用户多 thread 串行
- 修复：锁粒度收窄到 thread_id
