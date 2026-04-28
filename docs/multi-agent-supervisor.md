# Multi-Agent Supervisor 模式

本文档面向有后端开发经验的读者，介绍本项目的多 Agent 编排方案：**一个 Supervisor 主导，多个专家 Agent 执行**。

---

## 一、为什么需要多 Agent

单 Agent 的局限随着业务复杂度上升会快速暴露：

| 问题 | 表现 |
|---|---|
| 提示词膨胀 | 工具越多，system prompt 越长，LLM 注意力被稀释 |
| 上下文爆炸 | 不相关的工具描述挤占有效 token |
| 专业度稀释 | 一个 Agent 同时处理检索、计算、写作，每项都不精 |

Supervisor 模式的核心思路是**分工**：一个调度员负责理解意图和路由，多个专家只做自己擅长的事。

---

## 二、架构

```
用户输入
    ↓
┌─────────────────────────────────────────┐
│  Supervisor（调度员）                    │
│  - 理解用户意图                          │
│  - 决定派发给哪个子 Agent               │
│  - 子 Agent 完成后继续决策              │
│  - 输出 FINISH 时结束                   │
└──────────┬──────────────┬───────────────┘
           ↓              ↓
    ┌──────────┐    ┌──────────┐
    │ Agent A  │    │ Agent B  │
    │ (researcher)  │ (coder)  │
    └──────────┘    └──────────┘
           ↑              ↑
           └──────────────┘
              执行完回 Supervisor
```

**数据流**：所有 Agent 共享同一个 `messages` 列表。子 Agent 的输出追加到 messages 后，Supervisor 读取完整上下文再做下一次路由决策。

---

## 三、核心实现

### 3.1 SupervisorState

```python
class SupervisorState(TypedDict):
    messages: Annotated[list, add_messages]
```

只有一个字段：`messages`。`add_messages` 是追加语义（不是覆盖），保证每个节点的输出都被累积进去。

### 3.2 路由决策

Supervisor 节点用 `with_structured_output` 强制 LLM 输出结构化路由：

```python
class _RouteDecision(BaseModel):
    next: str    # agent 名称 或 "FINISH"
    reason: str  # 路由理由（调试用）

def supervisor_node(state: SupervisorState) -> Command:
    decision = model.with_structured_output(_RouteDecision).invoke(
        [{"role": "system", "content": prompt}] + list(state["messages"])
    )
    goto = END if decision.next == "FINISH" else decision.next
    return Command(goto=goto)
```

`Command(goto=...)` 是 LangGraph 的显式路由原语，比 `add_conditional_edges` 更直接：节点自己决定下一步去哪，不需要外部路由函数。

### 3.3 图结构

```python
builder = StateGraph(SupervisorState)
builder.add_node("supervisor", supervisor_node)

for name, agent in agents.items():
    builder.add_node(name, agent)
    builder.add_edge(name, "supervisor")  # 子 Agent 执行完无条件回 Supervisor

builder.set_entry_point("supervisor")
app = builder.compile(checkpointer=checkpointer, store=store)
```

边的结构：
- `START → supervisor`（入口）
- `supervisor → {agent_name} | END`（动态，由 Command 决定）
- `{agent_name} → supervisor`（固定，执行完回调度员）

---

## 四、API

### `create_supervisor_agent`

```python
def create_supervisor_agent(
    model: BaseChatModel,
    agents: dict[str, CompiledStateGraph],
    checkpointer: BaseCustomCheckpointer,
    store: BaseStore | None = None,
    system_prompt: str | None = None,
) -> CompiledStateGraph
```

| 参数 | 说明 |
|---|---|
| `model` | 路由决策用的 LLM，建议用能力较强的模型（路由错误代价高）|
| `agents` | 子 Agent 字典，key 是名称（会出现在 prompt 里），value 是编译好的子图 |
| `checkpointer` | 所有 Agent 共享，LangGraph 用 `checkpoint_ns` 自动隔离各子图状态 |
| `store` | 可选，注入后所有子 Agent 均可读写同一 Store |
| `system_prompt` | Supervisor 调度指令，不填使用默认中文提示 |

返回值与 `create_config_assistant` 接口完全一致，可直接 `invoke` / `stream`。

---

## 五、完整使用示例

```python
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from agent_memory.config import MemoryConfig
from agent_memory.checkpointer.postgres import PostgresCheckpointer
from agent_memory.store.redis import RedisStore
from agent_memory.store.redis_embedding import RedisVectorEmbeddingBackend
from agent_memory.agent import create_config_assistant, create_supervisor_agent, with_distributed_lock
from agent_memory.distributed import DistributedLock
import redis as redis_lib

load_dotenv()
config = MemoryConfig.from_env()

# ── 1. 基础设施 ──
model = ChatOpenAI(
    model="moonshotai/kimi-k2",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
    temperature=0,
)

checkpointer = PostgresCheckpointer(dsn=config.pg_dsn)
checkpointer.setup()

embedding = RedisVectorEmbeddingBackend(redis_url=config.redis_url)
store = RedisStore(redis_url=config.redis_url, embedding_backend=embedding)
store.setup()

redis_client = redis_lib.from_url(config.redis_url)
lock = DistributedLock(redis_client)

# ── 2. 定义工具 ──
def search_web(query: str) -> str:
    """搜索网络信息。"""
    return f"搜索结果：关于 {query} 的相关信息..."

def run_code(code: str) -> str:
    """执行 Python 代码片段。"""
    # 生产环境需要沙箱隔离
    result = {}
    exec(code, result)
    return str(result.get("output", "执行完成"))

# ── 3. 创建子 Agent ──
researcher = create_config_assistant(
    model=model,
    tools=[search_web],
    checkpointer=checkpointer,
    store=store,
)

coder = create_config_assistant(
    model=model,
    tools=[run_code],
    checkpointer=checkpointer,
    store=store,
)

# ── 4. 创建 Supervisor ──
supervisor = create_supervisor_agent(
    model=model,
    agents={"researcher": researcher, "coder": coder},
    checkpointer=checkpointer,
    store=store,
    system_prompt=(
        "你是一个技术助手的调度员。"
        "需要查找信息时派发给 researcher，需要写或运行代码时派发给 coder。"
        "任务完成后输出 FINISH。"
    ),
)

# ── 5. 调用 ──
thread_id = "session-demo-1"
config_dict = {"configurable": {"thread_id": thread_id}}

with with_distributed_lock(lock, thread_id):
    result = supervisor.invoke(
        {"messages": [{"role": "user", "content": "帮我查一下 Redis HNSW 索引的原理，然后写一段 Python 示例代码"}]},
        config=config_dict,
    )

print(result["messages"][-1].content)
```

---

## 六、checkpoint_ns：多 Agent 状态隔离原理

这是理解多 Agent 持久化的关键。

`checkpoints` 表的主键是 `(thread_id, checkpoint_ns, checkpoint_id)`。

单 Agent 时 `checkpoint_ns` 永远是 `""`。多 Agent 时 LangGraph 自动填充：

```
thread_id: "session-demo-1"
├── checkpoint_ns: ""              ← Supervisor 主图的 checkpoint 链
├── checkpoint_ns: "researcher"    ← researcher 子图的 checkpoint 链
└── checkpoint_ns: "coder"         ← coder 子图的 checkpoint 链
```

嵌套更深时用 `|` 分隔：`checkpoint_ns: "supervisor|researcher"`。

**结论**：表结构不需要改，`checkpoint_ns` 字段从一开始就为多 Agent 预留了位置。

---

## 七、Store 跨 Agent 共享

所有子 Agent 共享同一个 `store` 实例，可以通过 namespace 约定实现跨 Agent 通信：

```python
# researcher 写入发现
def save_finding(key: str, content: str, *, config, store) -> str:
    """保存研究发现，供其他 Agent 使用。"""
    thread_id = config["configurable"]["thread_id"]
    store.put((thread_id, "findings"), key, {"text": content})
    return f"已保存：{key}"

# coder 读取发现
def load_findings(query: str, *, config, store) -> str:
    """检索之前保存的研究发现。"""
    thread_id = config["configurable"]["thread_id"]
    items = store.search((thread_id, "findings"), query=query, limit=3)
    return "\n".join(item.value["text"] for item in items)
```

namespace 约定建议：

| namespace | 用途 |
|---|---|
| `(thread_id, "findings")` | 当前 session 内跨 Agent 共享的中间结果 |
| `(user_id, "preferences")` | 跨 session 的用户偏好（长期记忆）|
| `(user_id, "knowledge")` | 跨 session 的领域知识积累 |

---

## 八、分布式锁在多 Agent 下的使用

多 Agent Supervisor 图对外仍然是一个 `invoke` 调用，锁的粒度不变：**仍然锁 `thread_id`**。

```python
with with_distributed_lock(lock, thread_id):
    result = supervisor.invoke({"messages": [...]}, config=config_dict)
```

原因：整个 Supervisor 图（包括所有子 Agent 的执行）都在同一个 `thread_id` 下串行完成，不存在子 Agent 并发写同一 thread 的问题。

如果业务需要**并行执行多个子 Agent**（`Send` fan-out 模式），需要在子 Agent 级别设计更细粒度的锁，或者改用无锁的乐观并发控制。

---

## 九、生产注意事项

### 路由模型选择

Supervisor 的路由质量直接决定整体效果。建议：
- 路由模型和执行模型可以不同，路由用强模型（如 GPT-4o / Kimi K2），执行用快模型
- 在 `system_prompt` 里给出清晰的路由规则，减少 LLM 的歧义判断

### 防止死循环

当前实现在 LLM 输出非法 agent 名时自动 fallback 到 `FINISH`。生产环境还应加：

```python
# 在 supervisor_node 里加最大轮次保护
MAX_ROUNDS = 10

def supervisor_node(state: SupervisorState) -> Command:
    # 统计已经执行的 AI 消息数量作为轮次估算
    ai_turns = sum(1 for m in state["messages"] if hasattr(m, "type") and m.type == "ai")
    if ai_turns >= MAX_ROUNDS:
        return Command(goto=END)
    # ... 正常路由逻辑
```

### 子 Agent 错误处理

子 Agent 抛出异常时，LangGraph 会向上传播到 Supervisor 图。建议在 invoke 外层捕获：

```python
try:
    with with_distributed_lock(lock, thread_id):
        result = supervisor.invoke(...)
except Exception as e:
    # 记录日志，返回降级响应
    logger.error(f"supervisor invoke failed: {e}", exc_info=True)
```

### 上下文膨胀

多 Agent 场景下 messages 增长更快（每个子 Agent 都会追加消息）。建议给每个子 Agent 配置 `pre_model_hook` 做 trimming：

```python
from agent_memory.middleware.trimming import make_trim_hook

researcher = create_config_assistant(
    model=model,
    tools=[search_web],
    checkpointer=checkpointer,
    pre_model_hook=make_trim_hook(model, max_tokens=8000),
)
```

---

## 十、与单 Agent 的对比

| 维度 | 单 Agent | Supervisor 多 Agent |
|---|---|---|
| 工具数量 | 少（< 10） | 多，按专业分组 |
| 上下文管理 | 单一 hook | 每个子 Agent 独立 hook |
| checkpoint 结构 | `checkpoint_ns=""` | 多个 `checkpoint_ns` |
| 分布式锁 | 锁 `thread_id` | 同，锁 `thread_id` |
| 调试复杂度 | 低 | 较高（需追踪路由决策）|
| 适用场景 | 单一职责任务 | 多步骤、多专业领域任务 |

**选择建议**：工具少于 8 个、任务类型单一时，优先用单 Agent。超过这个规模或需要明确分工时，再引入 Supervisor。

---

## 十一、相关文档

- [LangGraph 核心概念](langgraph-concepts.md) — State / Checkpoint / Writes 基础
- [Memory 与多 Agent 理论](memory-and-multi-agent.md) — 五类概念总览、四种编排模式
- [Store 使用指南](store-guide.md) — KV 存储与语义检索
- [分布式部署指南](distributed-guide.md) — Checkpointer / Store / 分布式锁组装
