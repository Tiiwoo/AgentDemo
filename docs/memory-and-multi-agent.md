# LangGraph 进阶：Memory、Store 与 Multi-Agent

学习笔记：在掌握 checkpointer 之后，继续理解上下文管理、跨会话长期记忆、多 agent 编排，以及它们之间的关系。

---

## 一、五类概念的总览

一个完整的 agent 系统涉及五类互相独立的概念，常被混在 "memory" 一个词下，必须分清。图里的箭头表示运行时协作关系，不表示 Store 依附于 Checkpointer。

```
┌──────────────────────────────────────────┐
│  多 Agent 编排                            │
│  Supervisor / Swarm / Hierarchical       │
└──────────────────────────────────────────┘
                   ↓
┌──────────────────────────────────────────┐
│  单 Agent（create_agent）                 │
│  ┌─ pre_model_hook (context 管理)        │
│  ├─ model node                           │
│  ├─ tool node                            │
│  └─ post_model_hook                      │
└──────────────────────────────────────────┘
                   ↓                    ↓
┌──────────────────────┐    ┌────────────────────┐
│  Checkpointer        │    │  Store             │
│  thread 内快照       │    │  跨 thread 长期记忆 │
└──────────────────────┘    └────────────────────┘
```

每类概念解决一个独立问题：

| 概念 | 解决什么 |
|---|---|
| 多 agent 编排 | 多个专家 agent 怎么协作 |
| 单 agent | 一轮 think-act 循环 |
| pre_model_hook | 控制送给 LLM 的消息（防止上下文爆炸）|
| Checkpointer | thread 内可恢复 / 续聊 |
| Store | 跨 thread 长期记忆 |

---

## 二、Checkpointer/Saver vs Memory：一句话关系

> **Checkpointer/Saver 负责"存什么"，Memory 策略负责"送什么给模型"。两者职责完全分开，互不干扰。**

`Saver` 是很多 LangGraph 持久化实现的历史命名，如 `SimpleSqliteSaver` / `InMemorySaver` / `PostgresSaver`。它和参数名 `checkpointer` 是同一角色，都是 checkpoint 持久化适配器。

### 流水线视角

```
用户输入
    ↓
[1] LangGraph 把输入加入 state.messages（完整历史）
    ↓
[2] pre_model_hook 决定"这次送给 LLM 的精简版本"  ← Memory 策略
    ↓
[3] LLM 生成回复
    ↓
[4] 回复追加进 state.messages
    ↓
[5] Checkpointer/Saver 把整个 state（完整历史）落盘
    ↓
   (下一轮)
```

| 步骤 | 操作的对象 | 谁负责 |
|---|---|---|
| [2] 送给 LLM | 完整历史的**精简版** | pre_model_hook |
| [5] 存到数据库 | **完整原始历史** | Checkpointer/Saver |

### 为什么要分开

- **Checkpointer/Saver 存全量** → 任何时候能恢复完整状态、time-travel、换策略不丢数据
- **Hook 投影** → 控制 token 用量、不破坏存储

类比数据库：**先把所有数据存全（持久化），查询时只取需要的字段（投影）**。

---

## 三、"Memory" 一词的三种含义（容易混）

### 含义 1：Short-term memory（会话内记忆）
**= Checkpointer 提供的"续聊能力"**

Turn 2 还记得 Turn 1 说了什么，靠 checkpointer 把 state 存下来。

→ 对应实现：`SimpleSqliteSaver`（自己写的）/ `InMemorySaver` / `PostgresSaver`

### 含义 2：Context window management（上下文窗口管理）
**= 决定"这次调 LLM 送什么消息"**

trim、summarize、selective retrieval 都属于这个层面。

→ 对应实现：`pre_model_hook`

### 含义 3：Long-term memory（跨会话长期记忆）
**= 不同 thread 之间共享的事实/偏好**

让 agent 记住"用户叫小明"，明天开新会话还能用。

→ 对应实现：`Store`

---

## 四、Context Window 管理（Memory 策略）

### 默认行为：消息无限累积

`create_agent` 默认每次把整个 messages 列表发给 LLM。token 用量会一直增长，直到爆窗口。

### 三种主流策略

| 策略 | 做法 | 优点 | 缺点 |
|---|---|---|---|
| **Trimming** | 保留最近 N 条 / N token | 简单、便宜、确定 | 早期信息丢失 |
| **Summarization** | 老消息总结成摘要 | 保留长期梗概 | 多花一次 LLM 调用 |
| **Selective Retrieval (RAG)** | 历史存向量库，每次检索相关的 | 长历史 | 复杂度高 |

### 接入点：`pre_model_hook`

LangGraph 1.x 提供的钩子，**每次调 LLM 之前触发**，可以改写 messages：

```python
def my_hook(state) -> dict:
    new_messages = ...  # 你要送进 LLM 的版本
    return {"llm_input_messages": new_messages}

agent = create_agent(
    model=...,
    tools=[...],
    pre_model_hook=my_hook,
)
```

### 最常用：Trimming

```python
from langchain_core.messages import trim_messages

def trim_hook(state):
    trimmed = trim_messages(
        state["messages"],
        max_tokens=8000,
        strategy="last",
        token_counter=model,
        include_system=True,
        allow_partial=False,
        start_on="human",       # 截断后开头必须是 human
    )
    return {"llm_input_messages": trimmed}
```

注意细节：
- `start_on="human"` —— LLM 要求对话以 human 开头
- `include_system=True` —— system prompt 永远保留
- 小心 **AIMessage 和 ToolMessage 配对** —— 不能砍掉 AIMessage 留下孤儿 ToolMessage
- 返回 `llm_input_messages` 只影响本次模型输入，不会把裁剪结果写回 checkpoint

### Summarization 模式

```python
from langchain_core.messages import HumanMessage, SystemMessage

def summarize_hook(state):
    messages = state["messages"]
    if len(messages) <= 10:
        return {}  # 不改

    old_messages = messages[:-6]
    recent_messages = messages[-6:]
    summary = summarizer_model.invoke([
        HumanMessage(content="简明总结以下对话：\n\n" + format_messages(old_messages))
    ])

    return {
        "llm_input_messages": [
            SystemMessage(f"之前的对话摘要：{summary.content}"),
            *recent_messages,
        ]
    }
```

这同样是**投影模式**：checkpoint 仍保存全量历史，模型只看到“摘要 + 最近消息”。
如果要永久压缩 state，才需要额外使用 `RemoveMessage` 写回删除语义；默认建议先用投影，
因为它可恢复、风险更低。

工具调用场景还要注意窗口边界：`recent_messages` 不能以孤立的 `ToolMessage` 开头，
也不能保留 tool result 却丢掉前面的 `AIMessage.tool_calls`。实际实现里应把切分点向前移动，
直到 AI/tool 消息对完整为止。

---

## 五、Store：跨会话长期记忆

### Store 是什么

**LangGraph 提供的独立存储模块，和 checkpointer 并列但职责不同**：
- Checkpointer：thread 内的 state 快照链
- Store：跨 thread 共享的 KV + 向量存储

### 数据模型

```
namespace: (user_id, "memories")     # 组织路径，像目录
key: "fav_language"                   # 主键
value: {"value": "Python", ...}       # 任意 JSON
```

可选向量索引 → 支持语义搜索。

### 基本 API

```python
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()

store.put(
    namespace=("user-42", "memories"),
    key="fav_lang",
    value={"fact": "用户最喜欢 Python"},
)

item = store.get(("user-42", "memories"), key="fav_lang")

results = store.search(
    ("user-42", "memories"),
    query="用户对哪些编程语言有偏好",
    limit=3,
)
```

### 用法 A：Tool 里读写 Store

```python
def remember(fact: str, *, config, store) -> str:
    """记住一个关于用户的事实。"""
    user_id = config["configurable"]["user_id"]
    store.put((user_id, "memories"), key=str(uuid4()), value={"fact": fact})
    return "记住了"

def recall(query: str, *, config, store) -> str:
    """根据关键词回忆之前记住的事实。"""
    user_id = config["configurable"]["user_id"]
    items = store.search((user_id, "memories"), query=query, limit=3)
    return "\n".join(item.value["fact"] for item in items)

agent = create_agent(
    model=model,
    tools=[remember, recall],
    checkpointer=checkpointer,
    store=store,
)

agent.invoke(
    {"messages": [...]},
    config={"configurable": {"thread_id": "t1", "user_id": "user-42"}},
)
```

LangGraph 自动把 `store` 注入 tool 函数（通过特殊参数名）。

### 用法 B：pre_model_hook 检索后塞 system prompt

```python
def memory_hook(state, *, config, store):
    user_id = config["configurable"]["user_id"]
    recent = state["messages"][-1].content
    memories = store.search((user_id, "memories"), query=recent, limit=3)

    memory_context = "\n".join(m.value["fact"] for m in memories)
    return {
        "messages": [
            SystemMessage(f"关于用户的记忆：\n{memory_context}"),
            *state["messages"],
        ]
    }
```

### 关键心智

Store 是**应用层数据**——agent 怎么用、何时写、何时读，完全你决定。LangGraph 不会替你自动"抽取重要信息存到 Store"。

---

## 六、Multi-Agent 多 agent 协作

### 为什么要多 agent

单 agent 局限：
- **提示词膨胀**：tool 多、职责多 → system prompt 越写越长
- **上下文爆炸**：大量不相关的工具描述挤占 token
- **专业度稀释**：让一个 agent 同时懂财务+代码+营销很难

→ 多 agent 的核心思路是**分工**。

### 四种典型模式

#### 模式 A：Supervisor（主管）

```
        [Supervisor]
       ↙     ↓     ↘
[Researcher][Coder][Writer]
```

主管决定分给谁，子 agent 完成后回到主管。

**适合**：清晰任务分解（研究→写代码→写报告）

#### 模式 B：Swarm（群集 / 自由交接）

```
[Agent A] ←→ [Agent B]
     ↘         ↙
      [Agent C]
```

任何 agent 直接 handoff 给另一个 agent，不经中间调度。

**适合**：动态协作（客服识别问题后转给专家）

#### 模式 C：Hierarchical（分层）

多层 supervisor + 子团队，每个子团队自己又是一个小 supervisor 系统。

**适合**：复杂大型系统

#### 模式 D：Sequential pipeline（流水线）

```
Agent A → Agent B → Agent C → 结果
```

固定顺序。**适合**：步骤明确无分支

### LangGraph 的实现原语

#### 1. Subgraph（子图）

每个 agent 本身就是一个图，可以作为节点嵌进另一个图：

```python
researcher = create_agent(model=..., tools=[search, scrape])
coder = create_agent(model=..., tools=[run_code, read_file])

supervisor_graph = StateGraph(...)
supervisor_graph.add_node("researcher", researcher)
supervisor_graph.add_node("coder", coder)
supervisor_graph.add_node("supervisor", supervisor_logic)
```

#### 2. Command（决策路由）

节点返回 `Command`，显式告诉 LangGraph "下一步去哪 + 更新什么 state"：

```python
def supervisor(state) -> Command:
    next_agent = decide_next(state)
    return Command(
        goto=next_agent,
        update={"target": next_agent},
    )
```

#### 3. Handoff tool（交接工具）

给每个 agent 一个特殊 tool：

```python
def transfer_to_coder() -> Command:
    """把任务交给 coder agent。"""
    return Command(goto="coder", graph=Command.PARENT)
```

LLM 调用这个 tool 时，控制权转交。这是 Swarm 模式的核心。

#### 4. Send（并行分发）

一个节点同时 Send 到多��节点，做 fan-out / 并行：

```python
def fan_out(state) -> list[Send]:
    return [Send("worker", {"task": t}) for t in state["tasks"]]
```

### 多 agent 下的 Checkpointer

我们写的 `SimpleSqliteSaver` 在多 agent 场景下仍然工作。关键是 `checkpoint_ns` 字段：

- 主图的 checkpoint：`checkpoint_ns=""`
- Researcher 子图：`checkpoint_ns="researcher"`
- 嵌套更深：`checkpoint_ns="supervisor|researcher"`

**这就是为什么 `checkpoint_ns` 一开始就在主键里**——扩展到多 agent 时表结构不用改。

### State 共享策略

核心设计决策：**state 是共享还是隔离？**

| 策略 | 优点 | 缺点 |
|---|---|---|
| **共享 state** | 上下文连贯、简单 | 上下文膨胀 |
| **隔离 state（私有 messages）** | 每个 agent 上下文干净 | 结果要显式传递、架构复杂 |

实践中常混用：**共享顶层 state 做协调，各 agent 内部用私有 messages 做工作上下文**。

### 最小 Supervisor 示意

```python
from langgraph.graph import StateGraph
from typing import TypedDict, Literal

class State(TypedDict):
    messages: list
    next: Literal["researcher", "coder", "FINISH"]

def supervisor_node(state) -> dict:
    decision = supervisor_llm.invoke(state["messages"])
    return {"next": decision.next_agent}

def router(state) -> str:
    return state["next"]

graph = StateGraph(State)
graph.add_node("supervisor", supervisor_node)
graph.add_node("researcher", researcher_agent)
graph.add_node("coder", coder_agent)

graph.add_edge("__start__", "supervisor")
graph.add_conditional_edges("supervisor", router, {
    "researcher": "researcher",
    "coder": "coder",
    "FINISH": "__end__",
})
graph.add_edge("researcher", "supervisor")
graph.add_edge("coder", "supervisor")

app = graph.compile(checkpointer=checkpointer)
```

### 现成的封装

不用从零实现，LangGraph 有官方包：

- **`langgraph-supervisor`**：标准 supervisor 模式
- **`langgraph-swarm`**：标准 swarm + handoff 模式

---

## 七、关键 Take-aways

1. **四个独立层**：多 agent / 单 agent / hook / checkpointer / store —— 别混在一起
2. **Checkpointer/Saver 存全量，hook 投影**：换 hook 策略不影响存储
3. **Memory 一词有三种含义**：会话内（checkpointer）/ 上下文管理（hook）/ 跨会话（Store）
4. **多 agent 是图的延伸**：subgraph + Command + handoff，没有新魔法
5. **`checkpoint_ns` 是为多 agent 准备的命名空间**，单 agent 时永远是 `""`
6. **Store 不会自动抽取记忆**——什么时候写、写什么、怎么检索，都是你的逻辑

---

## 八、动手实验建议

1. 给现有 demo 加 `pre_model_hook` 做 trimming，多轮对话观察老消息被砍
2. 加 `InMemoryStore`，写 `remember` / `recall` 两个 tool，体验跨 thread 记忆
3. 搭最简 supervisor：两个专家 agent + 路由
4. 换自定义 state，加 `tool_call_count` 字段，观察 writes 表多出一条
