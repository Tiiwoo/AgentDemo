# LangGraph Checkpointer 核心概念

学习笔记：理解 LangGraph 的 state、node、task、checkpoint、writes 之间的关系。

---

## 核心概念定义

### Checkpointer / Saver —— 同一角色的两种叫法

在 LangGraph 语境里，`checkpointer` 和很多实现名里的 `Saver` 基本指同一类组件：**checkpoint 持久化适配器**。

```text
checkpoint = 被保存的状态快照
checkpointer/saver = 保存、读取、列出 checkpoint 的组件
DB / Redis / SQLite = checkpointer 背后的存储介质
```

所以 `SimpleSqliteSaver`、`InMemorySaver`、`PostgresSaver`、`PostgresCheckpointer` 都是在实现同一类协议。框架参数通常叫 `checkpointer=...`，具体类名历史上常带 `Saver`，不要把它们理解成两套机制。

本文后面如果写到 Saver，都是指“某个 `BaseCheckpointSaver` / checkpointer 实现”，不是 Checkpointer 之外的额外层。

### State —— 一个 dict

**State 就是一个 Python 字典，记录 agent "此刻"的数据**。

最核心的字段是 `messages`，一个消息列表：

```python
state = {
    "messages": [
        HumanMessage("2 * 3 结果是多少"),
        AIMessage(tool_calls=[{"name": "calc", "args": {...}}]),
        ToolMessage("6"),
        AIMessage("2 * 3 = 6"),
    ],
}
```

要点：
- State 不是"步骤"，state 是**当前的数据**
- 类比游戏存档：记录"当前血量、位置、背包"，而不是"做了哪些操作"

### Node —— 一个函数（图里的节点）

Node 是图里的一个节点，本质是一个函数：**输入当前 state，输出一些修改**。

`create_agent` 自动生成两种 node：

| Node | 作用 |
|---|---|
| **model node** | 调用 LLM，产出新的 AIMessage 追加到 messages |
| **tool node** | 看到 AIMessage 里有 tool_calls，执行对应 Python 函数（如 `calc`、`get_weather`），把结果作为 ToolMessage 追加到 messages |

### Task —— Node 的一次具体执行

**同一个 node 可能被执行多次**。每一次执行 = 一个 task，有唯一的 task_id。

Agent 典型循环：
```
model → tool → model → tool → model → (结束)
```

- **task 和 node 是"实例"和"类"的关系**
- node 是定义，task 是一次具体运行

### Checkpoint —— State 的快照

每个 task 执行完，LangGraph 会把"此刻的 state"拍一张快照存起来。这张快照就是 checkpoint。

每个 checkpoint 记录自己的 `parent_checkpoint_id`，串成一条**链**，支持回溯。

### Thread ID / Session / User —— 三个边界

`thread_id` 不是 Python 线程，而是 LangGraph 用来隔离一条执行历史的 ID。业务上通常可以把一个 `thread_id` 映射成一个会话 / 工单 / 聊天窗口。

| 概念 | 负责什么 | 常见例子 |
|---|---|---|
| `user_id` | 用户身份 | `user-42` |
| `session_id` | 产品层的一次会话 | 浏览器 tab、IM 会话、工单 |
| `thread_id` | LangGraph 的短期状态边界 | `session_id` 或 `ticket_id` |
| Store namespace | 长期记忆边界 | `("user-42", "preferences")` |

同一个用户多次和 agent 对话时：

- 复用同一个 `thread_id`：算同一条对话线，会从该 thread 最新 checkpoint 续聊。
- 换一个新的 `thread_id`：短期上下文重新开始，旧 thread 的 messages 不会自动带过来。
- 长期偏好要跨 thread 共享：写入 Store，而不是塞进 Checkpointer。

### Writes —— 节点执行过程中的中间写入

节点执行过程中，每产生一条写入立刻落盘到 `writes` 表。节点全部完成后，这些 writes 才会合并进 state，然后拍 checkpoint。

**用途**：崩溃恢复。如果节点跑到一半挂了，重启时能知道"哪些写入已完成、哪些没做"，避免重复执行有副作用的操作（比如已发出的 API 调用）。

**一个 task 什么时候会产生多条 writes？**

一个 task 完成后返回的 dict 里，**每个 key（= 每个 state channel）对应一条 write**。

例：自定义 state 包含多个字段时

```python
class MyState(TypedDict):
    messages: Annotated[list, add_messages]
    tool_call_count: int

# 节点一次返回多个字段
def my_node(state):
    return {
        "messages": [new_msg],           # write 1: channel=messages
        "tool_call_count": count + 1,    # write 2: channel=tool_call_count
    }
```

→ 这个 task 产生 2 条 writes（idx=0、idx=1）。

普通 `create_agent` + 默认 state（只有 `messages`）的场景下，每个 task 通常只有 1 条 write。

> ⚠️ **不要混淆 writes 和 streaming**。流式输出（`agent.stream`）是给 UI 用的 token 级事件接口；checkpointer 工作在**节点边界**，即使流式产出了 100 个 token，对 checkpointer 来说也只是"节点结束时合成了一条完整 AIMessage"，写一条 writes。两者独立。

### 和 DB 事务的差别

writes 机制**不是**传统 DB 事务。

- DB 事务是**原子性**：出错全部回滚
- writes 是**幂等日志**：已完成的部分**保留**，崩溃恢复时只补做剩下的

为什么这样设计？节点里可能有真实副作用（已发出的 API 调用、已付的款），回滚不了，所以必须避免重复执行。

### State 可以自定义

`create_agent` 默认 state 只有 `messages`，但可以传入 `state_schema` 自定义：

```python
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages

class MyState(TypedDict):
    messages: Annotated[list, add_messages]
    user_name: str
    tool_call_count: int

agent = create_agent(model=..., tools=[...], state_schema=MyState)
```

`Annotated[list, add_messages]` 指定这个字段的"合并策略"是追加（而不是默认的覆盖）。

---

## 完整流程：一次 invoke 内部发生了什么

以问 `"2 * 3 结果是多少"` 为例：

| 时刻 | 事件 | state 长什么样 | 产生什么记录 |
|---|---|---|---|
| T0 | 用户输入进来 | `messages: [Human("2*3...")]` | `checkpoint_0`（起始快照） |
| T1 | **task_1** 启动：model 节点开始执行 | 读 T0 的 state | （task 运行中） |
| T1.5 | model 产出 AIMessage(tool_calls) | 还没合并 | **写 writes 表**：task_id=task_1, channel=messages |
| T2 | task_1 完成，writes 合并进 state | `messages: [Human, AIMsg]` | `checkpoint_1`（parent=checkpoint_0） |
| T3 | **task_2** 启动：tool 节点 | 读 T2 的 state | |
| T3.5 | calc(2,3,"*") 返回 "6" | | 写 writes 表：task_id=task_2, channel=messages |
| T4 | task_2 完成 | `messages: [Human, AIMsg, Tool]` | `checkpoint_2`（parent=checkpoint_1） |
| T5 | **task_3** 启动：model 节点再次执行 | 读 T4 的 state | |
| T5.5 | model 产出最终 AIMessage | | 写 writes 表：task_id=task_3 |
| T6 | task_3 完成 | `messages: [Human, AIMsg, Tool, AIMsg]` | `checkpoint_3`（parent=checkpoint_2） |

最终数据库里有：
- **4 条 checkpoint**（T0/T2/T4/T6 各一张快照，串成链）
- **若干条 writes**（每个 task 执行中产生的中间写入）

---

## 类比：Git

机制几乎一模一样，可以一一对应：

| LangGraph | Git |
|---|---|
| state | 工作目录当前的文件内容 |
| checkpoint | commit |
| parent_checkpoint_id | commit 的 parent |
| task | 一次编辑会话 |
| writes | 暂存区里还没 commit 的改动 |
| put_writes | `git add` |
| put | `git commit` |
| thread_id | 分支名 |

**"为什么要分 writes 和 checkpoint 两个表"** = "为什么 git 要分暂存区和 commit"——让你在真正提交之前能控制/恢复中间状态。

---

## 数据库表设计

### `checkpoints` 表（state 快照本体）

```sql
CREATE TABLE checkpoints (
    thread_id            TEXT NOT NULL,
    checkpoint_ns        TEXT NOT NULL DEFAULT '',
    checkpoint_id        TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    checkpoint_type      TEXT,
    checkpoint_blob      BLOB,
    metadata_type        TEXT,
    metadata_blob        BLOB,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);
```

| 字段 | 含义 |
|---|---|
| **thread_id** | 业务层定义的会话 ID。同一 thread_id 下的 checkpoint 串成一段对话 |
| **checkpoint_ns** | 命名空间，给 subgraph 用。普通 agent 永远是 `""` |
| **checkpoint_id** | 快照自己的唯一 ID，LangGraph 生成的 ULID（字典序 = 时间序）|
| **parent_checkpoint_id** | 上一个 checkpoint 的 ID，串成链。第一个 checkpoint 没有父，允许 NULL |
| **checkpoint_blob** | 真正的 state 快照二进制内容（messages 列表等），由 serde 序列化 |
| **checkpoint_type** | serde 的类型标记，反序列化时配套传回 |
| **metadata_blob** | 元信息：第几步、触发原因、这步写了哪些字段等 |
| **metadata_type** | metadata 的类型标记 |

### `writes` 表（节点执行中的中间写入）

```sql
CREATE TABLE writes (
    thread_id     TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id       TEXT NOT NULL,
    idx           INTEGER NOT NULL,
    channel       TEXT NOT NULL,
    value_type    TEXT,
    value_blob    BLOB,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);
```

| 字段 | 含义 |
|---|---|
| **thread_id / checkpoint_ns** | 同上，定位会话和命名空间 |
| **checkpoint_id** | 这条写入是基于哪个 checkpoint 之后产生的（重启时该从这个 checkpoint 恢复）|
| **task_id** | 哪个任务（节点的某次执行）产生的写入 |
| **idx** | 同一个 task 内的写入顺序（0、1、2...）|
| **channel** | 写到 state 的哪个字段（如 `"messages"`）|
| **value_blob / value_type** | 写入的值，序列化后 |

---

## 直观感受数据

跑完 agent 后：

```bash
sqlite3 data/checkpoints.db
sqlite> .schema
sqlite> SELECT thread_id, checkpoint_id, parent_checkpoint_id FROM checkpoints;
sqlite> SELECT thread_id, checkpoint_id, task_id, channel FROM writes;
```

可以一眼看到 checkpoint 链长什么样。

---

## 关键 take-away

1. **State = 当前数据**（一个 dict）
2. **Node = 操作类型**（model 或 tool）
3. **Task = 一次具体的 node 执行**（同一个 node 可能产生多个 task）
4. **Writes = 节点执行中的暂存改动**（避免崩溃后重复执行）
5. **Checkpoint = state 快照 + 父指针**（串成历史链，支持回溯/续聊）
