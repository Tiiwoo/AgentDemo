# AGENTS.md

本文件为 Codex 在本仓库中工作时提供项目约定。

## Commands

本项目使用 `uv` 管理依赖（Python 3.12+）。

```bash
uv sync                         # 安装/同步依赖
uv run python agent.py          # 运行 SQLite 学习版 demo
uv run python -m agent_memory.demo  # 运行 PG + Redis 分布式 memory demo
```

环境：复制 `.env.example` 为 `.env` 并填写 `OPENROUTER_API_KEY`。`agent.py` 通过 `python-dotenv` 加载它。

运行 `agent_memory.demo` 前先启动依赖服务：

```bash
docker-compose up -d
```

## Architecture

仓库同时保留 SQLite 学习版 demo 与分布式 Agent Memory 骨架。

- `agent.py` — SQLite 学习版入口。构造指向 OpenRouter（Kimi K2）的 `ChatOpenAI`，把 `get_weather` / `calc` 两个工具接入 `langchain.agents.create_agent`，并传入 `SimpleSqliteSaver` 作为 checkpointer。通过两个 `thread_id` 演示 thread 内记忆持久、thread 间隔离。

- `saver/sqlite_saver.py` — `SimpleSqliteSaver(BaseCheckpointSaver)`，学习版 LangGraph checkpointer 实现。包含两张表：
  - `checkpoints` — 完整状态快照，主键为 `(thread_id, checkpoint_ns, checkpoint_id)`。`checkpoint_id` 是 ULID，因此字典序即时间序，可用于“取最新”和 `before` 分页。
  - `writes` — 节点级中间输出，先通过 `put_writes` 落盘，再合并进下一个 checkpoint；用于崩溃恢复，避免重复执行有副作用的节点。

  序列化走继承而来的 `self.serde`（默认 `JsonPlusSerializer`），始终成对使用 `dumps_typed` / `loads_typed`。SQLite 版本共享单个 `sqlite3` 连接（`check_same_thread=False`），并用 `threading.Lock` 串行化访问。

- `agent_memory/` — 分布式 memory 骨架：
  - `checkpointer/`：`BaseCustomCheckpointer`、`PostgresCheckpointer`、`RedisCheckpointer`，负责 thread 内短期记忆和 pending writes。
  - `store/`：`BaseCustomStore`、`PostgresStore`、`EmbeddingBackend`、`SimpleEmbeddingBackend`，负责跨 thread 长期记忆与可选语义检索。
  - `middleware/`：`create_trimming_hook` / `create_summarization_hook`，用 `llm_input_messages` 做上下文投影，不污染持久 state。
  - `agent.py`：`create_config_assistant` 组装入口；`with_distributed_lock` 提供 thread 粒度分布式锁包装。

- `data/` — 运行时创建的 SQLite 文件目录，已被 git 忽略。

- `docs/` — 中文学习笔记和实现指南；作为设计参考，不直接执行。

## Notes

代码注释和文档使用中文；编辑时沿用这个约定。
