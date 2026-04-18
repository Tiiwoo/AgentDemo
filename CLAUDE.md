# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

This project uses `uv` for dependency management (Python 3.12+).

```bash
uv sync                # Install/sync dependencies
uv run python agent.py # Run the demo agent
```

Environment: copy `.env.example` to `.env` and fill in `OPENROUTER_API_KEY`. `agent.py` loads it via `python-dotenv`.

## Architecture

Single-script demo of a LangChain agent with a custom LangGraph checkpointer backed by local SQLite.

- `agent.py` — entry point. Builds a `ChatOpenAI` model pointed at OpenRouter (Kimi K2), wires two tools (`get_weather`, `calc`) into `langchain.agents.create_agent`, and passes a `SimpleSqliteSaver` as the checkpointer. Demonstrates thread-scoped memory by invoking the agent across two `thread_id`s (`demo-1`, `demo-2`) — state persists within a thread and is isolated across threads.

- `saver/sqlite_saver.py` — `SimpleSqliteSaver(BaseCheckpointSaver)`, a learning-oriented reimplementation of LangGraph's checkpointer interface. Two tables:
  - `checkpoints` — full state snapshots keyed by `(thread_id, checkpoint_ns, checkpoint_id)`. `checkpoint_id` is a ULID so lexicographic order = temporal order (used for "latest" lookup and `before` pagination).
  - `writes` — per-node intermediate outputs recorded via `put_writes` before being folded into the next checkpoint; enables crash recovery without re-executing side-effectful nodes.

  Serialization goes through `self.serde` (inherited `JsonPlusSerializer`) — always use `dumps_typed` / `loads_typed` together. A single `sqlite3` connection (`check_same_thread=False`) is shared and guarded by a `threading.Lock`. Only sync methods are implemented; async is handled by `BaseCheckpointSaver`'s thread-pool fallback.

- `data/` — runtime-created SQLite files (gitignored).

- `docs/` — Chinese-language study notes on LangGraph concepts and memory/multi-agent patterns. Reference material, not executed.

## Notes

Code comments and docs are written in Chinese; follow that convention when editing.
