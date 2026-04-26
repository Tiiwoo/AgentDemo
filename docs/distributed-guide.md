# 分布式部署指南

> 面向运维 / SRE / 平台工程：把 Agent Memory 系统部署到生产
> 关联代码：`agent_memory/{config,distributed}.py`

---

## 一、为什么 Agent 实例必须无状态

```
❌ 反模式：Agent 进程内缓存 thread state
   instance#1 收到 t1 第 1 轮，缓存 state
   LB 把 t1 第 2 轮路由到 instance#2 → 进程内无 state → 当成新会话 ❌
```

```
✅ 正模式：所有 mutable state 外置
   任意请求落到任意实例都能从 Checkpointer / Store 恢复 state
   水平扩容、灰度发布、故障切换都无感
```

### Best practice 检查清单

进程内只允许保留 **不可变** 数据：
- ✅ 模型 client（LLM API 客户端）
- ✅ 连接池句柄（PG / Redis）
- ✅ 配置常量（不可热更的）
- ❌ `self._cache_for_thread = {...}`（地雷信号）
- ❌ `global recent_users = {...}`
- ❌ `lru_cache` 装饰 thread 相关方法

**自检方法**：fork 一个新进程跑同一个 thread_id，结果应该完全一致。

---

## 二、为什么"Checkpointer/Saver 全量 + Hook 投影"是 best practice

这里的 `Saver` 是 `BaseCheckpointSaver` 实现类常见命名，和框架参数里的 `checkpointer` 是同一角色，不是额外存储层。

```
❌ 反例 1：直接裁剪后存
   失去恢复能力，time-travel 失效，调试困难

❌ 反例 2：每次发全量给 LLM
   token 成本爆炸 → 月账单×10
   触发 context length limit → 调用直接失败
```

```
✅ 正解：CQRS（Command Query Responsibility Segregation）
   写模型（Checkpointer）：完整、可恢复
   读模型（pre_model_hook）：贴近场景、成本可控
```

`pre_model_hook` 必须返回 `{"llm_input_messages": [...]}` 而非 `{"messages": [...]}`，否则会触发 `add_messages` reducer 把投影结果当"追加"，污染 state。

---

## 三、为什么向量检索必须独立于 KV

现实约束：很多公司的分布式 DB（TiDB / OceanBase / 自研）**不支持向量索引**。

```
❌ 耦合：把 embedding 字段塞进主表
   迁移到公司 DB → 整个 Store 重写 → 工期翻倍
```

```
✅ 解耦：EmbeddingBackend 独立接口
   主表只存 KV 事实
   向量是可重建的二级索引
   Embedding 服务挂了 → 自动降级 ILIKE 文本匹配
```

**核心原则：事实不能丢，索引可以重建。**

---

## 四、为什么只实现 sync 不实现 async

```
LangGraph BaseCheckpointSaver 的 aput / aget_tuple 默认走线程池兜底：
   async def aput(self, ...): return await asyncio.to_thread(self.put, ...)
```

这意味着 **同步实现已能跑通 async 调用链**。

```
❌ 反模式：一上来就写 asyncpg + aioredis 双套
   维护成本：同步 + 异步两份代码，bug 修两次
   心智成本：sync/async 混用容易死锁

✅ 正模式：先 sync，压测发现连接池/线程池瓶颈再上 async
   绝大多数内部场景永远到不了那个瓶颈
```

---

## 五、连接池配置

### 公式

```
单实例 pool_max = (DB_max_connections × 0.8) / Agent_实例数
```

| DB max | 实例数 | 单实例 pool_max | 总占用 |
|---|---|---|---|
| 100 | 3 | ≈ 26 | 78 |
| 500 | 10 | 40 | 400 |
| 200 | 5 | 32 | 160 |

### 为什么是 0.8 而不是 1.0

留 20% 给：
- 运维查询（DBA 排障）
- 数据库迁移工具（pg_dump / Flyway）
- 备份连接
- 临时脚本

### 为什么不是越大越好

每个 PG 连接 ~10MB 内存：
- 100 连接 → 1GB（可接受）
- 1000 连接 → 10GB（已经在浪费）
- PG 内部进程切换开销线性增长 → 反而慢

### Best practice

| 参数 | 推荐 | Why |
|---|---|---|
| `minconn` | 2 | 避免冷启动延迟，又不浪费 |
| `maxconn` | 公式算 | 留 20% 给运维 |
| 用 `ThreadedConnectionPool` | ✅ | 线程安全 |
| 监控池满次数 | ✅ | 连续告警就扩容 |
| 监控连接平均等待时间 | ✅ | >100ms 说明池太小 |

### Redis 连接池

Redis 单连接更轻（~1MB），可以放大：

```python
config.redis_max_connections = 50  # 比 PG 大
```

---

## 六、分布式锁

### 什么时候需要

**需要**：同一 thread 的并发请求

```
❌ 不锁的后果（lost update）：
   实例#1：读 cp_v3，准备写 cp_v4
   实例#2：读 cp_v3，准备写 cp_v4'
   实例#1 写完 → cp_v4
   实例#2 写完 → 覆盖为 cp_v4'，cp_v4 永久丢失
```

**典型场景**：
- 用户快速连续点击发送
- 客户端超时重试（前一次还在跑）
- 长链接断开重连

### 什么时候不要

不同 thread 之间天然隔离，**不要**串行化：

```
❌ 锁粒度 = user_id
   用户开两个对话窗口 → 第二个窗口卡死

✅ 锁粒度 = thread_id
   用户多 thread 可并行
```

### timeout vs blocking_timeout

```python
lock.acquire(thread_id, timeout=30, blocking_timeout=5)
```

| 参数 | 含义 | 默认 | Why |
|---|---|---|---|
| `timeout` | 锁自动过期时间 | 30s | 防持锁者崩溃后死锁 |
| `blocking_timeout` | 等待获取锁的最长时间 | 5s | 防用户体感卡死 |

**约束关系**：`timeout > 单次 invoke 最长耗时 × 2`，否则业务还在跑锁就过期，多实例同时拿到锁。

### Best practice

- ✅ 锁失败明确报 `ConcurrentRequestError` 给前端
- ✅ 前端显示"上一条还没回完，请稍候"
- ❌ 静默忽略锁失败 → 用户疑惑为什么没响应
- ✅ 监控锁等待 P99 延迟（>1s 报警）
- ✅ 监控锁失败率（>5% 说明并发模式异常）

---

## 七、TTL 与数据生命周期

### Redis Checkpointer TTL = 7 天 的依据

| 用户类型 | 平均回访间隔 | 7 天能否覆盖 |
|---|---|---|
| 内部活跃用户 | 1-3 天 | ✅ |
| 周报场景 | 7 天 | ✅ 临界 |
| 离职 / 长假 | >7 天 | ❌ 由 PG 兜底 |

### 反例：TTL = 永久

```
❌ Redis 上线 3 个月 → OOM → 整个集群挂
原因：长尾会话堆积，永远不淘汰
```

### Best practice

```
✅ 分层：
   Redis（热）：7 天 TTL，覆盖 95% 活跃会话
   PG（冷）：持久存储，长尾场景兜底

✅ 时间索引也要 TTL：
   不仅 cp:hash 设 expire
   cp_idx:sorted_set 也要 expire
   否则索引泄漏，hash 没了但 sorted set 还指向空 key
```

### 删除策略

| 策略 | 优点 | 缺点 |
|---|---|---|
| Redis TTL 自动淘汰 | 零维护 | 仅适合可丢的数据 |
| Cron 定时清理 | 可控 | 容易漏 / 误删 |
| Delete on access | 精确 | 需改业务逻辑 |

**推荐**：Redis 用 TTL，PG 用归档脚本（按 thread_id 分片到冷库）。

---

## 八、健康检查 / 监控

### 必须监控的指标

| 指标 | 告警阈值 | Why |
|---|---|---|
| `Checkpointer.ping()` 失败率 | >1% / 5min | DB 抖动，请求会失败 |
| `Store.ping()` 失败率 | >1% / 5min | 同上 |
| 连接池占用率 | >80% | 即将打满，扩容预警 |
| `put` P99 延迟 | >100ms | 写入变慢，DB 有问题 |
| `get_tuple` P99 延迟 | >50ms | 读取慢影响首字延迟 |
| 分布式锁等待 P99 | >1s | 并发竞争异常 |
| 锁失败率 | >5% | 用户体验问题 |
| checkpoints 表行数增长率 | 异常突增 | 可能有失控的 thread（无限重试）|

### Best practice

```yaml
# K8s liveness probe
livenessProbe:
  exec:
    command: ["python", "-c", "from agent_memory import healthcheck; healthcheck()"]
  initialDelaySeconds: 10
  periodSeconds: 30
  failureThreshold: 3   # 连续 3 次失败 → 重启 pod
```

`healthcheck()` 内部调 `checkpointer.ping()` 和 `store.ping()`，全 True 才返回 0。

### 反例

❌ 只看错误日志不看延迟 → 慢查询拖垮整个 Agent 池都不知道
✅ Prometheus + Grafana 三大金信号（流量 / 错误率 / 延迟）

---

## 九、容量规划

### PG checkpoints 表

单行平均 5-20 KB（取决于消息长度和 messages 数）
1 个 thread 平均 50 个 checkpoint（每轮对话 5-10 个 super-step）

```
预估总量 = DAU × 平均 thread 数/天 × 50 × 10KB
        = 1000 × 3 × 50 × 10KB
        = 1.5 GB / 天
        = 540 GB / 年
```

→ **必须做归档**：按 thread_id hash 分片，>30 天归档冷库。

### Redis 内存

```
内存 = 活跃 thread 数 × 平均 checkpoint 大小 × 平均 cp 数 × TTL 系数
     = 10000 × 10KB × 50 × 0.5
     = 2.5 GB
```

→ Redis 实例 4-8GB 足够（留 1.5x 余量）。

### Best practice

- ✅ 提前做归档脚本（按 thread_id hash 分 16 张表）
- ✅ Redis 走 TTL 自动淘汰，无需归档
- ✅ 大对象（>1MB）走对象存储，DB 只存引用

---

## 十、故障与降级

| 故障 | 行为 | 是否可降级 |
|---|---|---|
| PG 完全不可用 | Agent 报 503 | ❌ 不能 fallback 内存（数据丢失风险）|
| Redis Checkpointer 不可用 | 同上 | ❌ |
| Redis 仅做分布式锁 不可用 | 默认报错 | ⚠️ 可降级允许并发（牺牲一致性，需评估）|
| Embedding 服务不可用 | 自动 ILIKE 降级（已实现） | ✅ |
| 公司 LLM API 抖动 | 上层重试 + 限流 | ✅ |

### Best practice

```
❌ 静默降级：
   Embedding 挂 → 偷偷改用 ILIKE → 用户发现搜索质量下降不知道为什么

✅ 显式降级：
   Embedding 挂 → 走 ILIKE + 打 metric "embedding_fallback_total"
   监控告警 → 立即知道
```

每条降级路径都必须：
1. 打 metric（counter）
2. 配告警（10min 内 >100 次触发）
3. 在 response 中可选地标记（DEBUG header）

---

## 十一、配置中心 / 环境变量

### 当前实现

```python
config = MemoryConfig.from_env()  # 读 AGENT_MEMORY_PG_DSN 等
```

### 接公司配置中心

```python
@classmethod
def from_apollo(cls, namespace: str) -> "MemoryConfig":
    raw = apollo_client.get_config(namespace)
    return cls(**raw)
```

### 热更 vs 冷更

| 字段 | 可热更 | Why |
|---|---|---|
| `pg_pool_max` | ✅ | 重建连接池影响小 |
| `redis_max_connections` | ✅ | 同上 |
| `checkpoint_ttl_days` | ✅ | 仅影响新写入 |
| `lock_timeout` | ✅ | 仅影响新调用 |
| `pg_dsn` | ❌ | 需重启（运行中重建会让 in-flight 请求失败）|
| `redis_url` | ❌ | 同上 |
| `embedding_dim` | ❌ | 改了之前所有索引失效 |

**Best practice**：DSN / URL 等"基础设施地址"放部署模板（K8s ConfigMap），不放配置中心。

---

## 十二、Best Practice 总结清单（20 条）

### 部署

1. ✅ Agent 进程零状态：所有可变数据外置
2. ✅ 连接池在 `setup()` 创建，不在 `__init__`
3. ✅ K8s liveness probe 接 `ping()`，连续 3 次失败重启
4. ✅ DSN / URL 走 ConfigMap，不走配置中心
5. ✅ 单实例 pool_max ≤ DB_max × 0.8 / 实例数

### 配置

6. ✅ 用 ULID 不用 UUID 作为 checkpoint_id
7. ✅ Redis Checkpointer TTL 7 天（含 sorted set 索引）
8. ✅ pre_model_hook 返回 `llm_input_messages` 不返回 `messages`
9. ✅ embed_key 全公司统一约定（默认 "text"）
10. ✅ namespace 用 tuple，禁止段内含分隔符

### 锁

11. ✅ 锁粒度 = thread_id，不要粗化到 user_id
12. ✅ timeout > 单次 invoke 最长耗时 × 2
13. ✅ 锁失败明确报 ConcurrentRequestError
14. ✅ Redis Cluster 用单节点锁（不要 RedLock 跨节点）

### 监控

15. ✅ 必备四指标：ping 失败率 / 池占用 / 写入 P99 / 锁等待 P99
16. ✅ 显式降级而非静默降级
17. ✅ checkpoint 表行数增长异常告警

### 容量

18. ✅ PG 归档：>30 天按 thread_id hash 分片归档冷库
19. ✅ Redis 走 TTL 自动淘汰
20. ✅ 大对象（>1MB）走对象存储，DB 存引用
