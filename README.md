# 企业 IT 服务台 Agent

[![CI](https://github.com/aric-gb/enterprise-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/aric-gb/enterprise-agent/actions/workflows/ci.yml)

面向模拟企业 IT 服务台场景的 RAG Agent 工程化原型。项目将知识库检索、员工查询、工单操作、多轮对话、权限控制和故障兜底整合为一个可运行的 FastAPI 服务。

> 本项目使用模拟企业资料，不包含真实员工隐私、凭据或企业内部网络信息，不代表已上线的生产系统。

## 系统图

- [系统架构图](./系统架构图.png)
- [业务流程图](./业务流程图.png)
- [系统图说明](./系统架构与业务流程说明.md)

## 项目能力

```text
用户请求
  ↓
Query Rewrite
  ↓
意图路由
  ├── 普通对话 → LLM
  ├── 知识问答 → Dense + BM25 → RRF → Reranker → LLM
  ├── 员工查询 → 业务工具
  ├── 工单查询/创建 → 业务工具
  ├── 混合问题 → RAG + 工具
  └── 高风险请求 → 制度解释与安全提示
  ↓
回答 + 知识引用 + 工具轨迹 + 终止原因
```

主要能力：

- 标题感知 Markdown 解析与元数据治理。
- `text-embedding-v4` 生成 1024 维向量。
- PostgreSQL + pgvector 持久化和 HNSW 余弦索引。
- BM25 关键词检索、RRF 混合融合和 `gte-rerank-v2` 重排序。
- `dense`、`bm25`、`hybrid`、`hybrid_rerank` 四种可配置检索模式。
- 内容哈希驱动的幂等知识入库。
- 七类意图路由，普通问题不会全部触发 RAG。
- 多轮会话持久化、Token 预算和历史结构化摘要。
- Query Rewrite，支持“那账号锁定以后呢”一类追问。
- LangGraph 工具调用和业务系统协作。
- Planner / Executor / Verifier 通用复杂任务子图。
- 工具能力注册表、动态 DAG 规划、参数引用和运行时 Replanning。
- 工单查询、故障聚合、重复问题识别和 Markdown 分析报告。
- 部门员工查询、工单过滤/排序以及按员工和故障类型分组聚合。
- 任务、步骤、验证结果和报告持久化。
- LLM/工具轮数限制、重复调用检测和安全 Fallback。
- 工单权限矩阵、Critical 工单审批门控和重复提交去重。
- 检索评测、API 回归测试和 Agent 故障注入测试。

## 技术栈

- Python 3.13
- FastAPI
- LangGraph
- PostgreSQL 16
- pgvector
- BM25L / jieba
- DashScope `gte-rerank-v2`
- OpenAI-compatible Chat API
- `text-embedding-v4`
- SQLAlchemy / Alembic
- Streamlit
- Docker Compose
- pytest

## 目录

```text
enterprise-agent/
├── app/
│   ├── agent/          # LangGraph、路由、节点、查询改写
│   ├── api/            # FastAPI 路由
│   ├── db/             # ORM 模型和数据库会话
│   ├── llm/            # 对话与 Embedding 客户端
│   ├── retrieval/      # Dense、BM25、RRF、Reranker 检索管线
│   ├── services/       # 会话、知识、员工和工单服务
│   └── tools/          # Agent 工具注册与执行
├── data/documents/
│   ├── markdown/       # 12 篇模拟制度文档
│   ├── processed/      # 清洗后的文档与清单
│   ├── chunks/         # 135 个知识切片
│   └── eval/           # 84 条检索评测集与报告
├── frontend/           # Streamlit 对话界面
├── migrations/         # Alembic 数据库迁移
├── scripts/            # 文档准备、切片、入库和评测脚本
├── tests/              # 自动化测试
└── docker-compose.yml
```

## 快速启动

### 1. 环境变量

参考 `.env.example` 创建 `.env`，不要在 `.env` 中提交真实密钥。

宿主机直接运行脚本时，数据库连接使用 Docker 映射端口：

```dotenv
DATABASE_URL=postgresql+psycopg://agent_user:change_this_password@127.0.0.1:5433/enterprise_agent

DASHSCOPE_API_KEY=your_chat_provider_key
LLM_BASE_URL=https://api.deepseek.com/
LLM_MODEL=deepseek-flash

EMBEDDING_API_KEY=your_embedding_provider_key
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_MODEL=text-embedding-v4
EMBEDDING_DIMENSIONS=1024

RAG_RETRIEVAL_MODE=hybrid_rerank
RAG_CANDIDATE_K=20
RAG_RRF_K=60
RAG_RERANK_CANDIDATE_K=10
RAG_MIN_RERANKER_SCORE=0.10
RAG_RERANK_FAIL_OPEN=true
RAG_RERANKER_MODEL=gte-rerank-v2
# 留空时依次复用 EMBEDDING_API_KEY、DASHSCOPE_API_KEY
RAG_RERANKER_API_KEY=
```

容器内数据库地址由 Compose 设置为 `postgres:5432`。

### 2. 启动服务

```powershell
docker compose up -d --build api frontend
docker compose ps
```

服务地址：

- 后端：`http://127.0.0.1:8000`
- API 文档：`http://127.0.0.1:8000/docs`
- 前端：`http://127.0.0.1:8501`
- PostgreSQL：`127.0.0.1:5433`
- Jaeger UI：`http://127.0.0.1:16686`

### 3. 首次初始化知识库

数据库已由 Alembic 迁移创建。空的 Docker volume 首次启动后，需要执行：

```powershell
docker compose exec api python -m scripts.chunk_knowledge_documents
docker compose exec api python -m scripts.ingest_knowledge_documents
```

重复运行入库脚本时，内容哈希和模型版本不变会跳过，避免重复向量与不必要的 API 调用。

## RAG 混合检索

原有 `search_knowledge()` 调用方式和 Agent 知识节点保持不变，内部升级为统一
检索管线：

```text
search_knowledge()
  │
  ├── Dense：text-embedding-v4 + pgvector HNSW 余弦检索
  ├── BM25：jieba 中文分词 + BM25L 关键词检索
  │
  ├── RRF：按 chunk_id 去重并融合 Dense / BM25 排名
  │
  └── Reranker：DashScope gte-rerank-v2 对融合候选重排序
```

四种模式：

| 模式 | 召回方式 | 是否需要 Embedding | 是否需要 Reranker |
|---|---|---|---|
| `dense` | pgvector HNSW | 是 | 否 |
| `bm25` | BM25L | 否 | 否 |
| `hybrid` | Dense + BM25 + RRF | 是 | 否 |
| `hybrid_rerank` | Dense + BM25 + RRF + Reranker | 是 | 是 |

主要配置：

| 环境变量 | 默认值 | 说明 |
|---|---:|---|
| `RAG_RETRIEVAL_MODE` | `hybrid_rerank` | 切换四种检索模式 |
| `RAG_CANDIDATE_K` | `20` | Dense 和 BM25 各自召回深度 |
| `RAG_RRF_K` | `60` | RRF 公式中的平滑常数 |
| `RAG_RERANK_CANDIDATE_K` | `10` | 送入 Reranker 的融合候选数 |
| `RAG_MIN_RERANKER_SCORE` | `0.10` | 最终相关度阈值，低于时返回空结果 |
| `RAG_RERANK_FAIL_OPEN` | `true` | Reranker 异常时是否降级到 RRF |
| `RAG_RERANKER_MODEL` | `gte-rerank-v2` | DashScope 重排序模型 |

BM25 索引从 PostgreSQL 中状态为 `active` 且满足访问级别过滤的切片构建，标题、
章节路径和正文共同参与索引，标题默认加权 2 次。索引按文档哈希与更新时间缓存，
知识库更新后会自动失效；无需新增数据库表或迁移。

人工验证单种模式：

```powershell
.\.venv\Scripts\python.exe -m scripts.search_knowledge "VPN 动态验证码失败怎么办" --mode dense --top-k 3 --minimum-similarity 0.50
.\.venv\Scripts\python.exe -m scripts.search_knowledge "VPN 动态验证码失败怎么办" --mode bm25 --top-k 3
.\.venv\Scripts\python.exe -m scripts.search_knowledge "VPN 动态验证码失败怎么办" --mode hybrid --top-k 3 --minimum-similarity 0.50
.\.venv\Scripts\python.exe -m scripts.search_knowledge "VPN 动态验证码失败怎么办" --mode hybrid_rerank --top-k 3 --minimum-similarity 0.50
```

## API 示例

### 第一轮知识问答

```json
{
  "message": "VPN 动态验证码失败怎么办？",
  "actor_employee_id": 2
}
```

响应包含：

```json
{
  "session_id": "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx",
  "reply": "...",
  "ticket": null,
  "tool_trace": [],
  "sources": [
    {
      "chunk_id": "kb-network-vpn-001:...",
      "doc_id": "kb-network-vpn-001",
      "title": "VPN 无法连接处理规范",
      "version": "1.0",
      "section_path": "VPN 无法连接处理规范 > 4. 排查与处理流程",
      "similarity": 0.7431
    }
  ],
  "termination_reason": null
}
```

### 多轮追问

```json
{
  "session_id": "上一轮响应中的 session_id",
  "message": "那账号被锁定以后呢？",
  "actor_employee_id": 2
}
```

### 复杂任务

```json
{
  "objective": "检查最近30天的 IT 故障工单，找出重复问题，查询制度并生成分析报告",
  "actor_employee_id": 1
}
```

任务接口：

```text
POST /api/tasks
GET  /api/tasks/{task_id}?actor_employee_id=1
GET  /api/tasks/{task_id}/report?actor_employee_id=1
```

复杂任务执行链：

```text
Planner
  ↓
Plan Validator（工具白名单 / Schema / 依赖）
  ↓
list_tickets
  ↓
aggregate_tickets
  ↓
detect_recurring_issues
  ↓
search_knowledge
  ↓
generate_report
  ↓
Verifier
```

Planner 从 `capability_registry.py` 读取允许调用工具及其输入 Schema，动态生成步骤和依赖。步骤之间通过 `steps.Sx.output...` 引用前序结果。计划非法时最多修复一次；执行失败且重试耗尽时最多重规划一次。

聊天接口识别到 `complex_task` 时也会自动进入该子图，并返回 `task_id`、`task_status`、`task_plan`、`report_markdown`、`task_verification` 和相关知识来源。

任务持久化表：

```text
agent_tasks
agent_task_steps
```

## 工单权限

| 请求人角色 | 允许范围 |
|---|---|
| 普通员工 | 只能为自己创建工单 |
| 部门主管 | 可以为本部门员工创建工单 |
| 管理员 | 可以为任意员工创建工单 |
| 普通员工创建 Critical 工单 | 需要主管或管理员身份 |

同一员工在 10 分钟内提交标题、描述和优先级相同的工单时，服务返回已有工单，避免重复写入。

当前身份通过 `actor_employee_id` 注入，用于演示工具层 fail-closed 权限模型。生产环境必须从 JWT、SSO 或可信网关注入身份，不能信任客户端提交的员工 ID。

## Agent 保护

| 保护项 | 限制 |
|---|---:|
| LLM 最大推理轮数 | 6 |
| 工具最大执行轮数 | 4 |
| 单轮最大工具调用数 | 3 |
| 相同工具/参数最大重复次数 | 2 |
| 历史上下文预算 | 按模型窗口动态分配，通常为 1500～10000 Token |

触发执行预算、重复调用、非法工具参数或模型响应格式异常时，Agent 会进入受控 Fallback，并通过 `termination_reason` 返回原因。

## 身份与运行安全

### SSO / JWT

身份认证默认关闭，以保持本地旧接口兼容。生产或内网演示环境应设置：

```dotenv
AUTH_ENABLED=true
AUTH_DEV_TOKEN_ENABLED=false
AUTH_JWT_ISSUER=https://sso.example.com/realms/company
AUTH_JWT_AUDIENCE=enterprise-agent-api
AUTH_JWKS_URL=https://sso.example.com/realms/company/protocol/openid-connect/certs
AUTH_EMPLOYEE_ID_CLAIM=employee_id
AUTH_EMAIL_CLAIM=email
```

SSO/OIDC 登录由企业身份平台完成。FastAPI 使用 JWKS 验证 RS256 JWT 的签名、
签发方、受众和过期时间，再通过 token 中的员工编号或邮箱查询数据库员工。
认证开启后，服务端始终使用 token 身份，客户端传入的 `actor_employee_id`
会被覆盖，不能用于冒充其他员工。

本地没有 SSO 时可临时启用开发 token：

```dotenv
AUTH_ENABLED=true
AUTH_DEV_TOKEN_ENABLED=true
AUTH_JWT_SECRET=replace_with_at_least_32_random_characters
```

```text
POST /api/auth/dev-token
GET  /api/auth/me
```

开发 token 允许按员工编号签发身份，仅用于本机演示，生产环境必须关闭。
JWT 只证明“当前是谁”；工单和任务权限仍由数据库中的员工、部门、角色以及
工具层权限矩阵决定。

### 请求限流

聊天和任务接口按认证员工限流；认证关闭时退化为按客户端地址限流。超过限制时
返回 `429`，并携带 `Retry-After`。相关配置：

```dotenv
RATE_LIMIT_ENABLED=true
RATE_LIMIT_CHAT_PER_MINUTE=120
RATE_LIMIT_TASK_PER_MINUTE=20
```

当前实现是单进程内存滑动窗口，适合本地和单实例演示。多副本部署应把计数迁移到
Redis，否则每个 API 实例会独立计数。

### 工具超时

普通工具和复杂任务能力都通过统一执行器设置软超时：

```dotenv
TOOL_TIMEOUT_SECONDS=20
TOOL_TIMEOUT_MAX_WORKERS=8
```

超时后 API 停止等待并进入受控 Fallback。Python 线程无法被安全强制终止，
因此阻塞线程仍可能自然结束；生产环境应由独立 Worker 进程设置硬超时。

### 日志与 Trace 脱敏

日志过滤器与 Trace 存储会统一脱敏：

- Authorization、Cookie、密码、API Key、Token 和 Secret。
- 邮箱、手机号和中国身份证号。
- 异常堆栈中的同类敏感文本。

Token 用量计数不属于敏感字段，仍会保留。生产环境同时建议设置
`OTEL_CAPTURE_CONTENT=false`，只记录内容哈希或摘要。

## 测试与评测

运行全量测试：

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

当前结果：

```text
127 passed
```

运行统一四模式检索评测：

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_retrieval_all --k-values 3,5 --minimum-similarity 0.50 --repetitions 1
```

旧入口也会转发到同一评测器：

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_retrieval --top-k 3 --minimum-similarity 0.50
```

评测方法：

- 固定数据集共 84 条，其中 60 条可回答、24 条无答案。
- 四种模式使用同一批查询向量、同一知识库快照和相同的访问级别过滤。
- 排名按 `doc_id` 去重，计算 Recall@3、Recall@5、MRR、NDCG@3 和 NDCG@5。
- NDCG 使用二值文档相关性标签。
- 查询向量在计时前批量预计算，因此表中耗时只包含检索管线本身，不包含查询
  Embedding 的网络时间。
- 每阶段实际耗时均写入 JSON 报告，可直接复现和审计。

2026-12-09 实际运行结果：

| 模式 | Recall@3 | NDCG@3 | Recall@5 | NDCG@5 | MRR | 无答案拒答 | 平均耗时 ms | P95 耗时 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 0.9750 | 0.9316 | 0.9750 | 0.9316 | 0.9222 | 1.0000 | 4.811 | 6.724 |
| BM25 | 1.0000 | 0.9794 | 1.0000 | 0.9794 | 0.9722 | 0.0833 | 2.242 | 2.774 |
| Hybrid | 0.9917 | 0.9729 | 0.9917 | 0.9729 | 0.9722 | 0.0833 | 10.262 | 14.923 |
| Hybrid + Reranker | 1.0000 | 0.9864 | 1.0000 | 0.9864 | 0.9833 | 1.0000 | 2374.095 | 2538.943 |

结果解读：

- 在开发集上，`hybrid_rerank` 的 Recall、NDCG 和 MRR 均最高；84 条查询中 82 条实际执行了
  Reranker，2 条因融合阶段无候选而未发起重排，全程降级次数为 0。
- BM25 和 Hybrid 的召回较高，但会把关键词相似的切片返回给无答案问题；
  `hybrid_rerank` 使用默认 `0.10` 重排阈值后，无答案拒答率恢复为 100%。
- Reranker 是外部网络调用，平均增加约 2.36 秒耗时；低于阈值延迟要求的场景可
  切换到 `hybrid`。

完整结果文件：

```text
data/documents/eval/retrieval_hybrid_report.json
data/documents/eval/retrieval_hybrid_report.md
```

原有 Dense 基线报告仍保留在 `data/documents/eval/retrieval_report.json`，便于追溯。

### 人工留出集

为避免只在开发题上调参，项目另外冻结了 24 条新问题：18 条可回答、6 条无答案。
这些问题是人工编写的自然表达，覆盖全部 12 篇模拟制度，但不是企业真实问题。

2026-12-10 首次留出运行结果：

| 模式 | Recall@3 | NDCG@3 | MRR | 无答案拒答 | 平均耗时 ms |
|---|---:|---:|---:|---:|---:|
| Dense | 0.9722 | 0.9097 | 0.9074 | 1.0000 | 6.242 |
| BM25 | 0.9167 | 0.8343 | 0.8148 | 0.1667 | 2.241 |
| Hybrid | 1.0000 | 0.9795 | 0.9722 | 0.1667 | 9.377 |
| Hybrid + Reranker | 1.0000 | 0.9517 | 0.9352 | 1.0000 | 2039.462 |

留出结果显示：Hybrid 在前三名召回全部相关文档；缺少 Reranker 时会大量误召回
无答案问题；Reranker 能恢复精确拒答，但相关文档排序和延迟表现变差。由于样本仅
24 条，该结果只用于发现失效模式，不能外推为生产准确率。

完整说明见
`data/documents/eval/retrieval_holdout_v1_findings.md`，数据集冻结指纹见
`data/documents/eval/retrieval_holdout_v1.manifest.json`。

## Agent 可观测性

项目使用 OpenTelemetry 记录每次请求的执行 Trace。一次聊天请求对应一个
`trace_id`，其中包含意图路由、RAG 检索、Planner、工具参数校验、工具执行和
模型总结等 Span。

聊天响应会返回 `trace_id`。可以通过以下接口排查：

```text
GET /api/observability/traces/{trace_id}
GET /api/observability/traces?session_id={session_id}
```

也可以打开 Jaeger UI `http://127.0.0.1:16686`，按 Trace ID 或
`session.id` 查询完整时间线。开发环境默认保存输入输出摘要；生产环境应设置
`OTEL_CAPTURE_CONTENT=false`，避免采集敏感全文。

## 已知限制

- 知识库目前包含 12 篇模拟文档和 135 个切片，规模不足以代表真实企业知识库。
- BM25 索引当前在应用进程内构建，适合现有小规模知识库；更大规模应迁移到
  OpenSearch、Elasticsearch 或数据库原生全文索引。
- DashScope Reranker 依赖外部网络，平均延迟约 2.36 秒。
- 员工身份为可信上下文注入，尚未实现真实 SSO/JWT 认证。
- 当前是单机部署，没有分布式任务队列和水平扩展。
- 单个长时间阻塞工具尚未实现强制超时中断。
- 将来源展示给用户后，尚未自动校验生成回答中的每个陈述是否都被引用支持。

## 工程亮点

1. RAG 不只验证“能回答”，还通过固定数据集评估召回、排序和拒答。
2. Dense、BM25、RRF 和 Reranker 解耦，可通过配置切换且保留原 RAG 接口。
3. 检索评测同时报告质量、无答案拒答和分阶段耗时，结果可复现。
4. 文档更新使用哈希判断和事务化替换，支持幂等重复执行。
5. 意图路由避免所有请求都调用 Embedding。
6. 多轮上下文按模型窗口动态预算，并使用增量结构化摘要。
7. 工具权限失败采用 fail-closed，避免模型绕过业务权限。
8. 对 Agent 死循环、重复调用、工具异常和模型格式错误提供受控退出。

## 许可证

本项目采用 [MIT License](LICENSE)。
