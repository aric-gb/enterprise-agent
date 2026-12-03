# 企业 IT 服务台 Agent

面向模拟企业 IT 服务台场景的 RAG Agent 工程化原型。项目将知识库检索、员工查询、工单操作、多轮对话、权限控制和故障兜底整合为一个可运行的 FastAPI 服务。

> 本项目使用模拟企业资料，不包含真实员工隐私、凭据或企业内部网络信息，不代表已上线的生产系统。

## 项目能力

```text
用户请求
  ↓
Query Rewrite
  ↓
意图路由
  ├── 普通对话 → LLM
  ├── 知识问答 → pgvector 检索 → LLM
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
- 内容哈希驱动的幂等知识入库。
- 七类意图路由，普通问题不会全部触发 RAG。
- 多轮会话持久化、Token 预算和历史结构化摘要。
- Query Rewrite，支持“那账号锁定以后呢”一类追问。
- LangGraph 工具调用和业务系统协作。
- LLM/工具轮数限制、重复调用检测和安全 Fallback。
- 工单权限矩阵、Critical 工单审批门控和重复提交去重。
- 检索评测、API 回归测试和 Agent 故障注入测试。

## 技术栈

- Python 3.13
- FastAPI
- LangGraph
- PostgreSQL 16
- pgvector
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

### 3. 首次初始化知识库

数据库已由 Alembic 迁移创建。空的 Docker volume 首次启动后，需要执行：

```powershell
docker compose exec api python -m scripts.chunk_knowledge_documents
docker compose exec api python -m scripts.ingest_knowledge_documents
```

重复运行入库脚本时，内容哈希和模型版本不变会跳过，避免重复向量与不必要的 API 调用。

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
| 历史上下文预算 | 3000 Token |

触发执行预算、重复调用、非法工具参数或模型响应格式异常时，Agent 会进入受控 Fallback，并通过 `termination_reason` 返回原因。

## 测试与评测

运行全量测试：

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

当前结果：

```text
57 passed
```

运行检索评测：

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_retrieval --top-k 3 --minimum-similarity 0.50
```

当前检索评测：

```text
评测问题：84
可回答：60
应拒答：24

Recall@3：98.33%
Top-1 Accuracy：86.67%
MRR：0.9194
无关问题拒答率：100%
```

评测详细结果见 `data/documents/eval/retrieval_report.json`。

## 已知限制

- 知识库目前包含 12 篇模拟文档和 135 个切片，规模不足以代表真实企业知识库。
- 检索采用向量召回，尚未加入 BM25 混合检索和 Reranker。
- 员工身份为可信上下文注入，尚未实现真实 SSO/JWT 认证。
- 当前是单机部署，没有分布式任务队列和水平扩展。
- 单个长时间阻塞工具尚未实现强制超时中断。
- 将来源展示给用户后，尚未自动校验生成回答中的每个陈述是否都被引用支持。

## 工程亮点

1. RAG 不只验证“能回答”，还通过固定数据集评估召回、排序和拒答。
2. 文档更新使用哈希判断和事务化替换，支持幂等重复执行。
3. 意图路由避免所有请求都调用 Embedding。
4. 多轮上下文同时使用 Token 预算和结构化摘要。
5. 工具权限失败采用 fail-closed，避免模型绕过业务权限。
6. 对 Agent 死循环、重复调用、工具异常和模型格式错误提供受控退出。
