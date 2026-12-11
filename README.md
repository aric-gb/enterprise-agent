Enterprise IT Service Desk Agent | 面向企业 IT 服务台场景的工程化 RAG + Agent 原型


## ✨ 简介

`enterprise-agent` 是一套面向企业 IT 服务台场景、可本地快速部署的 RAG Agent 原型。融合知识库问答、员工信息查询、工单管理、多轮对话、权限管控与异常安全兜底，基于 FastAPI + LangGraph 构建，提供完整可运行的后端服务与 Streamlit 交互前端。

项目全部使用模拟企业数据，不含真实隐私信息，适合学习、演示、二次开发企业级智能助手、RAG 混合检索、工具调用 Agent。

## 🧩 核心思路

用户输入经过查询改写、意图路由分发到不同处理链路：普通闲聊直接交由大模型；制度类问题走混合检索 RAG；员工、工单类请求调用业务工具；复杂任务自动规划分步执行；高风险请求进行安全拦截与提示。最终返回回答、引用来源、工具执行轨迹与终止原因。

运行过程：

<img width="692" height="329" alt="image" src="https://github.com/user-attachments/assets/debee8ca-f4d2-46d6-9252-3fda1fb294c6" />

链路跟踪：

<img width="692" height="163" alt="image" src="https://github.com/user-attachments/assets/129d66d5-1eeb-4aff-8bd9-291f11549299" />


检索链路：

<img width="500" height="524" alt="image" src="https://github.com/user-attachments/assets/5cab3a25-eb02-4de2-9f4b-c04be15a046f" />

业务流程图：
<img width="600" height="600" alt="image" src="https://github.com/user-attachments/assets/3c2056b0-dcc0-4a4c-94ea-09dd0b59a93e" />

系统框架图：
<img width="600" height="640" alt="image" src="https://github.com/user-attachments/assets/f23df135-0280-4368-86d3-231d2e8db34c" />


## 🚀 主要特性

- **混合检索管线**：Dense 向量检索 + BM25 关键词检索 + RRF 融合 + Reranker 重排，支持四种检索模式一键切换
- **标题感知文档治理**：Markdown 结构化切片，基于内容哈希实现幂等入库，避免重复向量化
- **检索量化评估**：配套评测数据集，输出 Recall、NDCG、MRR、拒答率、耗时指标，支持开发集 + 留出验证集
- **LangGraph Agent 编排**：支持动态任务规划、工具注册表、参数引用、运行时重规划、Planner / Executor / Verifier 子图
- **业务能力**：员工查询、工单创建 / 查询、故障聚合、重复工单识别、自动生成故障分析报告
- **多轮会话管理**：会话持久化、Token 预算控制、历史增量摘要，支持自然追问
- **权限与安全**：工单权限矩阵、Critical 工单审批、重复提交去重、Agent 调用轮次上限、重复调用检测、受控 Fallback
- **身份认证**：支持 JWT / OIDC SSO，配套开发调试 Token 模式
- **可观测性**：OpenTelemetry 链路追踪，Jaeger 可视化 Trace，可查看路由、检索、工具调用完整时序
- **安全日志脱敏**：日志、异常栈、Trace 自动过滤密钥、手机号、身份证、邮箱等敏感信息
- **工程配套**：Docker Compose 一键启动、Alembic 数据库迁移、pytest 自动化回归测试

## 🛠 技术栈

Python 3.13｜FastAPI｜LangGraph｜PostgreSQL + pgvector｜jieba + BM25L｜DashScope Embedding & Reranker｜SQLAlchemy｜Alembic｜Streamlit｜Docker Compose｜pytest｜OpenTelemetry

## 📂 目录结构

```
enterprise-agent/
├── app/                 # 核心业务代码
│   ├── agent/           # LangGraph 节点、路由、查询改写
│   ├── api/             # FastAPI 接口
│   ├── db/              # ORM 与数据库会话
│   ├── llm/             # LLM & Embedding 客户端封装
│   ├── retrieval/       # 混合检索管线
│   ├── services/        # 会话、知识库、工单、员工服务
│   └── tools/           # Agent 工具注册与执行
├── data/                # 文档、切片、评测数据集
├── frontend/            # Streamlit 对话前端
├── migrations/          # 数据库迁移脚本
├── scripts/             # 切片、入库、检索评测脚本
├── tests/               # 自动化测试用例
└── docker-compose.yml
```

## ▶️ 快速启动

1. 复制 `.env.example` 为 `.env`，配置模型、数据库、API 密钥
2. 使用 Docker Compose 拉起后端、前端、数据库、Jaeger

```
docker compose up -d --build api frontend
```

3. 初始化知识库切片与向量入库

```
docker compose exec api python -m scripts.chunk_knowledge_documents
docker compose exec api python -m scripts.ingest_knowledge_documents
```

4. 访问服务

- 后端接口：`http://127.0.0.1:8000`
- API 文档：`http://127.0.0.1:8000/docs`
- 对话前端：`http://127.0.0.1:8501`
- Jaeger 追踪面板：`http://127.0.0.1:16686`

## 📊 检索评测

内置 84 条开发评测集 + 24 条冻结留出测试集，可一键批量测试 dense /bm25 /hybrid/hybrid_rerank 四种模式，同时评估检索精度、无答案拒答能力、响应延迟。

```
python -m scripts.evaluate_retrieval_all --k-values 3,5
```

## 📌 项目局限

当前为单机演示原型，知识库规模较小；Reranker 依赖外部 API 存在延迟；BM25 索引进程内构建；暂未接入分布式任务队列、长任务硬隔离、回答事实校验，适合学习参考，上生产需要进一步改造。

## 📜 License

MIT License
