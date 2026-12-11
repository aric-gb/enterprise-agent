# Enterprise Agent 项目交接摘要

## 项目定位

面向模拟企业 IT 服务台场景的 RAG + Tool Agent 工程化原型。

## 技术栈

Python、FastAPI、LangGraph、PostgreSQL 16、pgvector、
text-embedding-v4、SQLAlchemy、Alembic、Streamlit、Docker。

## 当前核心能力

- 12 篇模拟制度文档，135 个标题感知切片。
- 1024 维 Embedding，pgvector HNSW 余弦索引。
- 文档哈希驱动的幂等知识入库。
- 84 条检索评测：Recall@3 98.33%，无关问题拒答率 100%。
- 多轮会话、动态 Token 预算、结构化滚动历史摘要。
- 七类基础意图 + complex_task 复杂任务路由。
- Planner / Executor / Verifier 通用任务子图。
- 动态 DAG、工具白名单、参数引用、步骤重试、运行时重规划。
- 工单查询、部门员工查询、过滤排序、员工×故障类型聚合。
- 工单身份权限、Critical 审批门控、10 分钟重复提交去重。
- 执行预算、重复工具调用检测、模型格式异常 Fallback。
- 任务与步骤持久化：`agent_tasks`、`agent_task_steps`。
- 前端任务时间线、步骤状态、报告预览与下载。

## 最近修复

- 修复“部门人员 + 工单 + 排序分类”被误判为 `ticket_query` 的问题。
- 更新规则：同时出现员工/部门/人员和工单，并包含排序、分类、分组、
  聚合、统计等结构化动作时，路由到 `complex_task`。
- 实际聊天验收成功，Planner 生成：
  `list_department_employees → list_tickets → aggregate_tickets`。

## 运行

```powershell
cd E:\ai实习\enterprise-agent
docker compose up -d
```

- 前端：http://127.0.0.1:8501
- API 文档：http://127.0.0.1:8000/docs
- PostgreSQL：127.0.0.1:5433

停止：

```powershell
docker compose stop
```

不要执行 `docker compose down -v`，否则会删除数据库卷。

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

当前结果：`127 passed`。

GitHub Actions 会在 Python 3.13 + pgvector/PostgreSQL 16 环境中执行数据库迁移、
写入确定性种子数据并运行全量测试。
