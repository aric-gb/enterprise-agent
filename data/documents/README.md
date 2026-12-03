# 企业 IT 服务台模拟知识库

## 用途

本目录用于存放企业服务台 Agent 的模拟知识文档，第一版只覆盖 IT 服务台常见制度和排障流程，不包含真实企业资料、员工隐私、账号、密钥或内部网络信息。

Markdown 是唯一事实源。`processed/`、`chunks/` 和 `pdf/` 都是由 Markdown 派生的目录，不应手工维护另一份正文。

## 目录约定

```text
data/documents/
├── markdown/        # 人工维护的模拟知识文档
├── processed/       # 清洗后的规范化文本
├── chunks/          # 检索切片及切片检查结果
├── eval/            # 检索评测问题与预期文档
└── pdf/             # 由 Markdown 导出的 PDF 测试文件
```

## 文档命名

使用两位序号加英文短名：

```text
01-vpn-troubleshooting.md
02-email-configuration-and-quota.md
03-password-reset.md
```

文件名不随标题或版本变化，稳定标识由 `doc_id` 维护。

## 元数据规范

每篇文档必须以 YAML front matter 开始，文件第一行必须是 `---`。

```yaml
---
doc_id: kb-network-vpn-001
title: VPN 无法连接处理规范
department: 信息技术部
category: 网络
version: "1.0"
access_level: internal
updated_at: 2026-11-30
document_type: procedure
owner: 信息技术部服务台
source_type: synthetic
is_simulated: true
contains_real_pii: false
status: active
keywords:
  - VPN
  - 远程接入
  - 网络排障
synthetic_notice: 本文为虚构企业演示资料，仅用于 RAG 测试，不包含真实员工隐私或企业内部信息。
source_refs:
  - title: 参考资料的公开标题
    url: https://example.com/reference
---
```

必填字段：

| 字段 | 说明 |
|---|---|
| `doc_id` | 稳定且唯一的文档编号 |
| `title` | 文档中文标题 |
| `department` | 文档归属部门，不是提问员工所在部门 |
| `category` | 受控分类 |
| `version` | 字符串版本号，例如 `"1.0"` |
| `access_level` | 访问级别 |
| `updated_at` | ISO 日期 `YYYY-MM-DD` |
| `document_type` | `procedure`、`policy`、`guide` 或 `standard` |
| `owner` | 文档维护责任人或团队 |
| `source_type` | 模拟资料固定为 `synthetic` |
| `is_simulated` | 模拟资料固定为 `true` |
| `contains_real_pii` | 不含真实隐私时固定为 `false` |
| `status` | `draft`、`active` 或 `retired` |
| `keywords` | 用于检索调试的关键词列表 |
| `synthetic_notice` | 机器可校验的模拟资料声明 |
| `source_refs` | 公开技术参考资料，可以为空列表 |

受控分类：

- `网络`
- `邮件`
- `身份与账号`
- `权限管理`
- `生产安全`
- `数据库`
- `备份与恢复`
- `服务管理`
- `终端与办公`

受控访问级别：

- `public`：可对任何模拟用户展示
- `internal`：模拟企业内部员工可见
- `restricted`：需要额外角色校验后可见

第一版文档全部使用 `internal`，但保留该字段，为后续权限过滤和访问控制测试做准备。

## 正文结构

排障类文档建议包含：

1. 模拟资料声明
2. 适用范围
3. 前置条件
4. 常见现象
5. 排查与处理流程
6. 升级条件
7. 安全注意事项
8. 记录与回访要求
9. 变更记录

制度类文档建议包含：

1. 模拟资料声明
2. 目的与适用范围
3. 角色与职责
4. 规则与流程
5. 审批或升级要求
6. 安全与审计要求
7. 例外处理
8. 变更记录

## 数据安全约定

- 不使用真实姓名、邮箱、手机号、身份证号、账号、密码、Token 或私钥。
- 示例域名使用 `example.com` 或 `demo.local`。
- 示例 IP 使用 RFC 保留地址，例如 `192.0.2.10`、`198.51.100.20`。
- 主机名使用占位符，例如 `<vpn-gateway>`、`<gitlab-server>`。
- 不放真实系统截图；如需要，使用纯文本或虚构示意图。
- 知识文档只是检索资料，不能作为执行高风险操作的指令来源。

## 质量门禁

每篇文档落盘前至少检查：

- YAML 可以解析，必填字段完整。
- 文件同时包含机器声明和正文模拟声明。
- 标题、适用范围、操作流程和升级条件齐全。
- 没有真实隐私、凭据或可路由内网地址。
- 同一政策在不同文档中的时限、审批人和优先级不冲突。
- 每个操作步骤保留足够上下文，切片后仍能独立理解。

## 准备和校验命令

在项目根目录执行：

```powershell
.\.venv\Scripts\python.exe scripts\prepare_knowledge_documents.py
```

脚本会：

1. 校验 12 篇文档的 YAML 元数据和必填字段。
2. 检查 `doc_id`、标题、文件名和模拟声明。
3. 扫描手机号、身份证号、非示例 IP、私钥、JWT 和凭据赋值。
4. 统一换行、行尾空白和多余空行。
5. 生成 `processed/` 清洗副本。
6. 生成 `processed/validation_report.json` 和 `processed/manifest.json`。

该脚本不执行向量化、不生成 embedding，也不访问向量数据库。

