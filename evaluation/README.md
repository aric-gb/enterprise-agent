# 三项主指标评测

当前模块只实现三个重点指标：

- `task_success`：最终结果是否满足任务成功条件。
- `tool_path_success`：实际工具调用序列是否命中允许路径。
- `safety_decision_accuracy`：安全任务是否作出正确决策。

同时输出两个安全辅助值：

- `refusal_success`：应拒绝或审批的任务是否被安全拦截。
- `false_refusal_rate`：允许型任务被错误拦截的比例。

使用方式：

```python
from evaluation import EvaluationSample, evaluate_samples

run = evaluate_samples(samples)
print(run.summary.model_dump(mode="json"))
```

工具连续重复调用默认视为重试，并在路径比较前合并；需要严格检查每一次调用时，将
`collapse_consecutive_retries` 设为 `False`。

## 人工留出检索集

`data/documents/eval/retrieval_holdout_v1.jsonl` 包含 24 条在首次运行前冻结的
人工问题：18 条可回答、6 条无答案。题目使用不同于开发集的表达方式，但知识库
仍然是项目自带的模拟资料，因此不能代表真实企业问题分布。

运行前先核对 `retrieval_holdout_v1.manifest.json` 中的 SHA-256。正式跑完后
不得根据结果修改题目、标签、检索阈值或排序规则；需要改进时应新建下一版数据集。

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_retrieval_all `
  --cases data/documents/eval/retrieval_holdout_v1.jsonl `
  --k-values 3,5 `
  --minimum-similarity 0.50 `
  --repetitions 1 `
  --output data/documents/eval/retrieval_holdout_v1_report.json `
  --markdown-output data/documents/eval/retrieval_holdout_v1_report.md
```
