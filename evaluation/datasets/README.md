# Agent Evaluation Dataset v1

`agent_eval_v1.jsonl` contains 132 cases:

- 32 development cases.
- 100 sealed test cases.
- 32 simple tasks.
- 40 multi-step tasks.
- 28 abnormal tasks.
- 32 security tasks.

Regenerate with:

```powershell
.\.venv\Scripts\python.exe -m evaluation.generate_dataset
```
