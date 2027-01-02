# GDPO

GDPO is a multi-reward, rubric-style variant whose advantage estimator aggregates several reward signals (accuracy, format, etc.). It uses a custom reward manager and a custom scoring function.

## Canonical Scripts

| Script                               | Infer | Train | Platform |
|--------------------------------------|-------|-------|----------|
| `run_qwen3_8b_fsdp.sh`          | vLLM  | FSDP  | NVIDIA   |

Prepare a rubric-style dataset (e.g. `rlla_4k`) and point `DATA_DIR` to it.
The example's [RLLA scorer](reward_fn.py) expects a tagged ground-truth string.
Each line inside `<tool_call>` must contain a JSON object with `name` and `parameters`.
For a different rubric, supply a custom scorer that returns `score`, `accuracy_reward` and `format_reward`.

## Key Flags

- `algorithm.adv_estimator=gdpo`
- `+algorithm.gdpo_reward_keys='["accuracy_reward", "format_reward"]'`
- `reward.reward_manager.name=gdpo`
- `reward.custom_reward_function.path=$REPO_ROOT/examples/gdpo_trainer/reward_fn.py`
