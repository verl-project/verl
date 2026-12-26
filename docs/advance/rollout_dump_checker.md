# Rollout Dump Checker

`scripts/rollout_dump_checker.py` checks that every prompt group present in a V1 PPO rollout dump is internally complete before you spend time on metrics or training debugging with it. Run it after the trainer has finished writing the dump: the checker validates the rows currently in the file and does not detect a dump that is still being written. Without `--expected-groups`, a prompt group that is wholly missing from the file is not reported.

## Background

V1 PPO stores each trajectory in TransferQueue under the key

```text
{prompt_uid}_{session_id}_{output_index}
```

where `session_id` is the rollout slot `0 .. rollout.n - 1` of a prompt and `output_index` counts the trajectories emitted by that session (see `verl/trainer/ppo/v1/tq_schema.py`). When `trainer.rollout_data_dir` is set, the trainer writes the keys of the rows it logged to `<rollout_data_dir>/<global_steps>.jsonl`, one JSON object per row with a `uid` and a `step` field.

A dump can look fine at a glance (for example `32` rows for `8` prompts with `rollout.n=4`) and still be wrong: a session may be missing, a queue key may appear twice, or a session may have been logged with a non-zero output index. The checker reports these per prompt group so you can tell whether a strange reward, loss or throughput number comes from incomplete data.

## Usage

```bash
# check one dump
python scripts/rollout_dump_checker.py rollout_data/1.jsonl --rollout-n 4

# check every *.jsonl file in a directory (numeric file names are sorted numerically)
python scripts/rollout_dump_checker.py rollout_data/ --rollout-n 4

# also assert how many prompt groups are expected and print every group
python scripts/rollout_dump_checker.py rollout_data/1.jsonl --rollout-n 4 --expected-groups 8 --verbose

# agent loops that emit several trajectories per session (contiguous output indices 0..k-1)
python scripts/rollout_dump_checker.py rollout_data/1.jsonl --rollout-n 4 --allow-multi-output
```

| Option | Description |
| --- | --- |
| `paths` | One or more dump files, or directories containing `*.jsonl` files. |
| `--rollout-n` | Required. Expected number of rollouts per prompt (`rollout.n`). |
| `--expected-groups` | Optional expected number of prompt groups per file. Leave it unset when dynamic filtering may drop prompts from the logged batch. Without it, only prompt groups observed in the file are validated, so a wholly missing group is not reported. |
| `--allow-multi-output` | Accept several trajectories per session with contiguous output indices `0..k-1`. Without this flag a session must have exactly one row with output index `0`. |
| `-v`, `--verbose` | Print complete groups as well; by default only invalid groups are listed. |

The script only needs the Python standard library and does not import `verl`, so it can be run in any environment.

## What is checked

Per row:

- the line is valid JSON and a JSON object,
- `uid` has the shape `<prompt_uid>_<session_id>_<output_index>` with non-negative integer indices,
- `step` is a non-negative integer and is identical across the file,
- when the file name is numeric, it matches the recorded `step`.

Per prompt group (all rows sharing the same `prompt_uid`):

- `missing_sessions`: sessions in `0 .. rollout.n - 1` that never appear,
- `unexpected_sessions`: sessions outside `0 .. rollout.n - 1`,
- `duplicate_keys`: `(session_id, output_index)` pairs logged more than once,
- `nonzero_outputs` (default mode): rows whose output index is not `0`,
- `non_contiguous_outputs` (`--allow-multi-output`): sessions whose output indices are not `0 .. k-1`.

Exit status is `0` when every checked file is complete, `1` when any file is invalid, and `2` on argument or I/O errors. A file that cannot be decoded as UTF-8 is reported as invalid; a file that cannot be opened or read is reported as an I/O error with status `2`.

## Example output

```text
rollout_data/1.jsonl: OK (step=1, groups=8, rows=32)
1 file(s) checked: 1 ok, 0 invalid (8 groups, 32 rows)
```

```text
rollout_data/2.jsonl: INVALID (step=2, groups=2, rows=8)
  group p0: missing_sessions=[2], duplicate_keys=[(1, 0)]
  group p1: nonzero_outputs=[(2, 1)]
2 file(s) checked: 1 ok, 1 invalid (10 groups, 40 rows)
```

## Tests

The CPU tests live in `tests/trainer/ppo/v1/test_rollout_dump_checker_on_cpu.py`:

```bash
pytest tests/trainer/ppo/v1/test_rollout_dump_checker_on_cpu.py
```

Last updated: 12/24/2026.
