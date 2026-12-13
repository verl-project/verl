# AIME Variants

Last updated: 12/07/2026.

AIME (American Invitational Mathematics Examination) is a standard validation benchmark for math RL recipes in `verl`. Upstream Hugging Face repositories publish **AIME 2024, 2025, and 2026** (including I/II sessions) as raw `(problem, answer)` tables. `examples/data_preprocess/aime.py` verifies their SHA-256 digests and converts them into `verl`'s `RLHFDataset` Parquet format.

AIME validation datasets are kept separate from [DAPO-Math training dataset variants](dapo_math_variants.md).

---

## Primary Upstream Hugging Face Sources

| Hugging Face Dataset | Scope | Rows | Raw Schema | Declared License | Community Harness Alignment |
| --- | --- | ---: | --- | --- | --- |
| [`HuggingFaceH4/aime_2024`](https://huggingface.co/datasets/HuggingFaceH4/aime_2024) | 2024 (I + II) | 30 | `id, problem, solution, answer, url, year` | Not declared in pinned card | Problem texts, IDs (`60..89`), and answers match [Harbor](https://github.com/laude-institute/harbor/tree/main/adapters/aime)'s `test2024.jsonl` and [`MathArena/aime_2024_I`](https://huggingface.co/datasets/MathArena/aime_2024_I) / [`_II`](https://huggingface.co/datasets/MathArena/aime_2024_II). |
| [`MathArena/aime_2025`](https://huggingface.co/datasets/MathArena/aime_2025) (`_I` / `_II`) | 2025 (I + II) | 30 (15 + 15) | `problem_idx, problem, answer` | `cc-by-nc-sa-4.0` | Answers and `2025-II` texts match Harbor's `test2025-{I,II}.jsonl`; `2025-I` retains full TikZ/Asymptote diagrams on Q2/Q10/Q11. |
| [`MathArena/aime_2026`](https://huggingface.co/datasets/MathArena/aime_2026) (`_I`) | 2026 (I + II) | 30 (`_I`: 15) | `problem_idx, problem, answer` | `cc-by-nc-sa-4.0` | Pinned at commit `d2de22f3...` (used by MathArena and DeepMind `gbench`); retains regional II #10 variant (`850`, see [discussion #2](https://huggingface.co/datasets/MathArena/aime_2026/discussions/2)). |

---

## Preparing 2024–2026 Datasets with `examples/data_preprocess/aime.py`

`examples/data_preprocess/aime.py` builds 15-problem session splits, 30-problem yearly splits, and the combined 90-problem 2024–2026 suite. Generated `data_source` tags (`aime2024-I`..`aime2026-II`) route automatically to `math_dapo.compute_score`:

```bash
# Default: boxed suffix ("\n\nLet's think step by step and output the final answer within \boxed{}.")
python examples/data_preprocess/aime.py --output-dir ~/data/aime

# Minerva / DAPO "Answer: $Answer" wrapper
python examples/data_preprocess/aime.py \
    --prompt-format dapo_answer \
    --output-dir ~/data/aime-dapo-answer

# Clean problem text without instruction wrapper (when using system prompt / chat template)
python examples/data_preprocess/aime.py \
    --prompt-format clean \
    --output-dir ~/data/aime-clean
```

Generated files under `--output-dir`:

- **Per-session splits (`15` rows each)**: `aime2024-I.parquet`, `aime2024-II.parquet`, `aime2025-I.parquet`, `aime2025-II.parquet`, `aime2026-I.parquet`, `aime2026-II.parquet`.
- **Per-year splits (`30` rows each)**: `aime2024.parquet`, `aime2025.parquet`, `aime2026.parquet`.
- **Combined 3-year suite (`90` rows)**: `aime2024-2026.parquet` and `manifest.json`. See [Recipe: Score Centering](../algo/score_centering.md) for offline `VAL_ONLY=True` evaluation and `--summarize-eval` `Mean@32 / Pass@32 / Maj@32` aggregation.

For multi-turn tool-integrated AIME 2024 evaluation (`code_interpreter`), see `examples/data_preprocess/aime2024_multiturn_w_tool.py`.

## Verification, Offline Cache & Provenance

- **Pinned revisions & cross-verification**: Each upstream file's commit SHA, byte length, and SHA-256 are verified before loading. Answers and problem sets are cross-checked across session sources, and `default_compute_score` is validated on every row.
- **Legacy files & offline cache**: `--existing-aime2024` and `--existing-aime2025` validate and reuse existing 30-row Parquet files while adding `year`, `session`, and `problem_number`. `--source-dir` loads an offline cache (`<publisher>--<dataset>/data/...`) with full byte and hash verification.
- **Licensing**: MathArena sources declare `CC BY-NC-SA 4.0`. `HuggingFaceH4/aime_2024` does not declare a license (`manifest.json` records `license: null`). Generated Parquet files do not inherit `verl`'s Apache-2.0 license; check each source's terms independently.
