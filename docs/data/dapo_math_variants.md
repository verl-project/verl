# DAPO-Math Variants

Last updated: 12/07/2026.

Math RL recipes in `verl` (DAPO, SimpleTIR, OTB, DPPO, Score Centering, ReTool) commonly train on [`BytedTsinghua-SIA/DAPO-Math-17k`](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k) or its filtered derivatives. This page lists the primary public Hugging Face releases, including solve-rate filtered splits that require offline rollout curation.

Validation benchmarks such as [AIME 2024–2026](aime_variants.md) are kept **separate** from DAPO-Math training datasets.

---

## Primary Public Hugging Face Datasets

| Hugging Face Dataset | Parquet Path | Rows | Curation / Why Use It | Prompt Format | Raw `data_source` | Direct `verl` CLI Usage |
| --- | --- | ---: | --- | --- | --- | --- |
| [`BytedTsinghua-SIA/DAPO-Math-17k`](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k) | `data/dapo-math-17k.parquet` | 1,791,700 | Official release: 100× repeats of 17,917 UUIDs (17,398 unique prompts) | `Answer: $Answer` wrapper | `"math_dapo"` | Ready out of the box (`default_compute_score` routes `"math_dapo"` to `math_dapo.compute_score`). |
| [`open-r1/DAPO-Math-17k-Processed`](https://huggingface.co/datasets/open-r1/DAPO-Math-17k-Processed) | `all/` / `en/` / `cn/` | 17,398 (`en`: 14,116, `cn`: 3,282) | Prompt-deduplicated and split by language (`en` / `cn`) | Plain `str` (`prompt: str`) | `"math_dapo"` | Wrap `prompt` into `[{"role": "user", "content": ...}]` before loading with `RLHFDataset`. |
| [`aaabiao/dapo_filter`](https://huggingface.co/datasets/aaabiao/dapo_filter) | `train.parquet` | 13,044 | Offline solve-rate filtered ([SimpleTIR](https://arxiv.org/abs/2509.02479)); 12,691 unique prompts + 353 duplicates | `\boxed{}` suffix | `"dapo_filter"` | Zero-edit with `reward.preset=math_dapo` (prefer `Jiawei415/DPAO_filter` for deduplicated prompts). |
| [`Jiawei415/DPAO_filter`](https://huggingface.co/datasets/Jiawei415/DPAO_filter) | `train/dapo_filter.parquet` | 12,691 | `aaabiao/dapo_filter` + first-occurrence `prompt` dedup ([OTB](https://arxiv.org/abs/2602.07078)) | `\boxed{}` suffix | `"dapo_filter"` | Zero-edit with `reward.preset=math_dapo`. **Ignore** `test/aime24.parquet` & `test/aime25.parquet` (byte-identical). |

---

## Lineage of `aaabiao/dapo_filter` and `Jiawei415/DPAO_filter`

The `dapo_filter` splits rely on offline rollout filtering and cannot be rebuilt by text preprocessing alone:

1. **Base pool (`BytedTsinghua-SIA/DAPO-Math-17k`)**: Contains `17,917` UUIDs (`17,398` unique prompts) repeated `100` times (`1,791,700` rows) with the `Answer: $Answer` wrapper.
2. **Solve-rate filtering (`aaabiao/dapo_filter`, `13,044` rows)**: Curated in [SimpleTIR](https://arxiv.org/abs/2509.02479) by dropping overly easy or hard problems using initial-model rollouts. Prompts end with `\n\nLet's think step by step and output the final answer within \boxed{}.` (`data_source="dapo_filter"`). It retains `12,691` unique prompts plus `353` duplicate-prompt rows.
3. **Prompt deduplication (`Jiawei415/DPAO_filter`, `12,691` rows)**: Used in [OTB](https://arxiv.org/abs/2602.07078) (`docs/algo/otb.md`). Applies first-occurrence `prompt` deduplication to `aaabiao/dapo_filter`, removing the `353` duplicate rows while keeping IDs, answers, and order unchanged.

---

## Zero-Edit Usage in `verl`

Pass `reward.preset=math_dapo` so `data_source="dapo_filter"` routes directly to `math_dapo.compute_score` without editing the Parquet file. Built-in validation `data_source` tags (such as `aime*`) continue using their native scorers:

```bash
hf download Jiawei415/DPAO_filter train/dapo_filter.parquet \
    --repo-type dataset \
    --revision d4bb0f1f83c32cfa06424eee48bf0e4b90990ebd \
    --local-dir ~/data/dapo_filter

echo "47a9806fdb10be56336651384f0c1a7d2c7de6be2883b1b64a7d559bf6f9e39c  $HOME/data/dapo_filter/train/dapo_filter.parquet" | sha256sum -c -

python3 -m verl.trainer.main_ppo \
    data.train_files=~/data/dapo_filter/train/dapo_filter.parquet \
    reward.preset=math_dapo \
    ...
```

For multi-turn tool-integrated reasoning (`code_interpreter`), see `examples/data_preprocess/dapo_multiturn_w_tool.py`.

## Validation Separation & Licensing Notes

- **Keep training and validation separate**: Do **not** use `test/aime24.parquet` or `test/aime25.parquet` from `Jiawei415/DPAO_filter`. Both files are byte-identical (`3fc9f2a8...`) and contain AIME 2024. Build AIME validation splits via [AIME Variants](aime_variants.md) (`examples/data_preprocess/aime.py`).
- **Licensing**: `BytedTsinghua-SIA/DAPO-Math-17k` declares `apache-2.0`. `aaabiao/dapo_filter` and `Jiawei415/DPAO_filter` do not declare a license; check each dataset's terms before redistribution.
