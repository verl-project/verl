# Copyright 2026 Individual Contributor: wucong25
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Convert the local GSM8K main split to verl's prompt and reward schema."""

import json
import os
import runpy
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

extract_solution = runpy.run_path("examples/data_preprocess/gsm8k.py")["extract_solution"]

source = Path(os.environ.get("GSM8K_SOURCE", "/mnt/share/datasets/gsm8k"))
target = Path(os.environ.get("GSM8K_PARQUET", "/data/verl-sparse-hccl-run/gsm8k"))
target.mkdir(parents=True, exist_ok=True)
for split in ("train", "test"):
    filename = "test_old.jsonl" if split == "test" else "train.jsonl"
    with (source / filename).open(encoding="utf-8") as file:
        rows = []
        for index, line in enumerate(file):
            example = json.loads(line)
            question = example["question"]
            answer = example["answer"]
            rows.append(
                {
                    "data_source": "openai/gsm8k",
                    "prompt": [
                        {
                            "role": "user",
                            "content": question
                            + ' Let\'s think step by step and output the final answer after "####".',
                        }
                    ],
                    "ability": "math",
                    "reward_model": {"style": "rule", "ground_truth": extract_solution(answer)},
                    "extra_info": {"split": split, "index": index, "answer": answer, "question": question},
                }
            )
    temp = target / f".{split}.{os.getpid()}.parquet"
    final = target / f"{split}.parquet"
    pq.write_table(pa.Table.from_pylist(rows), temp)
    assert pq.read_metadata(temp).num_rows == len(rows) > 0
    temp.replace(final)
    print(f"{final}: {len(rows)} rows")
