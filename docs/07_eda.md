# Phase 07 · Current data exploration

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** EDA recomputed using the unchanged cleaned corpus.

## 1. Objective and tools

Examine the existing data distribution without changing the corpus.

The saved splits contain 15,219 training, 1,902 validation and 1,903 test examples. All rows parsed with nonempty prompt and answer. All 15,219 training texts end in a genuine EOT marker. The longest raw formatted training string measured 4,303 characters. Character count is not a token count. The completed tokenizer audit retained all 15,219 train and 1,902 validation examples; longest tokens were 1,193 and 714. All train assistant EOT labels are supervised. See `data/results/dataset_audit.json` for recomputed structural evidence.

## 2. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Clean records | 19024 |
| Response words minimum | 3 |
| Response words maximum | 479 |
| Response words mean | 27.72 |
| Response words median | 18.0 |
| write_code | 11,461 (60.24%) |
| other | 6,303 (33.13%) |
| explain | 926 (4.87%) |
| debug | 270 (1.42%) |
| optimize | 64 (0.34%) |
| Maximum encoded train length | 1,193 tokens |
| Maximum encoded validation length | 714 tokens |

## 3. Top 20 instruction keywords

Recomputed from the same cleaned dataset using the original notebook tokenization and stop-word rules. Keyword counts measure mentions, not exclusive language categories.

| Rank | Keyword | Count |
| ---: | --- | ---: |
| 1 | input | 10,576 |
| 2 | create | 5,058 |
| 3 | write | 4,881 |
| 4 | code | 3,327 |
| 5 | string | 3,291 |
| 6 | function | 3,136 |
| 7 | list | 3,123 |
| 8 | array | 3,065 |
| 9 | python | 2,612 |
| 10 | numbers | 2,413 |
| 11 | name | 2,353 |
| 12 | number | 2,250 |
| 13 | all | 2,114 |
| 14 | following | 2,101 |
| 15 | two | 1,975 |
| 16 | program | 1,833 |
| 17 | table | 1,591 |
| 18 | query | 1,577 |
| 19 | javascript | 1,540 |
| 20 | find | 1,496 |

## 4. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Retain unchanged corpus | 19,024 cleaned rows; original topic rules reproduce 60.24% writing and 1.42% debugging. |
| Include debugging evaluation and reviewed preferences | Only 270 debug-tagged instructions; heuristic labels are not ground truth. |

## 5. Saved outputs

`data/processed/cleaned_dataset.jsonl`, `data/results/dataset_audit.json`, `notebooks/07_eda_ipynb.ipynb`.
