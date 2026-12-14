# Phase 08 · Train / Val / Test Split & Dataset Versioning

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** Saved train/validation/test splits unchanged; eligibility and exact overlap reverified.

## 1. Objective and tools

Freeze training, validation and test splits for reproducibility.

## 2. Split Strategy
- Train : 80%
- Val   : 10%
- Test  : 10%
- Seed  : 42 (fixed for reproducibility)

## 3. Split Results
- Train      : 15,219 samples (80%)
- Validation :  1,902 samples (10%)
- Test       :  1,903 samples (10%)
- Total      : 19,024 samples

## 4. Split Method
- Step 1: Split full dataset into 80% train and 20% temp
- Step 2: Split 20% temp into 10% val and 10% test
- Used HuggingFace train_test_split() with seed=42

## 5. Dataset Storage
- HuggingFace Hub: Abdulmoiz123/codementor-llm-splits
- Locally: data/processed/

## 6. Key Decisions
- Fixed seed 42 for reproducibility
- Random splitting was used; having one text column does not rule out topic-aware splitting. The local review found no repeated prompts within or across the saved splits.
- All splits pushed to HuggingFace Hub for versioning
- Test split will be used for final evaluation only

## 7. Eligibility and validation
The pinned tokenizer verified 15,219/15,219 training and 1,902/1,902 validation examples within the 2,048-token ceiling. Longest sequences are 1,193 and 714 tokens. Dataset hash, split counts and actual EOT labels are recorded in data/results/sft_preflight.json.

## 8. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Train | 15,219 (80%) |
| Validation | 1,902 (10%) |
| Test | 1,903 (10%) |
| Seed | 42 |
| Eligible train/validation | 15,219 / 1,902 |
| Exact overlap | 0 |

## 9. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Fixed 80/10/10 split, seed 42 | 15,219 / 1,902 / 1,903; prevents arbitrary changing of test set. |
| Train/validation/test separation | Train fits weights; validation selects checkpoints; hold test out. |

## 10. Saved outputs

`data/processed/train.jsonl`, `validation.jsonl`, `test.jsonl`, `data/results/dataset_audit.json`.
