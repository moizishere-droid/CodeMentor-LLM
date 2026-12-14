# Phase 06 · Data Cleaning & Quality Filtering

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** Cleaning and saved corpus unchanged; structural checks reverified.

## 1. Objective and tools

Remove unusable training records and audit retained split structure.

## 2. Goal
Clean and filter the formatted CodeAlpaca-20K dataset
to remove low quality samples before training.

## 3. Cleaning Pipeline

### Step 1 — Null & Empty Check
- Null values found: 0
- Empty text fields: 0
- Samples removed: 0

### Step 2 — Deduplication
- Duplicate rows found: 0
- Samples removed: 0

### Step 3 — Token Length Filter
- Min tokens: 66
- Max tokens: 1194
- Mean tokens: 136.79
- Filter range: 10 to 2048 tokens
- Samples removed: 0

### Step 4 — Low Quality Filter
- Rule: assistant response shorter than 3 words
- Low quality samples found: 998
- Samples removed: 998

## 4. Cleaning Summary
- Original samples        : 20,022
- After deduplication     : 20,022
- After token filter      : 20,022
- After quality filter    : 19,024
- Total removed           : 998
- Total remaining         : 19,024
- Retention rate          : 95.02%

## 5. Dataset Storage
- Cleaned dataset: Abdulmoiz123/codementor-llm-cleaned (HuggingFace Hub)
- Local: data/processed/
- Total samples: 19,024
- Column: text

## 6. Source File
- backend/src/data_cleaner.py

## 7. Key Decisions
- Removed samples with assistant response shorter than 3 words
- All samples within 2048 token limit — no filtering needed
- No duplicates found in CodeAlpaca-20K dataset
- 95.02% retention rate — very healthy clean dataset

## 8. Dataset audit
All 19,024 split records parse into a nonempty prompt and answer. Exact normalized prompt overlap is zero. The structural audit is recorded in data/results/dataset_audit.json. This does not certify semantic answer correctness.

## 9. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Input | 20,022 |
| Removed for short response | 998 |
| Retained | 19,024 (95.02%) |
| Exact normalized prompt duplicates | 0 in saved splits |
| Cross-split exact normalized overlap | 0 |
| Quality limitation | Structural checks, not proof of correct answers |

## 10. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Filter short answers | 998 removed by original 3-word rule; can discard concise but correct code. |
| Verify normalized prompt uniqueness | 0 overlaps among saved splits; does not prove near-duplicate or semantic independence. |

## 11. Saved outputs

`backend/src/data_cleaner.py`, `data/processed/cleaned_dataset.jsonl`, `data/results/dataset_audit.json`.
