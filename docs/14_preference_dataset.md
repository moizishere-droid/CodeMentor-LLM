# Phase 14 · Preference dataset design

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** Completed: 300 tasks, 600 responses, 166 verified pairs.

## 1. Objective and tools

Construct independently test-checked chosen/rejected preference pairs using SFT checkpoint-1904. Because CodeAlpaca does not provide trusted executable assertions for most rows, use authored synthetic Python tasks reserved exclusively for preference training; do not alter the original SFT splits or use HumanEval/debug benchmark prompts.

Construct new chosen/rejected pairs from the SFT, base and prompt-engineered responses using independent functional checks and review. Code correctness, edge cases, completeness and concise answers determine preference. Either model may win. Discard ties and ambiguous/failed pairs. Use training-only prompts and keep benchmark questions outside preference construction. Target 500–1,000 pairs only if sufficient quality can be established. A preference dataset is now the next exploratory experiment, using the selected epoch 2 SFT and prompt-only candidates.

## 2. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Target size | 500–1,000 if independently verified |
| Candidate sources | SFT epoch 2; prompt-only; authored reference fallback |
| Selection basis | Pass all withheld assertions; rejected answer fails tests or syntax/runtime |
| Reject | Tied passes, empty answers, ambiguous or unverified labels |
| Accepted new pairs | 166/300 (55.3%) |

## 3. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Model-independent chosen/rejected ranking | Prompt-only beat diagnostic adapters; identity does not imply quality. |
| Discard ties; retain verified contrast only | Chosen must pass tests and rejected must fail; reference fallback must pass independently. |
| Target 500–1,000 reviewed pairs only if available | Pair quality matters more than hitting a count; 44 pilot pairs accepted; additional diversity is needed. |

## 4. Pilot verification and execution

| Check | Result |
| --- | --- |
| Unique tasks | 100 |
| Task families | 10 |
| Authored reference assertions | All 100 passed locally |
| Selection contract | Passed: model identity does not determine label |
| Training contract tests | 4 passed |
| Remote generation | Completed: 200 candidate responses |

```powershell
.\.venv\Scripts\python.exe -m modal run backend/src/evaluate.py::preferences --samples 100
```

Use `--resume` after an interruption. The audit retains all tasks, generated responses, sandbox grades and pair provenance; the JSONL contains only prompt/chosen/rejected fields for DPO. No test-set questions are used as training data.

## 5. Completed pilot results

| Measure | Value |
| --- | ---: |
| SFT passed | 66/100 |
| Prompt-only passed | 73/100 |
| Accepted preference pairs | 44 |
| Discarded | 56 |
| Chosen from SFT | 10 |
| Chosen from prompt-only | 17 |
| Chosen from authored reference | 17 |
| Acceptance rate | 44% |

The 44 retained pairs cover six of the ten original families. A larger and more varied set is recommended before DPO. The expansion adds ten additional task families and supports 300 total tasks, keeping the original 100-task prefix exactly identical. All 300 authored oracles passed local assertions. Resume appends only new tasks and retains the completed pilot generations and grades; no SFT weight changes.

```powershell
.\.venv\Scripts\python.exe -m modal run backend/src/evaluate.py::preferences --samples 300 --resume
```

This is 200 additional prompts and 400 additional model-generated answers, not a guaranteed number of accepted pairs. Compare acceptance and coverage before determining the DPO training budget.

## 6. Completed expanded dataset

| Measure | Value |
| --- | ---: |
| SFT passed | 180/300 (60%) |
| Prompt-only passed | 191/300 (63.7%) |
| Accepted | 166 (55.3%) |
| Discarded | 134 |
| Chosen SFT | 46 |
| Chosen prompt-only | 57 |
| Chosen authored reference | 63 |
| Families represented | 16 of 20 |

The pilot was reused. The 166 unique prompt pairs exactly match the completed audit. This is a small, synthetic Python preference dataset; functional labels are stronger than identity labels but coverage remains limited. Use 133 training and 33 validation pairs with seed 42; similar template families may appear in both splits.

## 7. Saved outputs

`backend/src/data_formatter.py`, `backend/src/evaluate.py`, `data/results/preference_dataset_results.json` (complete), `data/processed/preference_pairs.jsonl` (166 pairs).
