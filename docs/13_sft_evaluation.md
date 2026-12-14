# Phase 13 · SFT evaluation

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** Checkpoint evaluation complete; epoch 2 is best evaluated SFT, but prompt-only remains the HumanEval leader.

## 1. Objective and tools

Diagnose stopping behavior and evaluate SFT against the strongest baseline.

## 2. Evaluation methodology
Measure Pass@1 with functional tests, output-token saturation, actual stopping and debugging accuracy. Use separate selection questions and a common comparison set.

## 3. Generation and loss-label analysis
The audit found EOS, EOT and pad all used ID 128009. The tested causal LM collator masked all 24 real EOTs across eight formatted examples. Ten separate seed-73 HumanEval development tasks excluded the original 50. All 140 adapted development responses reached their respective caps.

| Configuration | SFT (diagnostic checkpoint) | DPO (diagnostic checkpoint) |
|---|---:|---:|
| Native 512 | 4/10 | 2/10 |
| Explicit stop 512 | 4/10 | 2/10 |
| Optimized 512 | 5/10 | 2/10 |
| Optimized 1,024 | 4/10 | 5/10 |
| Optimized 2,048 | 4/10 | 3/10 |
| Optimized penalty 1.1, 512 | 2/10 | 3/10 |
| Optimized penalty 1.1, 1,024 | 2/10 | 3/10 |

Base with optimized prompt scored 8/10, zero caps. Selected SFT on the original questions scored 12/50 (24%), 8/10 debug. Selected DPO scored 10/50 (20%), 6/10 debug. All 120 confirmation answers hit the cap. Thus decoding changes do not provide a sufficient fix. The collator defect is reproducible; it cannot alone explain all correctness regressions. Correct SFT labels and evaluate again.

Evidence: `data/results/generation_diagnostics.json`, `backend/src/evaluate.py`. Current reference benchmark and diagnostics stay because they are necessary to reproduce the decision and pinned base revision.

## 4. Checkpoint evaluation
Evaluate the selected SFT checkpoint against the prompt-only baseline, report the actual scores and compare on fresh held-out tasks. Training and checkpoint comparison are complete. Epoch 2 (checkpoint-1904) achieved both the lowest validation loss and the best functional result among the two evaluated SFT checkpoints.

The checkpoint comparison reads the saved Modal Volume adapters directly, using the same 50 HumanEval and 10 debugging tasks, optimized system prompt, greedy decoding and 512-token cap. Compare checkpoint-1904 and checkpoint-2853 against prompt-only. This is a repeated benchmark comparison, not an independent holdout; a fresh test is required before deployment.

```powershell
.\.venv\Scripts\python.exe -m modal run backend/src/evaluate.py::sft_checkpoints
```

The initial checkpoint evaluation stopped during remote module import: Modal places the uploaded module at `/root/evaluate.py`, which has only two parent directories; unconditional `parents[2]` raised `IndexError: 2`. Resolve the repository root with a depth check, using the module directory inside the container. No responses were saved and no model weights were changed. Local syntax/CLI checks passed; The resumed remote evaluation completed successfully.

Use `--resume` if the evaluation was interrupted. Results are saved incrementally to `data/results/sft_evaluation_results.json`; no weight upload or retraining is required.

## 5. Completed functional comparison

| Approach | HumanEval pass | Debug pass | Token caps |
| --- | ---: | ---: | ---: |
| Base | 27/50 (54%) | 10/10 | 1/60 |
| Prompt-only | 29/50 (58%) | 9/10 | 1/60 |
| Diagnostic SFT | 16/50 (32%) | 10/10 | 60/60 |
| SFT checkpoint-1904 | 23/50 (46%) | 10/10 | 0/60 |
| SFT checkpoint-2853 | 22/50 (44%) | 9/10 | 0/60 |

Both new checkpoints were generated and graded on 50 HumanEval and 10 debugging tasks, using the optimized prompt and 512-token cap. Median HumanEval output lengths were 104 and 110 tokens respectively; median debug length was 29 tokens for both. The new comparison confirms termination improvement on this sample, but the prompt-only baseline remains 12 percentage points ahead of epoch 2 on HumanEval. Compared to diagnostic SFT, the 14-point increase is a pipeline comparison (training and prompt/decoding differ), not an isolated training effect.

Select checkpoint-1904 for further preference-data experiments. Do not deploy it as a superior coding model; DPO must demonstrate benefit against prompt-only on a fair comparison and fresh held-out tasks. The benchmark has been used repeatedly, so it is not a fresh final test.

## 6. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Prompt-only | 29/50 (58%); 9/10 debug |
| SFT diagnostic baseline | 16/50 (32%); 10/10 debug |
| Genuine EOT labels masked | 24/24 across 8 examples |
| Adapted dev generations at cap | 140/140 |
| SFT selected decode confirmation | 12/50 (24%); 8/10 debug |
| Full SFT candidate (epoch 2) | 23/50 (46%); 10/10 debug; 0/60 token caps |
| Epoch 2 validation loss | 0.5491 |
| Epoch 3 validation loss | 0.5655 |

## 7. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Compare explicit stops and decoding budgets | All 140 adapted development answers saturated limits; longer output alone did not fix quality. |
| Separate development and confirmation tasks | Ten seed-73 development tasks separate from original 50; prevents selecting decoding on same benchmark. |
| Use fresh tasks for final selection | Original 50 are useful for comparison but repeatedly inspected. |

## 8. Saved outputs

`backend/src/evaluate.py`, `data/results/generation_diagnostics.json`, `data/results/sft_evaluation_results.json`.
