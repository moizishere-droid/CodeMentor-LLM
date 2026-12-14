# Phase 12 · Checkpoint and experiment tracking

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** Training and checkpoint comparison complete; epoch 2 is selected for preference-data experiments, not production.

## 1. Objective and tools

Record training configuration and checkpoints; select using validation and functional evidence.

Record base revision, dataset SHA-256, split/eligible counts, GPU, microbatch, gradient accumulation, sequence ceiling, EOT labels, peak allocated/reserved memory and training/evaluation loss. Use a separate Modal Volume for experimental checkpoints and commit each epoch. Check functional termination and correctness before preferring the lowest-loss checkpoint. Resume from verified checkpoints. Current code does not publish production weights; preflight results are saved in sft_preflight.json; the complete training output is saved in sft_training_results.json. The top-level evaluation object is empty because full-run epoch evaluations are recorded in log_history.

## 2. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Preflight steps | 2 |
| Preflight train loss | 0.5966 |
| Preflight eval loss | 0.3198 |
| Scope | Stress sample, not full training metrics |
| Save/eval | Each full-training epoch |
| Best validation checkpoint | Epoch 2, checkpoint-1904 (0.5491) |
| Final validation loss | 0.5655 |
| Full run average training loss | 0.4954 |
| Functional selection | Epoch 2: 46% vs epoch 3: 44%; debug 10/10 vs 9/10 |

## 3. Epoch validation results

| Epoch | Optimizer step | Validation loss |
| ---: | ---: | ---: |
| 1 | 952 | 0.5526 |
| 2 | 1,904 | 0.5491 |
| 3 | 2,853 | 0.5655 |

Validation loss improved from epoch 1 to epoch 2, then rose by 0.0164 at epoch 3. This is a possible early overfitting signal, not proof; checkpoint-1904 also outperformed checkpoint-2853 on the common functional tests. It remains below prompt-only (58%), so production model selection is not final.

## 4. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Record dataset hash and revision | Ensure resume checkpoints match training data and base. |
| Track validation and functional correctness | Preflight loss 0.3198 is only a stress sample; lowest validation loss need not maximize Pass@1. |
| Checkpoint each epoch | Observe training progress and preserve ability to resume. |

## 5. Saved outputs

`data/results/sft_preflight.json`, `data/results/sft_training_results.json`.
