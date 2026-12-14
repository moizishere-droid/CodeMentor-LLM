# Phase 15 · DPO training design

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** DPO training and functional evaluation completed; selected for portfolio deployment.

## 1. Objective and tools

Optimize preferences from the SFT policy with frozen SFT reference; avoid model identity labels.

Start from the selected SFT adapter; use a frozen copy as the explicit reference policy. Prepare the quantized base for k-bit training and use trainable policy adapter with separate reference adapter. Prefer validated contrastive examples. Optimize DPO preference loss with beta controlling deviation from reference. Start with one epoch; extend to two only if validation supports it. GPU memory preflight and actual metrics pending. Publish only a candidate after validation.

## 2. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Training pairs | 133 |
| Validation pairs | 33 |
| Microbatch / accumulation | 1 / 8 |
| Maximum sequence / prompt length | 2048 / 1024 |
| Initial epochs | 1 planned; extend only if supported |
| Beta | 0.1 existing config; subject to verified preference data |
| Learning rate | 5e-5 existing config |
| Reference | Frozen SFT adapter |
| Policy | Trainable SFT adapter |
| GPU preflight | Passed; 5.20 GiB reserved of 22.08 GiB |

## 3. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Frozen SFT reference | DPO constrains policy relative to starting SFT distribution; avoids adapter-disabled base as reference. |
| Start one epoch | Conservative on unknown pair quality; increase only with validation. |
| GPU preflight before full training | DPO memory depends on chosen/rejected sequences plus reference computation. |

## 4. Run procedure

The local JSONL must exactly match the completed preference audit. Seed 42 creates a disjoint prompt-level 80/20 split. The remote trainer loads the pinned base revision and checkpoint-1904 from the existing Modal Volume, with a trainable default adapter and frozen reference adapter. QLoRA NF4/BF16, TRL 0.15.2, beta 0.1, learning rate 5e-5, cosine schedule and gradient checkpointing. Preflight runs one actual optimizer update using the eight longest training pairs and evaluates four longest validation pairs. The full experiment requires a matching successful preflight. Only the policy adapter is saved; no automatic publication.

```powershell
.\.venv\Scripts\python.exe -m modal run backend/src/train_dpo.py --preflight
```

After successful preflight, use `--no-preflight` for one epoch. Local syntax checks, CLI help, dataset split and four training contract tests passed. DPO preflight completed successfully on 14 December 2026.

## 5. GPU preflight results

| Measure | Actual |
| --- | ---: |
| GPU capacity | 22.08 GiB |
| Peak allocated | 5.04 GiB |
| Peak reserved | 5.20 GiB |
| Max train / validation length | 285 / 289 tokens |
| Optimizer updates | 1 |
| Train runtime | 6.82 s |
| Validation runtime | 1.66 s |
| Train loss | 0.693147 |
| Validation loss | 0.693147 |
| Reward margin | 0.0 |

Identical initial policy and reference naturally yield DPO loss ln(2). The one-step warmup preflight does not establish preference learning; verify actual loss, margins, and functional correctness after full training.

## 6. Full training results

| Measure | Actual |
| --- | ---: |
| Configured epochs / reported epoch | 1 / 0.9624 |
| Optimizer updates | 16 |
| Train duration | 99.2 s |
| Train loss | 0.4080 |
| Validation loss | 0.2327 |
| Validation preference accuracy | 32/33 (96.97%) |
| Chosen / rejected reward | 1.0746 / -0.5256 |
| Reward margin | 1.6002 |
| Peak allocated / reserved | 5.10 / 5.35 GiB |

The run ended at the reported epoch 0.9624 (16 updates with accumulation eight). Preference learning is evident, but the 33-pair validation set shares synthetic task families with training. Preference accuracy is not functional correctness. Final adapter saved at `/experiments/dpo-1b5c1116d9cb/train/final-adapter`; no production publication.

## 7. Saved outputs

`backend/src/train_dpo.py`, `data/results/dpo_preflight.json` (complete), `data/results/dpo_training_results.json` (complete).
