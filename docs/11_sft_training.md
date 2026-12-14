# Phase 11 · SFT

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** Training and checkpoint comparison complete; epoch 2 is the strongest evaluated SFT checkpoint.

## 1. Objective and tools

Train the original base using assistant-only labels and genuine EOT supervision.

The current trainer starts from the pinned original Llama base. Assistant-only cross-entropy supervises answer tokens and actual EOT, masks the prompt and masks pad positions by attention/position rather than token identity. The collator audit found 24/24 genuine EOTs masked by the tested previous collator. This is the technical reason for correcting training. Use the quality-checked split and up to three epochs; retain checkpoint every epoch. GPU preflight is required before full training. Current outcome: batch four OOM; batch two, accumulation eight, passed the preflight at 12.16 GiB peak reserved with all 15,219 assistant EOTs supervised. Full three-epoch training completed successfully. No final model has yet been selected.

Evidence: `docs/11_sft_training.md`, `data/results/generation_diagnostics.json`.

## 2. Training architecture and configuration
Use Llama 3.2 3B Instruct, QLoRA NF4 double quantization, BF16 compute, LoRA rank 16/alpha 32/dropout 0.05 with q/k/v/o projections. Supervise assistant completion and genuine EOT, mask system/user prompt and padding by position. Re-render via pinned chat template. Use gradient checkpointing, paged AdamW, learning rate 2e-4, cosine scheduler, 5% warmup and seed 42. Select checkpoint with validation and functional evidence. Use 3 epochs initially, keep checkpoints per epoch in Modal Volume.

## 3. Run training
Start full training after verified preflight:

```powershell
& .\.venv\Scripts\python.exe -m modal run backend/src/train_sft.py --no-preflight --batch-size 2 --epochs 3
```

Use --resume with the same batch size and data hash if interrupted after checkpoint. Full training uses dynamic padding. No production weights uploaded or deployed. Local parsing, label-preservation contract, split audit and CLI checks passed. Functional evaluation must justify DPO. Evidence: `backend/src/train_sft.py`; `data/results/sft_preflight.json` and `data/results/sft_training_results.json` contain the measured results.

## 4. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Train examples | 15,219 |
| Validation examples | 1,902 |
| Epochs | 3 completed (reported epoch 2.9976) |
| Learning rate | 2e-4 |
| Batch / accumulation | 2 / 8 |
| Effective batch | 16 |
| Precision | BF16 |
| Scheduler / warmup | cosine / 5% |
| Optimizer | paged_adamw_32bit |
| Sequence ceiling | 2,048 |
| Optimizer updates | 2,853 |
| Average training loss | 0.4954 |
| Training duration | 10,370.99 s (2 h 52 m 51 s) |
| Training samples / second | 4.402 |
| Peak reserved / allocated GPU memory | 8.66 / 7.93 GiB |
| Best validation loss | 0.5491 (epoch 2) |
| Functional metrics (epoch 2) | 23/50 HumanEval (46%); 10/10 debugging; 0/60 token caps |

## 5. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Assistant-only cross-entropy | Learn answer generation, not user prompt copying; label mask -100 for prefix/padding. |
| EOT supervision | 24/24 genuine EOT labels were masked in diagnosis; preserve real final token. |
| Three epochs with checkpoints | Evaluate each epoch; more epochs may overfit and are not automatically better. |
| LR 2e-4, cosine, 5% warmup | Practical LoRA starting point; not a hyperparameter search result. |

## 6. Saved outputs

`backend/src/train_sft.py`, `data/results/sft_preflight.json`, `data/results/sft_training_results.json`.
