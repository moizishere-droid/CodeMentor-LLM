# Phase 09 · Quantization and GPU memory

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** Quantization approach unchanged; GPU batch and memory feasibility updated.

## 1. Objective and tools

Measure GPU capacity for NF4 QLoRA and choose safe training configuration.

Use NF4 four-bit weights, double quantization and BF16 compute on A10G. QLoRA reduces base-weight storage; actual training memory additionally includes activations, gradients and optimizer state. The first worst-case preflight (four examples × 2,048 tokens) failed in backward. The successful memory configuration with microbatch two, accumulation eight, gradient checkpointing and expandable allocator segments passed at 12.16 GiB reserved and 10.97 GiB allocated. Peak memory and successful optimizer updates are acceptance evidence, not inference VRAM.

## 2. Measured A10G capacity
Batch four and gradient accumulation four (effective batch 16) failed in backward on 13 December. GPU capacity was 22.08 GiB, 2.80 GiB free, requested allocation 3.91 GiB; PyTorch reported 14.27 GiB allocated and 4.70 GiB reserved but unallocated. Reduce microbatch to two with gradient accumulation eight, enable expandable allocator segments and preserve effective batch 16. If needed, use microbatch one and accumulation 16. Two real optimizer updates and validation at worst-case 2,048-token padded length establish capacity. The batch-two preflight completed on 13 December at 19:48 PKT. Peak reserved 12.15625 GiB, allocated 10.9737 GiB, total 22.0793 GiB; two optimizer updates and validation completed. All 15,219 train and 1,902 validation rows are eligible, longest sequences 1,193 and 714 tokens. All train assistant EOT labels were preserved. The preflight train loss 0.5966 and evaluation loss 0.3198 are a small stress sample, not final metrics. Full training subsequently completed at this configuration: peak reserved 8.66 GiB, peak allocated 7.93 GiB, capacity 22.08 GiB.

```powershell
& .\.venv\Scripts\python.exe -m modal run backend/src/train_sft.py --preflight --batch-size 2
```

## 3. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Nominal GPU | A10G 24 GB |
| Actual total | 22.08 GiB |
| Microbatch 4 | OOM in backward |
| Microbatch 2 | Passed |
| Gradient accumulation | 8 |
| Effective batch | 16 |
| Peak allocated / reserved | 10.97 / 12.16 GiB |
| Optimizer updates | 2 plus validation |

## 4. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| NF4 and double quantization | Reduce frozen base storage; activations still consume GPU memory. |
| 2 × 8 rather than 4 × 4 | Preserve batch 16; 4 failed in backward, 2 passed with 12.16 GiB reserved. |
| Dynamic padding | Preflight intentionally stresses 2,048 tokens, actual max train length 1,193. |

## 5. Saved outputs

`backend/src/train_sft.py`, `data/results/sft_preflight.json`.
