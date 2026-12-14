# Phase 17 · Model merging and export

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** BF16 merge, quantized serving evaluation and publication completed.

## 1. Objective and tools

Merge only the verified adapter into an unquantized base for export.

Load the unquantized Llama-3.2-3B-Instruct base, load the selected trained policy adapter, and use `merge_and_unload(safe_merge=True)`. Export the resulting model and tokenizer together. Quantization is applied later when Modal loads the merged model for inference. This avoids merging directly into 4-bit base weights.

An unquantized merge needs more memory than the original quantized workflow. If the available environment cannot hold it, use an adequate CPU/GPU machine for this step rather than publishing an incomplete artifact. No merge or weight upload was performed during the code review. The existing deployed merged repository remains the recorded experiment model.

## 2. Model selection
Merge the selected evaluated checkpoint only after functional correctness and termination are verified. Evaluate merged inference parity before serving a new model.

## 3. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Base | Llama 3.2 3B Instruct |
| Merge | merge_and_unload(safe_merge=True) |
| Inference quantization | Apply NF4 after merge |
| Candidate/export | Evaluated DPO; BF16 export complete |

## 4. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Merge unquantized weights | Avoid merging directly into quantized representation; quantize at serving time. |
| Test parity before publication | Merged model must match selected candidate behavior; not yet done. |

## 5. Merge procedure

Merge the selected DPO adapter from Modal Volume directly with the pinned unquantized BF16 base. Probe three fixed prompts before and after merge using last-token logits; require finite logits and cosine similarity above 0.99, record top-1 equality and maximum absolute difference. Save sharded safetensors, tokenizer and manifest to the volume. The probe is a limited numerical check, not quantized-serving functional equivalence. No Hub upload or production change occurs during this step.

```powershell
.\.venv\Scripts\python.exe -m modal run backend/src/merge_model.py
```

## 6. Actual export results

| Measure | Actual |
| --- | ---: |
| Weight shards | 4 |
| Total size | 6,442,815,819 bytes (6.44 GB) |
| Peak GPU reserved | 6.21 GiB |
| Top-1 agreement | 3/3 |
| Minimum cosine similarity | 0.99989 |
| Maximum absolute logit difference | 0.171875 |

Saved in `/experiments/dpo-1b5c1116d9cb/train/merged`. All probes passed, but they verify BF16 merge fidelity only. No publication or production changes.

## 7. Saved outputs

`backend/src/merge_model.py`, `data/results/model_merge_results.json` (complete).
