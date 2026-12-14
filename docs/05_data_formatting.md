# Phase 05 · Chat formatting

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** Saved text dataset unchanged; SFT tokenization and supervision corrected in phase 11.

## 1. Objective and tools

Format instructions and outputs as chat messages; distinguish saved data from SFT tokenization.

Original formatter combines instruction and optional input in the user message, uses the standard coding system prompt, and stores the official Llama chat template in a single `text` column.

```text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>
{system_prompt}<|eot_id|>
<|start_header_id|>user<|end_header_id|>
{instruction + optional input}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
{output}<|eot_id|>
```

The formatted JSONL remains unchanged. Parse system/user/assistant roles from saved formatted records. Re-render with the pinned base tokenizer and common coding system prompt. Verify that inference prefix is an exact prefix of the full training sequence. Supervise assistant completion including final `<|eot_id|>` and mask system/user prefix. Do not silently truncate the target. Exclude sequences over 2,048 tokens and record eligible counts. The same tokenizer chat template is used in inference.

Evidence: `backend/src/data_formatter.py`, `backend/src/train_sft.py`.

## 2. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Formatted dataset | 20,022 records |
| Text schema | One text column |
| Template roles | system, user, assistant |
| SFT sequence ceiling | 2,048 tokens |
| Actual train maximum | 1,193 tokens from preflight |
| Assistant EOT | 15,219 supervised labels |

## 3. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Use official chat template | Align roles with pretrained instruction format; include optional input in user message. |
| Preserve assistant EOT and mask actual padding | Token ID 128009 is shared, so mask by position; all 15,219 train EOT labels retained. |
| No silent target truncation | Reject overlength sequences; 15,219/15,219 train examples eligible. |

## 4. Saved outputs

`backend/src/data_formatter.py`, `data/processed/formatted_dataset.jsonl`, `backend/src/train_sft.py`.
