# Phase 04 · Dataset Collection & Sourcing

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** Dataset sourcing unchanged.

## 1. Objective and tools

Source and retain the original coding corpus and backup.

## 2. Datasets Collected

### Primary Dataset
- Name: CodeAlpaca-20K
- Source: sahil2801/CodeAlpaca-20k
- Size: 20,022 samples
- Columns: instruction, input, output
- License: CC BY 4.0, as listed on the primary dataset card
- Format: Alpaca

### Backup Dataset
- Name: Python Code Instructions 18K
- Source: iamtarun/python_code_instructions_18k_alpaca
- Size: 18,612 samples
- Columns: instruction, input, output, prompt
- License: not verified from the backup dataset card; do not assume Apache 2.0
- Format: Alpaca

## 3. Combined Stats
- Both datasets in Alpaca format
- Both compatible with Llama-3 chat template

## 4. Sample Example — Primary Dataset
- Instruction: Create an array of length 5 which contains all even numbers between 1 and 10
- Input: (empty)
- Output: arr = [2, 4, 6, 8, 10]

## 5. Sample Example — Backup Dataset
- Instruction: Create a function to calculate the sum of a sequence
- Input: [1, 2, 3, 4, 5]
- Output: Python function code

## 6. Storage
- Primary raw dataset: Abdulmoiz123/codementor-llm-raw-primary (HuggingFace Hub)
- Backup raw dataset: Abdulmoiz123/codementor-llm-raw-backup (HuggingFace Hub)
- Local: data/raw/ (pulled from HF Hub when needed)

## 7. Dataset Decision
- Primary dataset CodeAlpaca-20K will be used for SFT training
- Backup dataset will be used if more data is needed (not in this project right now)
- The primary dataset card lists CC BY 4.0; verify the backup license before using it.

## 8. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Primary CodeAlpaca | 20,022 rows; Alpaca format |
| Backup Python instructions | 18,612 rows; not used in SFT |
| Training corpus | Primary only |
| Primary license | CC BY 4.0 |

## 9. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Primary Alpaca source | 20,022 instruction/input/output rows suitable for coding Q&A. |
| Do not combine backup arbitrarily | Backup license and additional quality must be verified; no corpus change. |

## 10. Saved outputs

`data/raw/codealapaca_20k_raw.jsonl`, `backup source on Hugging Face (unused; local copy removed)`.

The backup corpus was never used in the final fine-tuning dataset. Its unused local copy was removed during repository cleanup. The primary raw corpus and every final processed split remain intact.
