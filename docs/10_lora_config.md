# Phase 10 · LoRA configuration

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** LoRA architecture unchanged; no rank sweep.

## 1. Objective and tools

Keep LoRA architecture fixed to isolate the effect of corrected loss labels.

Rank 16, alpha 32 (scale two), dropout 0.05, no bias, attention q/k/v/o projections. Frozen quantized base plus trainable low-rank adapter reduces memory demand. Keep the rank and projection choice fixed initially to isolate the corrected label objective. Compare model outputs before choosing larger rank. Architecture and configuration: `backend/src/train_sft.py`.

## 2. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Rank | 16 |
| Alpha | 32 |
| Alpha/rank | 2 |
| Dropout | 0.05 |
| Target projections | q_proj, k_proj, v_proj, o_proj |
| Bias | none |
| Task | CAUSAL_LM |

## 3. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Rank 16; alpha 32 | Scale 2; fixed capacity lets us attribute change to loss objective rather than rank sweep. |
| q/k/v/o attention projections | Adapt attention routing and information extraction with small trainable matrices. |
| Frozen base, dropout .05 | Lower optimizer memory; regularization, not proof of optimal hyperparameters. |

## 4. Saved outputs

`backend/src/train_sft.py`, `backend/src/config.py`.
