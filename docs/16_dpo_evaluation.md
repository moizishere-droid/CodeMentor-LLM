# Phase 16 · DPO functional evaluation

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** Functional evaluation completed; DPO selected for the fine-tuning portfolio deployment.

## 1. Objective and tools

Compare all candidates on common functional tasks and select the best supported approach.

Compare DPO, SFT, Base and prompt-only with equal test tasks and inference budget. Use Pass@1, debugging accuracy, termination, syntax errors, output lengths and hosted latency. Select the strongest verified candidate. DPO is useful only if it contributes measurable improvement or a justified preference trade-off. New DPO outcomes pending.

## 2. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Base diagnostic | 27/50 (54%); 10/10 debug |
| Prompt-only diagnostic | 29/50 (58%); 9/10 debug |
| SFT epoch 2 | 23/50 (46%); 10/10 debug |
| DPO preference accuracy | 32/33 (96.97%); not Pass@1 |
| Final candidate | DPO: 48% original, 43.3% fresh; prompt-only remains stronger |

## 3. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Evaluate all four approaches | Baseline 54%, prompt-only 58%, diagnostic SFT 32%, diagnostic DPO 16%; final rankings unknown. |
| Use functional and termination metrics | Prefer correctness and complete code over text overlap. |
| Retain prompt-only if needed | Do not deploy a worse adapter merely to demonstrate fine-tuning. |

## 4. Evaluation procedure

Evaluate DPO on the original 50 HumanEval and 10 debug tasks, reusing the prior base/prompt-only/SFT scores. Separately sample 30 HumanEval tasks with seed 2026 excluding the original benchmark and diagnostic development tasks, using the pinned dataset revision. Evaluate all four approaches on the fresh subset using greedy generation, 512 tokens and isolated functional assertions. Base uses standard prompt, others optimized prompt; base weights are pinned. Fresh tasks are previously unused by this project, not proof of absence from pretraining. Save incrementally and resume on failure.

```powershell
.\.venv\Scripts\python.exe -m modal run backend/src/evaluate.py::dpo_evaluation
```

## 5. Measured results and model selection

| Model | Original HumanEval | Debug | Token caps | Fresh HumanEval | Fresh median tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 27/50 (54%) | 10/10 | 1/60 | 15/30 (50%) | 341.5 |
| Prompt-only | 29/50 (58%) | 9/10 | 1/60 | 15/30 (50%) | 216.5 |
| SFT | 23/50 (46%) | 10/10 | 0/60 | 13/30 (43.3%) | 151.5 |
| DPO | 24/50 (48%) | 10/10 | 0/60 | 13/30 (43.3%) | 136 |

On the fresh subset, base reached the generation cap 4/30 times; the other three never reached it. DPO improves one original HumanEval task over SFT in aggregate and ties on fresh accuracy, with shorter median responses. Small samples do not establish statistical superiority. Prompt-only remains the original coding leader. Select DPO as the portfolio fine-tuned model, transparently acknowledging its accuracy trade-off; not a claim of superiority over base.

## 6. Saved outputs

`data/results/baseline_results.json`, `data/results/dpo_evaluation_results.json`.
