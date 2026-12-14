# Phase 19 · Modal deployment

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** Existing endpoint redeployed with pinned new model; 10/10 live debugging tests passed.

## 1. Objective and tools

Deploy the model-serving layer independently on Modal.

`backend/src/modal_app.py` defines the codementor-llm app, an A10G GPU class, model initialization, synchronous generation and streamed generation. The endpoint validates the prompt before invoking the GPU. Generation uses the existing merged Hub model in 4-bit NF4, double quantization and BF16 computation on A10G, with greedy decoding.

The model loads once per container startup. A cold request may include startup and download time; the web health endpoint does not measure this. Modal's huggingface-secret must provide any token needed to access model assets. Deploying the code does not retrain or replace the Hub weights.

Use `modal deploy backend/src/modal_app.py` from the project root after signing into the intended Modal account. See the ordered publishing commands in 24_deployment.md. This review did not deploy or send a billable inference request.

## 2. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| GPU | A10G |
| Model precision | NF4 double quantization + BF16 |
| Lifecycle | Load once per container |
| API | Streamed and synchronous generation |
| Final weights deployed | Published and live verified |

## 3. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Model loaded once per container | Avoid repeated loading for each warm request; cold starts still possible. |
| Keep serving and training distinct | Production model remains unchanged until selected candidate passes checks. |

## 4. Saved outputs

`backend/src/modal_app.py`, `docs/24_deployment.md`.


## Publication and replacement procedure

After the merged serving verification passes the debugging target, replace the active files in the existing Hugging Face repositories (SFT, DPO, merged). Do not create parallel repos. The publisher uses one parent-revision-guarded commit per repository, removes stale model/tokenizer artifacts from the active tree, and retains Git history and license files for rollback. A remote receipt records previous and new revisions; a subsequent run resumes completed repositories instead of re-uploading them.

```powershell
.\.venv\Scripts\python.exe -m modal run backend/src/merge_model.py::publish
```

Once publication is verified, pin the merged revision in the existing Modal application and redeploy the same app and endpoint. Verify the revision and live latency after deployment. All three repository replacements completed successfully; Modal redeployed and live verified.


## Publication results

| Repository | Previous revision | New revision |
| --- | --- | --- |
| Abdulmoiz123/codementor-llm-sft | 1c5835dea22f33c95964dc83c12736d1add3b87f | 2f95a0260356f550d57fade201ac1995a70d4566 |
| Abdulmoiz123/codementor-llm-dpo | 7914abdb1ac97b29090709f33109bbb3d7031556 | 6c122c5cf75fff7a21e984c6f54540f539ca73c1 |
| Abdulmoiz123/codementor-llm-merged | fe93901e457a07d0ae25003c71568a590733bb32 | 3f98b19141b7a5492fd70e3efeb617d822160cb6 |

Old active weight files were replaced; obsolete training_args.bin files and the previous unsharded merged model.safetensors were removed from the active tree. Git history remains available for rollback. The existing Modal app now pins the exact new merged revision and uses the tested generalized prompt.

```powershell
.\.venv\Scripts\python.exe -m modal deploy backend/src/modal_app.py
```

Redeployment and live validation completed. No new Modal endpoint is required.


## Live endpoint verification (14 December 2026)

10/10 warm requests succeeded and passed the debugging functional tests. Mean full response 2.9365 s, median 2.7243 s, min 2.3511 s, max 4.3531 s; 9/10 under 4 s, 10/10 under 10 s. Mean first text 1.7981 s, median 1.7495 s. Initial request 51.5640 s (startup state not independently established). Evidence: `data/results/latency_results.json`. Space source sync passed; Space README updated locally; remote Space publication and end-to-end UI verification remain pending.

The conversation-aware endpoint must be deployed before the Space update. Existing single-question calls remain compatible; model weights and pinned revision are unchanged.
