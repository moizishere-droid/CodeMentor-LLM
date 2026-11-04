# CodeMentor project review

The reviewed code improvements are applied directly to C:/Users/DELL/Desktop/codementor-llm. No push, deployment, training, model merge or weight upload was performed. Publication remains the user's next step, using Publishing_commands.md or docs/24_deployment.md. The full explanation and reference-style 15-page guide are deferred until publication is confirmed, as requested.

## Review scope

The initial inventory covered 165 project-owned files and artifacts. The current inventory contains 160 entries after replacing obsolete implementations/reports and adding verification and deployment files. Dependency environments, Git object stores and generated Python caches were excluded from source review. Private .env and account database contents were deliberately not read. Existing images were inventoried, not visually redesigned. PDFs and Word report text were extracted during the initial review. The separate 15-page loan-risk reference was read for the later guide.

All saved JSONL files were parsed. The primary dataset has 20,022 examples; the cleaned dataset has 19,024; saved splits contain 15,219 training, 1,902 validation and 1,903 test examples. There are no duplicate prompts within or across those three saved splits. The preference file contains 200 string-valued pairs. These checks do not establish semantic deduplication, dataset correctness or benchmark non-contamination.

The completed training remains SFT on 5,000 examples for three epochs and DPO on 200 pairs for one epoch. The user confirmed that Colab T4 memory and runtime constraints limited the workload. No claim is made that these settings are optimal.

## Improvements applied

| Area | Change and reason |
|---|---|
| Notebook workflow | Candidate implementations were tested in the executable improvement notebook before export. Fourteen phase notebooks were updated to current implementations or current-source checks. Fifty-four function/class definitions match their source equivalents. |
| Data cleaning | Whitespace and non-text records are filtered; empty datasets retain their schema and return a zero retention rate; filtering avoids mutating the caller's data. |
| Preference generation | The builder extracts response strings rather than storing result dictionaries, restores adapter state on failure, and requires a reviewer to rank candidates instead of assuming the SFT answer is better. |
| DPO setup | Quantized preparation is explicit. The trainable policy starts from SFT, with a separate frozen SFT reference adapter. Chat-format pairs now match the SFT system/user/assistant roles. Only the policy is exported. This corrected GPU setup has not been trained. |
| SFT setup | Seeded selection caps the workload at 5,000 training and 500 validation examples. Training remains three epochs. The sample-selection change applies only to a future run. |
| T4 precision | Training chooses BF16 only on a GPU that reports support; otherwise it selects FP16. |
| Evaluation | Greedy generation, seeded selection, a test-content hash, saved predictions/references, sample-count validation and a project-relative output directory make future comparisons easier to inspect. No fresh scores were produced. |
| Model merge | The export loads an unquantized base and uses safe merging. Quantization is applied at inference time. This requires sufficient memory and was not executed with real weights. |
| API | Blank prompts are rejected. The incomplete local-model API branch and loader were removed; the live API uses Modal. Framework configuration was updated to current Pydantic/SQLAlchemy forms. |
| Streaming | Interrupted or empty upstream streams cannot be recorded as successful completions. Upstream connections close after HTTP errors too. |
| Modal endpoint | Invalid, blank and oversized prompts are rejected before GPU invocation. The existing token budget remains bounded. |
| Deployment | The frontend container port matches Compose. Docker copies only app files and excludes local databases/secrets. The Space startup polls API readiness, supervises both processes and uses Unix line endings. |
| Source agreement | scripts/sync_space.py copies public canonical API/UI source into the required deployment package; --check and tests detect drift and stale API modules. This is a packaging copy of one implementation. |
| Repository setup | A real combined-app submodule configuration, lightweight test requirements, a CI workflow and consistent line-ending rules were added. Local tooling and virtual environments are ignored. |
| Documentation | Current model identity, architecture, limits and source paths replace conflicting descriptions. Similarity scores are not called correctness percentages or statistically significant improvements. Primary dataset attribution was corrected. |
| Superseded files | The incomplete API model loaders, conflicting YAML configuration, old project reports and their preview images were removed. The current implementations replaced their notebook versions rather than being retained beside them. Historical numerical experiment results remain evidence. |

## Verification evidence

- 85 tests passed in the notebook's staged project before export, including API/account boundaries, database migration, user-private history, frontend interactions, data preparation and streaming failures.
- The exported 54 candidate files match the verified notebook source exactly.
- Fifty-four phase-notebook function/class definitions match source.
- All 46 current Python files compile.
- Canonical API/UI source matches the Hugging Face package.
- Linux startup shell syntax passes, and a regression test enforces Unix line endings.
- Parent and combined-repository whitespace checks pass.
- One third-party Starlette/httpx deprecation warning remains in the local test environment.

These are CPU/software checks. The training-setup tests use recording doubles; they do not demonstrate that training fits on T4, converges or improves model quality. No CUDA run, new benchmark, Docker image build, live browser session or live inference request was performed. Docker engine access was denied in this environment. GitHub Actions will run only after the user pushes.

## Model results and remaining limits

The saved three-way 50-example evaluation records ROUGE-L of 0.1807 / 0.2004 / 0.2077 and BERTScore F1 of 0.8385 / 0.8504 / 0.8491 for base / SFT / DPO. DPO leads on the listed ROUGE-L; SFT leads on BERTScore. These historical scores were not recomputed using the corrected evaluator. They measure text similarity, not execution correctness, and do not establish statistical significance.

The original 200 preference labels were assigned by model identity, without independent ranking. They remain experimental evidence; code fixes have not relabelled them or changed existing weights. A future quality improvement needs reviewed pairs, a GPU run and a controlled evaluation with coding-task tests. More epochs alone do not guarantee improvement.

The demo has no demonstrated load/rate-limit test, password-recovery service or verified durable Space database. Its public Modal endpoint can be called independently of the web app's account layer. These remain deployment/product limits, so the documentation now describes the project as a demonstration rather than making an unqualified production-grade claim.

## Required user publication steps

The old remote address contains a GitHub token. Revoke it and use the clean URL command in the publication instructions. Git settings were protected during this review, so the remote address could not be changed here.

The repository already tracks backend/codementor.db and local .hf-tools files; the combined repository tracks generated Python cache files. The provided commands remove those paths from future commits without deleting local files. Previously published history may still contain them; this review did not rewrite Git history or inspect private account data.

Run the ordered preparation/tests, Modal deployment, Hugging Face commit/push and parent GitHub commit/push commands. Push the combined repository before its parent submodule reference. Then check real streamed inference, account history, GitHub Actions and persistence. No model-weight upload is needed for these code changes.

## Technical sources checked

- TRL 0.15.2 DPO multiple-adapter reference setup: https://huggingface.co/docs/trl/v0.15.2/dpo_trainer
- PEFT 0.14 quantized preparation: https://huggingface.co/docs/peft/v0.14.0/developer_guides/quantization
- Primary CodeAlpaca dataset card: https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k
- Modal deployment and setup commands: https://modal.com/docs/cli/latest/deploy and https://modal.com/docs/cli/latest/setup
