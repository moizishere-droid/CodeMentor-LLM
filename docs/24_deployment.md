# Phase 24 · Deployment and release

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** Models published, Modal live verified; Space README commit completed, Space live formatting verified; GitHub push pending.

## 1. Objective and tools

Publish only after candidate acceptance, app verification and safe storage setup.

Run these steps in PowerShell, one block at a time. Stop if a command fails. Publish model changes only after candidate evaluation, merging and verification. The model release is pending.

Before publishing, revoke the GitHub token that was stored in the old remote URL. The project also already tracked backend/codementor.db; the commands below remove it from future commits while keeping your local database. If that database held real accounts, previous Git history may still contain it. Removing it from the next commit does not erase old history.

## 2. Prepare and verify

```powershell
Set-Location 'C:\Users\DELL\Desktop\codementor-llm'
git remote set-url origin https://github.com/moizishere-droid/CodeMentor-LLM.git
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python scripts/sync_space.py
python scripts/sync_space.py --check
python -m pytest backend/tests frontend/tests/test_workspace.py -q
```

Expected verification: 85 tests pass. Library warnings can vary with the installed dependency versions. GitHub authentication should use Git Credential Manager/browser sign-in, never a token embedded in the remote URL.

## 3. Update Modal

If this environment has not been connected to your Modal account, run `modal setup` once. Confirm the intended account is selected and the existing huggingface-secret is available. Then run:

```powershell
modal deploy backend/src/modal_app.py
```

Keep MODAL_ENDPOINT in your Space settings pointed at the deployed endpoint. The app name remains codementor-llm. This deploys corrected endpoint code and continues loading Abdulmoiz123/codementor-llm-merged; it does not change the model weights.

## 4. Update Hugging Face

The combined directory is a separate Git repository. First remove its tracked Python cache files from the index; this keeps the local cache files. Then commit and push its current source:

```powershell
git -C hf-combined remote set-url space https://huggingface.co/spaces/Abdulmoiz123/codementor-llm-combined
git -C hf-combined rm -r --cached --ignore-unmatch api/__pycache__
git -C hf-combined add -- api ui streamlit_app.py start.sh Dockerfile requirements.txt README.md .gitignore .gitattributes .dockerignore
git -C hf-combined diff --cached --stat
git -C hf-combined commit -m "Add persistent conversation threads"
git -C hf-combined push space HEAD:main
```

Sign in through your configured Git credentials if requested. A normal push triggers the Space rebuild. Do not force-push if the remote has newer work; stop and share the rejection so it can be reconciled. No separate hf upload is needed with this Git route.

Set DATABASE_PATH only to a database file on durable SQLite-compatible storage if account/history persistence is required. A default ephemeral Space disk can lose accounts during a rebuild. Back up existing account data before rebuilding if it is currently on temporary storage.

## 5. Update GitHub

The Hugging Face commit must be pushed before recording its submodule reference in GitHub. The private database and local tooling are currently ignored and untracked; the following defensive commands leave any local files intact:

```powershell
git rm --cached --ignore-unmatch backend/codementor.db
git rm -r --cached --ignore-unmatch .hf-tools
git add -A
git diff --cached --stat
git diff --cached --name-only
```

Check that the staged names contain no .env file, account database, model weights or tooling environment. Then publish:

```powershell
git commit -m "Finalize CodeMentor LLM training and deployment"
git push origin HEAD:main
```

## 6. Check the release

Open the Space after its rebuild: https://huggingface.co/spaces/Abdulmoiz123/codementor-llm-combined

Create or log into an account, send a short coding question, check the streamed answer, open private history, star a response, then log out and back in. Check the GitHub Actions result and Modal deployment logs. A healthy web endpoint alone does not prove GPU inference works.

Before a model release, complete phases 11–17 and upload the verified merged weights. No training or merging is required for a source-only deployment.

The command forms follow [Modal deploy](https://modal.com/docs/cli/latest/deploy) and [Modal setup](https://modal.com/docs/cli/latest/setup).

## 7. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Local API / UI ports | 8000 / 8501 |
| Combined Space UI port | 7860 |
| Modal deployment | Selected validated model only |
| Storage | Persistent SQLite-compatible volume |
| Production release | Model published and Modal verified; Space commit complete; GitHub pending |

## 8. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Publish validated model first | Prevent serving a checkpoint that has not passed evaluation and merge parity. |
| Publish combined Space before parent pointer | Keep submodule commit resolvable. |
| Verify actual live stream and storage | Health endpoint alone does not prove GPU readiness, authentication or persistence. |

## 9. Saved outputs

`backend/src/modal_app.py`, `hf-combined/`, `scripts/sync_space.py`.


## Live endpoint verification (14 December 2026)

10/10 warm requests succeeded and passed the debugging functional tests. Mean full response 2.9365 s, median 2.7243 s, min 2.3511 s, max 4.3531 s; 9/10 under 4 s, 10/10 under 10 s. Mean first text 1.7981 s, median 1.7495 s. Initial request 51.5640 s (startup state not independently established). Evidence: `data/results/latency_results.json`. Space source sync passed; Space README updated locally; remote Space publication and end-to-end UI verification remain pending.

Repository cleanup consolidated dependencies into four manifests and changed local Docker Compose build contexts to the repository root with an allow-list .dockerignore. The separate Space runtime manifest is synchronized; its dependency update must be committed and pushed before the parent submodule pointer.


## Final live frontend verification

Space commit `0b04867` has the structured response presentation and standardized dependency manifest. The live Space was running and authenticated. A new linked-list request rendered a Solution heading, syntax-highlighted code, a clipboard control and preserved indentation. Reading the rendered code block directly confirmed both `__init__` constructors, append, to_list and a usage example. The subsequent JavaScript follow-up was not submitted due to browser focus loss; previous live JavaScript generation succeeded, and the local formatting regression suite passed. Space source sync matches. GitHub publication pending.

Deploy Modal first because follow-ups send a history field; then rebuild the Space. Back up any existing database before deployment. Verify New Chat creates a separate log entry, and previous groups remain accessible.
