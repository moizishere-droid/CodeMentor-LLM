# Publish the verified CodeMentor update

Run these steps in PowerShell, one block at a time. Stop if a command fails. No model retraining or weight upload is required for this update. The local code is updated; nothing has been pushed or deployed by this review.

Before publishing, revoke the GitHub token that was stored in the old remote URL. The project also already tracked backend/codementor.db; the commands below remove it from future commits while keeping your local database. If that database held real accounts, previous Git history may still contain it. Removing it from the next commit does not erase old history.

## 1 Prepare and verify

```powershell
Set-Location 'C:\Users\DELL\Desktop\codementor-llm'
git remote set-url origin https://github.com/moizishere-droid/CodeMentor-LLM.git
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements-dev.txt -r frontend/requirements.txt modal
python scripts/sync_space.py
python scripts/sync_space.py --check
python -m pytest backend/tests frontend/tests/test_workspace.py -q
```

Expected verification: 85 tests pass. Library warnings can vary with the installed dependency versions. GitHub authentication should use Git Credential Manager/browser sign-in, never a token embedded in the remote URL.

## 2 Update Modal

If this environment has not been connected to your Modal account, run `modal setup` once. Confirm the intended account is selected and the existing huggingface-secret is available. Then run:

```powershell
modal deploy backend/src/modal_app.py
```

Keep MODAL_ENDPOINT in your Space settings pointed at the deployed endpoint. The app name remains codementor-llm. This deploys corrected endpoint code and continues loading Abdulmoiz123/codementor-llm-merged; it does not change the model weights.

## 3 Update Hugging Face

The combined directory is a separate Git repository. First remove its tracked Python cache files from the index; this keeps the local cache files. Then commit and push its current source:

```powershell
git -C hf-combined remote set-url space https://huggingface.co/spaces/Abdulmoiz123/codementor-llm-combined
git -C hf-combined rm -r --cached --ignore-unmatch api/__pycache__
git -C hf-combined add -- api ui streamlit_app.py start.sh Dockerfile requirements.txt README.md .gitignore .gitattributes .dockerignore
git -C hf-combined diff --cached --stat
git -C hf-combined commit -m "Repair streaming validation and synchronize current app"
git -C hf-combined push space HEAD:main
```

Sign in through your configured Git credentials if requested. A normal push triggers the Space rebuild. Do not force-push if the remote has newer work; stop and share the rejection so it can be reconciled. No separate hf upload is needed with this Git route.

Set DATABASE_PATH only to a database file on durable SQLite-compatible storage if account/history persistence is required. A default ephemeral Space disk can lose accounts during a rebuild. Back up existing account data before rebuilding if it is currently on temporary storage.

## 4 Update GitHub

The Hugging Face commit must be pushed before recording its submodule reference in GitHub. Remove the already tracked private database and local tooling from the parent index without deleting your local files:

```powershell
git rm --cached --ignore-unmatch backend/codementor.db
git rm -r --cached --ignore-unmatch .hf-tools
git add -- .env.example .gitignore .gitattributes .python-version .gitmodules .github README.md requirements.txt docker-compose.yml backend frontend notebooks docs scripts hf-combined
git add -- data/results/dpo_evaluation_results.json
git diff --cached --stat
git diff --cached --name-only
```

Check that the staged names contain no .env file, account database, model weights or tooling environment. The pre-existing deletion of Deployment_link.md was left alone by the review and is not included by these scoped add commands. Then publish:

```powershell
git commit -m "Repair CodeMentor pipeline and align current notebooks and deployment"
git push origin HEAD:main
```

## 5 Check the release

Open the Space after its rebuild: https://huggingface.co/spaces/Abdulmoiz123/codementor-llm-combined

Create or log into an account, send a short coding question, check the streamed answer, open private history, star a response, then log out and back in. Check the GitHub Actions result and Modal deployment logs. A healthy web endpoint alone does not prove GPU inference works.

Do not run training or model-merging commands just to publish these source changes. A future GPU run should review the preference labels, train a new candidate, evaluate it, and upload its actual merged weights before redeploying Modal. The current model's recorded scores cannot be presented as scores for such a new run.

The command forms follow [Modal deploy](https://modal.com/docs/cli/latest/deploy) and [Modal setup](https://modal.com/docs/cli/latest/setup). The full project explanation and 15-page guide follow after you confirm publication.
