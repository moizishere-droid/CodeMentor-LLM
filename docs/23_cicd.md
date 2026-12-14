# Phase 23 · Continuous integration

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** CI configuration preserved; current remote execution not verified.

## 1. Objective and tools

Automate source verification on pushes and pull requests.

The repository now contains `.github/workflows/ci.yml`. On pushes and pull requests to main it checks out the repository and combined-app submodule, installs the lightweight test dependencies under Python 3.11, runs backend and frontend tests, then compiles app source. It does not train or publish models, deploy Modal or update the Space.

The workflow was added locally and has not yet run on GitHub. Commit and push the Hugging Face submodule first, then record its commit in the parent repository. This keeps CI's deployment-copy check aligned with the canonical source.

## 2. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Python | 3.11 |
| Test command | pytest backend/tests frontend/tests/test_workspace.py -q |
| Workflow trigger | push / pull request to main |
| Scope | Tests and compilation; no GPU training |
| Remote CI execution | Not verified for current changes |

## 3. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| CI on push/pull request | Reproducible app verification without manual testing. |
| No GPU training or deployment in CI | Avoid unexpected GPU usage and publish only verified selected artifacts. |

## 4. Saved outputs

`.github/workflows/ci.yml`.
