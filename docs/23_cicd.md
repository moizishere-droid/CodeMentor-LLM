# Continuous integration

The repository now contains `.github/workflows/ci.yml`. On pushes and pull requests to main it checks out the repository and combined-app submodule, installs the lightweight test dependencies under Python 3.11, runs backend and frontend tests, then compiles app source. It does not train or publish models, deploy Modal or update the Space.

The workflow was added locally and has not yet run on GitHub. Commit and push the Hugging Face submodule first, then record its commit in the parent repository. This keeps CI's deployment-copy check aligned with the canonical source.
