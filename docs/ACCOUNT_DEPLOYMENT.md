# Accounts and storage

Accounts are required for generation and private history. Passwords use salted PBKDF2 hashing, bearer sessions expire after seven days, and logout revokes the session. Login opens the workspace landing screen; saved answers remain available through Request Log. Earlier anonymous records cannot safely be assigned to a person.

The backend defaults to backend/codementor.db; the combined app defaults to hf-combined/codementor.db. DATABASE_PATH overrides that location. Docker Compose stores the database in the mounted data directory. Schema migration preserves earlier records. Keep live databases private and back them up before changes to storage or deployment.

For Hugging Face, use durable storage compatible with SQLite file locking and point DATABASE_PATH at a file on it. The default Space filesystem is temporary. Login does not make storage durable. If persistent SQLite-compatible storage is unavailable, use an API/database deployment with a persistent disk and set API_URL to its HTTPS address.

The single current publication procedure is in 24_deployment.md. The old separate frontend/API deployment procedure has been replaced by the combined Space workflow.
