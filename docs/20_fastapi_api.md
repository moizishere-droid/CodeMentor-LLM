# Phase 20 · FastAPI API

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** Conversation-aware API implemented locally; deployment pending.

## 1. Objective and tools

Authenticate requests and isolate user history in the API.

The current API supports POST /auth/register, POST /auth/login, POST /auth/logout, GET /health, POST /generate, POST /generate/stream, GET /logs and PATCH /logs/{log_id}/star. Generation, history and starring require an unexpired bearer session. History and star queries are scoped to the authenticated user.

Prompt length is 1 to 2,048 characters and whitespace-only input is rejected before inference. Output defaults to 512 tokens and is capped at 1,024. Streaming uses server-sent events with token/error objects and a completion marker. The database stores success only when upstream completion and nonempty text are confirmed.

Passwords use salted PBKDF2; stored sessions contain hashes rather than bearer tokens. Session expiry is seven days and logout revokes the token. CORS origins are configurable; the combined app talks to its internal API from the Streamlit server. SQLite needs durable compatible storage to retain records across rebuilds.


## 2. Accounts and storage

Accounts are required for generation and private history. Passwords use salted PBKDF2 hashing, bearer sessions expire after seven days, and logout revokes the session. Login opens the workspace landing screen; saved answers remain available through Request Log. Earlier anonymous records cannot safely be assigned to a person.

The backend defaults to backend/codementor.db; the combined app defaults to hf-combined/codementor.db. DATABASE_PATH overrides that location. Docker Compose stores the database in the mounted data directory. Schema migration preserves earlier records. Keep live databases private and back them up before changes to storage or deployment.

For Hugging Face, use durable storage compatible with SQLite file locking and point DATABASE_PATH at a file on it. The default Space filesystem is temporary. Login does not make storage durable. If persistent SQLite-compatible storage is unavailable, use an API/database deployment with a persistent disk and set API_URL to its HTTPS address.

## 3. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Session lifetime | 7 days |
| Password hashing | Salted PBKDF2 |
| Prompt length | 1–2,048 characters |
| Default / max tokens | 512 / 1,024 |
| Persistence | SQLite; durable storage required |
| Permissions | Bearer session and user-scoped queries |

## 4. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Bearer sessions and private history | 7-day sessions, hashed tokens, scoped queries prevent cross-account access. |
| Only persist completed streamed output | Avoid success records for empty/interrupted responses. |
| Persistent SQLite-compatible storage | Account/history durability requires mounted persistent disk, not just login. |

## 5. Saved outputs

`backend/api/`, `docker-compose.yml`.

## 6. Conversation grouping

| Decision | Value and reason |
| --- | --- |
| Conversation key | UUID per thread; account-scoped lookups prevent data leakage |
| Context limit | Up to 4 successful prior turns (8 messages), 6,000 characters; bounded inference cost |
| Log grouping | One record per conversation; all saved turns are returned chronologically |
| Search and stars | Search any saved turn, star the entire conversation |
| Migration | Add indexed conversation ID; assign legacy records individual IDs without deleting data |

Refresh restoration adds authenticated GET /auth/me and optional conversation_id filtering on GET /logs. Both use existing session validation and per-user ownership; no model or database schema changes.
