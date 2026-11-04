# FastAPI API

The current API supports POST /auth/register, POST /auth/login, POST /auth/logout, GET /health, POST /generate, POST /generate/stream, GET /logs and PATCH /logs/{log_id}/star. Generation, history and starring require an unexpired bearer session. History and star queries are scoped to the authenticated user.

Prompt length is 1 to 2,048 characters and whitespace-only input is rejected before inference. Output defaults to 512 tokens and is capped at 1,024. Streaming uses server-sent events with token/error objects and a completion marker. The database stores success only when upstream completion and nonempty text are confirmed.

Passwords use salted PBKDF2; stored sessions contain hashes rather than bearer tokens. Session expiry is seven days and logout revokes the token. CORS origins are configurable; the combined app talks to its internal API from the Streamlit server. SQLite needs durable compatible storage to retain records across rebuilds.
