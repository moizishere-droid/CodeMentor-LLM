# Phase 21 · Streamlit frontend

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** Conversation workspace implemented locally; live verification completed on 14 December 2026.

## 1. Objective and tools

Provide authenticated coding workspace with streamed response rendering.

The current frontend uses Streamlit 1.45.1. It has login and signup screens, a coding workspace, private request history, search, date and starred filters, response selection, and appearance/navigation controls. It requests 512 output tokens without a token slider and renders streamed responses incrementally.

The server sends the authenticated bearer token to FastAPI. Empty questions are rejected locally; failed, empty and interrupted streams are shown as errors. History belongs to the current account. Browser drafts survive navigation, and logout revokes the server session. Password recovery is not configured and the UI says so.

`frontend/app.py` and `frontend/ui` are the canonical source. `python scripts/sync_space.py` updates the equivalent deployment files; `--check` reports differences. The package copy is required by the Space Docker build, and tests check that it matches. The full old pre-account UI implementation was removed from its notebook.

For local use, start the API on port 8000 and run `streamlit run app.py --server.port 8501` from frontend. Docker Compose maps host port 8501 to frontend container port 7861. The combined Space exposes Streamlit on 7860 and uses FastAPI on internal port 8000.

## 2. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Framework | Streamlit 1.45.1 |
| Requested output limit | 512 tokens |
| History | Search, date and starred filters |
| Password recovery | Not configured |
| Deployment sync | Verified matching |

## 3. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Streamlit for lightweight UI | Python-native UI integrates with FastAPI without separate JS frontend build. |
| SSE incremental output | Show response as it arrives; failure handling avoids false success. |
| Canonical source plus synchronized package | Deployment copies checked for equality; no manual duplicate editing. |

## 4. Saved outputs

`frontend/app.py`, `frontend/ui/`, `scripts/sync_space.py`.


## 5. Interface implementation notes

The frontend runs Streamlit 1.45.1; the API contract and layout are preserved. The frontend
requests at most 512 response tokens without a length selector, as requested.
The model can stop earlier on its normal end-of-answer token; the cap does not
force a short answer to use 512 tokens. There is one generation request, with no
classifier call or automatic continuation loop. Longer generated outputs still
take more time, so this is not a guarantee of constant latency. The existing
API and Modal endpoint can accept up to 1024, but this frontend always requests
512. Conversation-aware serving requires a Modal endpoint redeploy; model weights and warm-container configuration remain unchanged. Answers longer than the selected 512-token budget can be cut off.

## Screens

- Workspace: welcome copy and suggestions appear initially. Sending a question
  replaces this welcome section with the question and streamed answer and puts a cleared
  follow-up composer below it. A subsequent question appends a new question/answer pair below all earlier turns.
  The follow-up composer is a wider, slim, theme-aware input bar with just a
  placeholder and send button; there is no extra label or response-length control. Native
  response headings have explicit theme-aware foregrounds and a stronger neutral
  card background; text-selection colors stay readable in both appearances.
- Request Log: the left sidebar lists Request 1, Request 2, and short prompt
  titles. Choosing a conversation opens all of its prompts, Markdown responses, and statuses
  in the main area. On mobile the history becomes a collapsible drawer.
  Responses are fully open, with no table cells, collapsed
  sections, or nested vertical scrolling. Latency and timestamps stay in the API
  but are omitted from the interface. Refresh, totals, empty and error states
  remain. History is fetched when opening the log view or refreshing; selecting
  an entry does not issue another API call. History is private to the authenticated account.
- Header: CodeMentor-LLM at left; Workspace, Request Log, and Appearance at right.
  Navigation uses soft active backgrounds and a 180ms hover transition. At small
  widths it becomes a row of accessible icons. All header targets are 44px.

## Design tokens

`ui/tokens.css` is the source for light/dark semantic colors, the green accent,
4/8/12/16/24/32/48px spacing, 12/20px and pill radii, subtle shadow, system sans
font stack, 12/16px body scale, responsive heading size, and 180ms transitions.
Inter is used if already installed; no remote font requests are necessary.

`ui/app.css` styles native Streamlit controls using their test identifiers.
`ui/index.html` is a small, dependency-free Streamlit component using its v1
message protocol. It controls only the selected view and light/dark appearance.
Because the static component is served from the app's own origin, theme changes
update the CSS appearance property in both documents in one browser task. The
server persists that preference; revision acknowledgements prevent older reruns
from reverting a newer selection. Color changes animate for 180ms and respect
reduced motion. Tooltips use explicit theme-aware foreground/background colors.
The header consumes widget state before rendering, without an extra rerun.
Same-page clicks do nothing; rapid navigation changes are coalesced with one
request in flight and the latest selection queued. This keeps the iframe alive.
Inline code in answers has no background; fenced code remains formatted and
wraps long lines without a fixed vertical height.
Streaming Markdown updates are batched at 80ms rather than animated character
by character. Stable scrollbar space, disabled scroll anchoring, and a reserved
response area avoid horizontal jumps and automatic viewport movement. The
loading message is replaced in place rather than inserting/removing a spinner
above the answer. Interrupted streams retain the generated text and show an
explicit error; they are not reported as successfully completed responses.
Caret colors are explicit in both appearances. Continue response and the
Normal/Detailed selector have been removed. Completed answers are shown exactly
as streamed; output length is not guessed from prompt keywords or truncated by
the frontend. The fixed 512-token request budget can still cut off long model
answers. The API does not report a reliable finish reason.
Appearance and drafts are session-local; successful conversation turns are saved by the authenticated API. Native
Streamlit developer chrome is hidden; application navigation is in the header.

The textarea retains Streamlit's native keyboard behavior and manual resizing.
Automatic height growth would require a richer composer component or upgrading
Streamlit.

The combined Hugging Face deployment contains matching `streamlit_app.py` and
`ui/` assets because its Docker context cannot import files from `frontend/`.
Keep these copies synchronized when changing the interface.

## Verification

Install root `requirements-dev.txt` into a development environment, then run from the
repository root:

```powershell
python -m compileall -q frontend hf-combined/streamlit_app.py hf-combined/ui
python -m ruff check frontend
python -m mypy frontend/app.py frontend/ui --ignore-missing-imports --follow-imports=skip
python -m pytest frontend/tests -q
python -m pytest backend/tests/test_generation_budget.py -q
python -m streamlit run frontend/app.py
```

The current test suite uses Streamlit AppTest and API regression tests. Live verification covers question visibility, contextual follow-ups, grouped history, Continue Chat and New Chat.
HTTP behavior is mocked in the frontend tests; live generation still requires the
existing FastAPI backend and model service.

Future enhancements: automatically growing composer and system-theme preference persistence. Durable conversation history requires persistent SQLite-compatible storage.


## Unfenced code display verification

A live linked-list response copied from the UI appeared to lose double underscores and indentation. The frontend previously passed raw answers directly to Markdown, which can interpret constructors and collapse indentation. Preserve original answer text and apply a presentation-only fence to recognized unfenced code. Apply consistently to streaming output, rerenders and history. Existing fenced Markdown and ordinary explanations remain unchanged. Two new regression tests cover preserving Python constructors, indentation, raw session state and JavaScript prefixes. All 92 current local tests pass. The exact original model response has not been captured directly; this fix does not repair incorrect generated code.


## Structured response presentation

Improve assistant Markdown typography, heading hierarchy, paragraph/list spacing, code-block contrast and monospace readability. Preserve indentation with horizontal scrolling instead of wrapping code; the CSS is scoped to assistant and saved-response code. Existing app navigation, API requests and raw saved responses remain unchanged.

Recognized unfenced code receives a presentation-only Solution heading and a language-labelled code block. No synthetic explanation is inserted; existing Markdown and stored model output remain unchanged.


## Final live frontend verification

Space commit `0b04867` has the structured response presentation and standardized dependency manifest. The live Space was running and authenticated. A new linked-list request rendered a Solution heading, syntax-highlighted code, a clipboard control and preserved indentation. Reading the rendered code block directly confirmed both `__init__` constructors, append, to_list and a usage example. The subsequent JavaScript follow-up was not submitted due to browser focus loss; previous live JavaScript generation succeeded, and the local formatting regression suite passed. Space source sync matches. GitHub publication pending.

## Conversation workspace

| Feature | Implementation |
| --- | --- |
| Questions and answers | Chronological message pairs; question visible before response streams |
| Headings | Bold assistant Markdown heading styles |
| New Chat | Explicitly clears active conversation, not saved records |
| Request Log | One entry per thread, message count, all saved turns, Continue Chat action |
| Model memory | Recent 4 successful pairs / 6,000 characters; no fixed UI turn limit |

Live conversation verification on 14 December 2026: two successful requests in one saved conversation (four messages). The Python function triple_value returned x * 3; the follow-up converted it to JavaScript tripleValue with the same multiplication. Both question/answer pairs remained visible, the log displayed one entry and four messages, Continue Chat restored both pairs, and New Chat returned to the welcome workspace. The model omitted the requested explanation and changed the function name to camelCase; this is a generation limitation, not a conversation feature failure. The first response took longer to appear after deployment; no timed latency benchmark was measured.

## Responsive landing and navigation

The mobile welcome includes a standalone coding illustration and separate Log in and Sign up buttons. Signed-in views share Chat, Requests, Log out, and Theme controls. Request filters sit below the navbar, pagination uses a fitting three-column grid, and New Chat sits above the follow-up composer.

On refresh, signed-out visitors see Welcome. Signed-in visitors reopen the workspace after token validation without loading request history. Continue Chat uses the conversation already loaded in Requests. Navigation sends the first click immediately and reuses request data until it changes. Workspace artwork uses a cacheable component asset route. Hosting startup and network latency require live measurement.
