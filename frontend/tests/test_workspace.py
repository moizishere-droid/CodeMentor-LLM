"""UI regression checks using Streamlit's native app runner and mocked HTTP."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests
from streamlit.testing.v1 import AppTest

FRONTEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FRONTEND))


@pytest.fixture(autouse=True)
def browser_bridge_ready():
    # AppTest does not execute the browser component's JavaScript.
    with patch("ui._session", side_effect=lambda **kwargs: {"ready": True}):
        yield


def workspace() -> AppTest:
    app = AppTest.from_file(str(FRONTEND / "app.py"))
    app.session_state["auth_token"] = "test-session"
    app.session_state["username"] = "test-user"
    return app.run()


def submit(app: AppTest, prompt: str) -> AppTest:
    app.text_area[0].input(prompt)
    return next(button for button in app.button if button.label == "Send question").click().run()


def test_initial_workspace_and_empty_validation():
    app = workspace()
    assert not app.exception
    with patch("requests.post") as post:
        submit(app, "   ")
    post.assert_not_called()
    assert "Enter a coding question" in app.warning[0].value


def test_suggestion_fills_prompt_without_sending():
    app = workspace()
    with patch("requests.post") as post:
        app.button[3].click().run()
    post.assert_not_called()
    assert app.text_area[0].value == "Write a Python function to reverse a string."


def test_captured_first_question_runs_when_submit_widget_is_recreated():
    app = workspace()
    # Reproduce the callback state before the new compact form is rendered.
    app.session_state.submitted_question = "Explain doubly linked lists"
    app.session_state.prompt = ""
    app.session_state.has_asked = True
    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_lines.return_value = ['data: {"token": "A doubly linked list has previous and next pointers."}', "data: [DONE]"]
    with patch("requests.post", return_value=response) as post:
        app.run()
        assert post.call_count == 1
        assert post.call_args.kwargs["json"]["prompt"] == "Explain doubly linked lists"
        app.run()
        assert post.call_count == 1
    assert not app.exception
    assert "previous and next" in app.session_state.answer
    content = "\n".join(item.value for item in app.markdown)
    assert "cm-workspace-page" in content
    assert "cm-workspace-art-left" in content
    assert "cm-workspace-art-right" in content


def test_question_survives_rerun_before_first_response_token():
    import streamlit as st

    app = workspace()
    response = MagicMock()
    response.__enter__.return_value = response
    attempts = []

    def interrupted_stream(**kwargs):
        attempts.append(True)
        if len(attempts) == 1:
            st.rerun()
        return iter(['data: {"token": "Recovered answer"}', 'data: [DONE]'])

    response.iter_lines.side_effect = interrupted_stream
    with patch("requests.post", return_value=response):
        submit(app, "Explain linked lists")
    assert not app.exception
    assert app.session_state.answer == "Recovered answer"
    assert "submitted_question" not in app.session_state
    assert len(attempts) == 2


def test_streaming_contract_and_response_survives_rerender():
    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_lines.return_value = [
        ": keep-alive", "", 'data: {"token": "Hello "}',
        'data: {"token": "world"}', "data: [DONE]", 'data: {"token": "ignored"}',
    ]
    app = workspace()
    with patch("requests.post", return_value=response) as post:
        submit(app, "Explain decorators")
    assert not app.exception
    assert app.session_state.answer == "Hello world"
    assert not any('<span class="cm-generating"' in item.value for item in app.markdown)
    assert app.text_area[0].proto.placeholder == "Ask another coding question…"
    assert post.call_args.kwargs == {
        "json": {"prompt": "Explain decorators", "max_new_tokens": 512, "conversation_id": app.session_state.conversation_id},
        "stream": True, "timeout": (30, 180),
        "headers": {"Authorization": "Bearer test-session"},
    }
    app.session_state.appearance = "dark"
    app.run()
    assert app.session_state.answer == "Hello world"
    assert app.text_area[0].value == ""


@pytest.mark.parametrize("error", [requests.ConnectionError(), requests.Timeout(), RuntimeError("Failed")])
def test_generation_errors_are_visible(error):
    app = workspace()
    with patch("requests.post", side_effect=error):
        submit(app, "Explain decorators")
    assert not app.exception
    assert len(app.error) == 1
    assert not any('<span class="cm-generating"' in item.value for item in app.markdown)
    assert app.text_area[0].proto.placeholder == "Ask another coding question…"


def test_logs_empty_and_http_error_states():
    app = workspace()
    app.session_state.page = "logs"
    response = MagicMock()
    response.json.return_value = {"total": 0, "logs": []}
    with patch("requests.get", return_value=response) as get:
        app.run()
    assert not app.exception
    assert "No saved requests" in app.info[0].value
    assert get.call_args.args[0].endswith("/logs")
    assert get.call_args.kwargs["params"]["limit"] == 50
    assert get.call_args.kwargs["params"]["sort"] == "newest"
    assert not app.selectbox
    response.raise_for_status.side_effect = requests.HTTPError("503")
    with patch("requests.get", return_value=response):
        del app.session_state["request_log_data"]
        app.run()
    assert "couldn’t load" in app.error[0].value


def test_logs_present_only_requested_fields_with_full_response():
    app = workspace()
    app.session_state.page = "logs"
    response = MagicMock()
    response.json.return_value = {"total": 1, "logs": [{
        "id": 1, "prompt": "Question", "response": "Answer", "latency_ms": 42,
        "timestamp": "2026-10-26T12:00:00", "success": True,
    }]}
    with patch("requests.get", return_value=response):
        app.run()
    assert not app.exception
    with patch("requests.get", return_value=response):
        next(button for button in app.button if button.key == "open_log_1").click().run()
    content = "\n".join(item.value for item in app.markdown)
    assert "Request #1" in content
    assert "Question" in content
    assert "Success" in content
    assert "Answer" in content
    assert "latency_ms" not in content
    assert 'datetime="2026-10-26T12:00:00Z">Oct 26, 12:00 PM</time>' in content
    assert not app.expander
    assert not app.dataframe


def test_draft_survives_navigation():
    app = workspace()
    app.text_area[0].input("A question I am still writing").run()
    app.session_state.page = "logs"
    with patch("requests.get", side_effect=requests.ConnectionError()):
        app.run()
    app.session_state.page = "workspace"
    app.run()
    assert app.text_area[0].value == "A question I am still writing"


def test_combined_deployment_matches_frontend():
    combined = FRONTEND.parent / "hf-combined"
    assert (FRONTEND / "app.py").read_bytes() == (combined / "streamlit_app.py").read_bytes()
    for name in ("__init__.py", "tokens.css", "app.css", "index.html"):
        assert (FRONTEND / "ui" / name).read_bytes() == (combined / "ui" / name).read_bytes()


def test_followup_preserves_questions_and_answers_in_same_chat():
    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_lines.return_value = ['data: {"token": "First answer"}', "data: [DONE]"]
    app = workspace()
    with patch("requests.post", return_value=response):
        submit(app, "First question")
    content = "\n".join(item.value for item in app.markdown)
    assert "Let’s work it out" not in content
    assert "First answer" in content
    assert app.text_area[0].proto.placeholder == "Ask another coding question…"
    assert {button.label for button in app.button} == {"Send question","New Chat"}
    response.iter_lines.return_value = ['data: {"token": "Second answer"}', "data: [DONE]"]
    with patch("requests.post", return_value=response):
        submit(app, "Second question")
    content = "\n".join(item.value for item in app.markdown)
    assert "Second answer" in content
    assert "First answer" in content
    assert "First question" in content and "Second question" in content
    assert len(app.chat_message) == 4
    assert len(app.session_state.chat_turns)==2
    previous_id=app.session_state.conversation_id
    with patch("requests.get") as get, patch("requests.post") as post:
        next(b for b in app.button if b.label=="New Chat").click().run()
    get.assert_not_called()
    post.assert_not_called()
    assert app.text_area[0].proto.placeholder == "What are you working on?"
    assert not app.chat_message
    assert "conversation_id" not in app.session_state
    with patch("requests.post",return_value=response):
        submit(app,"New topic")
    assert app.session_state.conversation_id!=previous_id


def test_failed_log_status_and_escaped_prompt():
    app = workspace()
    app.session_state.page = "logs"
    response = MagicMock()
    response.json.return_value = {"total": 1, "logs": [{
        "id": 9, "prompt": "<script>alert('test')</script>", "response": "Service unavailable",
        "success": False, "latency_ms": 99, "timestamp": "hidden timestamp",
    }]}
    with patch("requests.get", return_value=response):
        app.run()
    content = "\n".join(item.value for item in app.markdown)
    with patch("requests.get", return_value=response):
        next(button for button in app.button if button.key == "open_log_9").click().run()
    content = "\n".join(item.value for item in app.markdown)
    assert "Status: Failed" in content
    assert "&lt;script&gt;" in content
    assert "<script>" not in content
    assert "hidden timestamp" not in content


def test_interrupted_stream_preserves_partial_answer_and_reports_failure():
    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_lines.return_value = ['data: {"token": "Partial answer"}']
    app = workspace()
    with patch("requests.post", return_value=response):
        submit(app, "A coding question")
    assert not app.exception
    assert app.session_state.answer == "Partial answer"
    assert "ended early" in app.error[0].value


def test_empty_completed_stream_is_not_reported_as_a_success():
    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_lines.return_value = ["data: [DONE]"]
    app = workspace()
    with patch("requests.post", return_value=response):
        submit(app, "A coding question")
    assert "empty answer" in app.error[0].value


@pytest.mark.parametrize("answer", ["Brief answer.", "A detailed explanation. " * 100])
def test_short_and_long_answers_use_one_request_and_no_length_controls(answer):
    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_lines.return_value = [f'data: {{"token": "{answer}"}}', "data: [DONE]"]
    app = workspace()
    with patch("requests.post", return_value=response) as post:
        submit(app, "Explain linked lists")
    assert post.call_args.kwargs["json"]["max_new_tokens"] == 512
    assert post.call_count == 1
    assert app.session_state.answer == answer
    assert not app.radio
    assert {button.label for button in app.button} == {"Send question","New Chat"}


def test_history_selection_loads_one_request_without_fetching_again():
    app = workspace()
    app.session_state.page = "logs"
    response = MagicMock()
    response.json.return_value = {"total": 2, "logs": [
        {"id": 2, "prompt": "Second question", "response": "Second answer", "success": False},
        {"id": 1, "prompt": "First question", "response": "First answer", "success": True},
    ]}
    with patch("requests.get", return_value=response) as get:
        app.run()
        next(button for button in app.button if button.key == "open_log_1").click().run()
    assert get.call_count == 1
    content = "\n".join(item.value for item in app.markdown)
    assert "First answer" in content
    assert "Second answer" not in content
    assert "Success" in content


def test_account_pages_switch_and_validate_profile_before_signup():
    app = AppTest.from_file(str(FRONTEND / "app.py")).run()
    assert not app.exception
    assert [field.label for field in app.text_input] == ["Username", "Password"]
    assert not app.get("component_instance")  # the browser bridge is mocked
    next(button for button in app.button if button.key == "landing_signup").click().run()
    assert [field.label for field in app.text_input] == ["Username", "Email", "Password", "Confirm password"]
    with patch("requests.post") as post:
        next(button for button in app.button if button.label.startswith("Sign up  ")).click().run()
    assert not app.exception
    post.assert_not_called()
    assert "email address" in app.error[0].value


@pytest.mark.parametrize("page", ["workspace", "logs"])
def test_logo_preserves_active_conversation(page):
    app = workspace()
    app.session_state.answer = "Previous saved response"
    app.session_state.has_asked = True
    app.run()
    app.text_area[0].input("Unsent follow-up").run()
    app.session_state.page = page
    app.session_state.main_navigation = {"page": "home", "appearance": "dark", "revision": 10}
    app.run()
    assert not app.exception
    assert app.session_state.page == "workspace"
    assert app.session_state.appearance == "dark"
    assert app.session_state.auth_token == "test-session"
    assert app.chat_message
    assert app.text_area[0].proto.placeholder.startswith("Ask another coding question")
    assert app.text_area[0].value == "Unsent follow-up"
    assert app.session_state.answer=="Previous saved response"


def test_login_opens_landing_without_loading_previous_answer():
    app = AppTest.from_file(str(FRONTEND / "app.py")).run()
    app.text_input[0].input("existing-user")
    app.text_input[1].input("password123")
    response = MagicMock()
    response.ok = True
    response.json.return_value = {"token": "fresh-session", "username": "existing-user"}
    with patch("requests.post", return_value=response), patch("requests.get") as history:
        next(button for button in app.button if button.label.startswith("Log in  ")).click().run()
    assert not app.exception
    history.assert_not_called()
    assert app.session_state.auth_token == "fresh-session"
    assert not app.chat_message
    assert app.text_area[0].proto.placeholder == "What are you working on?"


def test_recovery_notification_uses_a_dismissible_popup():
    app = AppTest.from_file(str(FRONTEND / "app.py")).run()
    next(button for button in app.button if button.label == "Forgot password?").click().run()
    assert not app.exception
    assert "Password recovery is not configured" in app.info[0].value
    assert any(button.label == "OK" for button in app.button)


def test_signup_fields_keep_text_across_redraws_and_validation_errors():
    app = AppTest.from_file(str(FRONTEND / "app.py"))
    app.session_state.account_mode = "Sign up"
    app.run()
    app.text_input(key="signup_username").input("typing-test")
    app.text_input(key="signup_email").input("typing@example.com")
    with patch("requests.post") as post:
        for prefix in ("a", "ab", "abc", "abcd", "abcdefgh"):
            app.text_input(key="signup_password").input(prefix).run()
            assert not app.exception
            assert app.text_input(key="signup_password").value == prefix
            assert app.text_input(key="signup_username").value == "typing-test"
            assert app.text_input(key="signup_email").value == "typing@example.com"
        app.text_input(key="signup_confirm_password").input("abcdefgh").run()
        next(button for button in app.button if button.label.startswith("Sign up  ")).click().run()
        assert app.error  # Missing agreement should keep the draft intact.
        assert app.text_input(key="signup_password").value == "abcdefgh"
        assert app.text_input(key="signup_confirm_password").value == "abcdefgh"
        post.assert_not_called()


def test_login_fields_keep_a_draft_across_redraws():
    app = AppTest.from_file(str(FRONTEND / "app.py")).run()
    app.text_input(key="login_username").input("typing-test").run()
    app.text_input(key="login_password").input("test-password").run()
    app.run()
    assert not app.exception
    assert app.text_input(key="login_username").value == "typing-test"
    assert app.text_input(key="login_password").value == "test-password"

def test_unfenced_python_display_preserves_constructor_and_indentation():
    from ui import format_answer_markdown
    raw = "class Node:\n    def __init__(self, data):\n        self.data = data\n        self.next = None"
    formatted = format_answer_markdown(raw)
    assert formatted == "### Solution\n\n```python\n" + raw + "\n```"
    assert "__init__" in formatted
    assert format_answer_markdown(formatted) == formatted
    assert format_answer_markdown("A linked list consists of nodes.") == "A linked list consists of nodes."
    assert format_answer_markdown("function add(a,b) { return a+b; }").startswith("### Solution\n\n```javascript")
    assert format_answer_markdown("SELECT DISTINCT salary FROM employees ORDER BY salary DESC LIMIT 1, 1").startswith("### Solution\n\n```sql")
    assert format_answer_markdown("public static String reverseString(String s) {").startswith("### Solution\n\n```java")


def test_streamed_unfenced_code_is_rendered_without_changing_raw_answer():
    raw = "class Node:\n    def __init__(self, data):\n        self.data = data"
    app = workspace()
    response = MagicMock()
    response.__enter__.return_value = response
    response.status_code = 200
    response.iter_lines.return_value = iter(["data: " + __import__("json").dumps({"token":raw}), "data: [DONE]"])
    with patch("requests.post",return_value=response):
        submit(app,"Write a Python linked list")
    assert app.session_state.answer == raw
    assert any(item.value == "### Solution\n\n```python\n"+raw+"\n```" for item in app.markdown)

def test_grouped_history_can_resume_existing_chat():
    app=workspace()
    app.session_state.page="logs"
    response=MagicMock()
    response.json.return_value={"total":1,"logs":[{"id":7,"prompt":"first question","response":"first answer",
        "success":True,"conversation_id":"chat-abc","message_count":4,"messages":[
         {"id":7,"prompt":"first question","response":"first answer","success":True},
         {"id":8,"prompt":"followup","response":"second answer","success":True}]}]}
    with patch("requests.get",return_value=response) as get:
        app.run()
        next(b for b in app.button if b.key=="open_log_7").click().run()
        content="\n".join(m.value for m in app.markdown)
        assert "first answer" in content and "second answer" in content
        next(b for b in app.button if b.label=="Continue Chat").click().run()
        get.assert_called_once()
    assert app.session_state.conversation_id=="chat-abc"
    assert len(app.session_state.chat_turns)==2
    assert len(app.chat_message)==4


def test_refresh_opens_workspace_without_fetching_history():
    app = AppTest.from_file(str(FRONTEND / "app.py"))
    identity = MagicMock(status_code=200)
    identity.json.return_value = {"username": "returning-user"}
    with patch("ui.browser_session", return_value={"ready": True, "token": "saved-token", "conversation_id": "saved-chat"}), patch("requests.get", return_value=identity) as get:
        app.run()
    assert not app.exception
    assert app.session_state.auth_token == "saved-token"
    assert app.session_state.page == "workspace"
    assert "conversation_id" not in app.session_state
    assert not app.chat_message
    get.assert_called_once()
    assert get.call_args.args[0].endswith("/auth/me")


def test_expired_browser_session_is_not_restored():
    app = AppTest.from_file(str(FRONTEND / "app.py"))
    with patch("ui.browser_session", return_value={"ready": True, "token": "expired"}), patch("requests.get", return_value=MagicMock(status_code=401)):
        app.run()
    assert not app.exception
    assert "auth_token" not in app.session_state
    assert app.session_state.clear_browser_session is True


def test_mobile_landing_buttons_select_account_mode():
    app = AppTest.from_file(str(FRONTEND / "app.py")).run()
    app.button(key="mobile_landing_signup").click().run()
    assert app.session_state.mobile_account_selected is True
    assert app.session_state.account_mode == "Sign up"
    assert app.text_input(key="signup_email")
