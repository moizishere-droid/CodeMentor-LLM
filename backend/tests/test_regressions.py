"""Failures found during the project review, tested without GPU downloads."""
from contextlib import contextmanager
from unittest.mock import patch, MagicMock
import pandas as pd
import pytest
from src.data_cleaner import clean_dataset, remove_nulls, filter_by_token_length
from src.data_formatter import build_preference_dataset
from api.model_loader import stream_generate_response

class Dataset(list):
    def select(self, indices): return Dataset(self[i] for i in indices)

class Model:
    active = True
    def enable_adapter_layers(self): self.active = True
    @contextmanager
    def disable_adapter(self):
        self.active = False
        try: yield
        finally: self.active = True

def test_clean_empty_and_whitespace_without_mutating_input():
    df = pd.DataFrame({"text": [None, " ", "\t", 12, "valid text"]})
    result, removed = remove_nulls(df)
    assert list(result.text) == ["valid text"] and removed == 4
    original = df.copy(deep=True)
    empty, log = clean_dataset(pd.DataFrame({"text": []}), lambda _: {"input_ids": []})
    assert empty.empty and log["retention_rate"] == 0
    filter_by_token_length(result, lambda _: {"input_ids": [1]*12})
    pd.testing.assert_frame_equal(df, original)
    assert "token_length" not in result.columns

def test_reviewed_pairs_use_text_and_restore_adapter():
    dataset = Dataset([{"text": "<|start_header_id|>user<|end_header_id|>Question<|eot_id|>"}])
    model = Model()
    outputs = [{"response": "answer one", "success": True}, {"response": "answer two", "success": True}]
    with patch("src.inference.generate_response", side_effect=outputs):
        pairs = build_preference_dataset(dataset, model, None, 200, lambda prompt, a, b: (b, a))
    assert pairs == [{"prompt": "Question", "chosen": "answer two", "rejected": "answer one"}]
    assert model.active
    with pytest.raises(ValueError, match="reviewer"):
        build_preference_dataset(dataset, model, None)
    with patch("src.inference.generate_response", side_effect=[outputs[0], RuntimeError("failed")]):
        with pytest.raises(RuntimeError):
            build_preference_dataset(dataset, model, None, reviewer=lambda *args: None)
    assert model.active

@pytest.mark.parametrize("lines,message", [([b'data: {"token":"partial"}'], "ended early"), ([b'data: [DONE]'], "empty answer")])
def test_backend_rejects_incomplete_or_empty_upstream(lines, message):
    response = MagicMock()
    response.iter_lines.return_value = [line.decode() for line in lines]
    with patch("api.model_loader.requests.post", return_value=response):
        with pytest.raises(RuntimeError, match=message):
            list(stream_generate_response("Question"))
    response.close.assert_called_once()

def test_upstream_http_error_closes_response():
    response = MagicMock()
    response.raise_for_status.side_effect = RuntimeError("bad status")
    with patch("api.model_loader.requests.post", return_value=response):
        with pytest.raises(RuntimeError): list(stream_generate_response("Question"))
    response.close.assert_called_once()


def test_preference_training_preserves_chat_roles():
    from src.data_formatter import to_chat_preference_pair, SYSTEM_PROMPT
    record = to_chat_preference_pair({"prompt": "Question", "chosen": "Good", "rejected": "Poor"})
    assert record["prompt"] == [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Question"}]
    assert record["chosen"] == [{"role": "assistant", "content": "Good"}]
    assert record["rejected"] == [{"role": "assistant", "content": "Poor"}]

@pytest.mark.parametrize("sample", [
    {"prompt": " ", "chosen": "Good", "rejected": "Poor"},
    {"prompt": "Q", "chosen": {}, "rejected": "Poor"},
    {"prompt": "Q", "chosen": "Same", "rejected": " Same "},
    {"prompt": "Q", "chosen": "Good"},
])
def test_invalid_preferences_fail_before_training(sample):
    from src.data_formatter import to_chat_preference_pair
    with pytest.raises(ValueError): to_chat_preference_pair(sample)
