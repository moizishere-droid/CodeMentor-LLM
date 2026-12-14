"""Exercise model setup contracts using recording doubles, without GPU weights."""
import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

SOURCE = Path(__file__).resolve().parents[1] / "src"

def function(name, filename, namespace):
    tree = ast.parse((SOURCE / filename).read_text(encoding="utf8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), namespace)
    return namespace[name]

def test_dpo_prepares_quantized_base_and_keeps_sft_reference():
    base = MagicMock()
    prepared = MagicMock()
    policy = MagicMock()
    policy.get_memory_footprint.return_value = 1024**3
    model_factory = SimpleNamespace(from_pretrained=MagicMock(return_value=base))
    peft = SimpleNamespace(from_pretrained=MagicMock(return_value=policy))
    prepare = MagicMock(return_value=prepared)
    fn = function("load_sft_model", "train_dpo.py", {"AutoModelForCausalLM": model_factory,
        "PeftModel": peft, "prepare_model_for_kbit_training": prepare, "bnb_config": object()})
    assert fn("base-id", "sft-id") is policy
    prepare.assert_called_once_with(base)
    assert prepared.config.use_cache is False
    assert peft.from_pretrained.call_args.args[0] is prepared
    policy.load_adapter.assert_called_once_with("sft-id", adapter_name="reference", is_trainable=False)
    policy.set_adapter.assert_called_once_with("default")

def test_export_loads_unquantized_base_and_merges_safely():
    base = MagicMock()
    wrapped = MagicMock()
    wrapped.get_memory_footprint.return_value = 1024**3
    wrapped.merge_and_unload.return_value.get_memory_footprint.return_value = 1024**3
    model_factory = SimpleNamespace(from_pretrained=MagicMock(return_value=base))
    tokenizer = SimpleNamespace(from_pretrained=MagicMock())
    peft = SimpleNamespace(from_pretrained=MagicMock(return_value=wrapped))
    ns = {"AutoModelForCausalLM": model_factory, "AutoTokenizer": tokenizer,
          "PeftModel": peft, "torch": SimpleNamespace(bfloat16="bf16")}
    load = function("load_model_with_adapter", "merge_model.py", ns)
    load("base", "adapter")
    assert "quantization_config" not in model_factory.from_pretrained.call_args.kwargs
    function("merge_adapter", "merge_model.py", ns)(wrapped)
    wrapped.merge_and_unload.assert_called_once_with(safe_merge=True)

def test_preference_pilot_oracles_and_unique_tasks():
    from backend.src.data_formatter import preference_tasks
    tasks = preference_tasks(100)
    assert len(tasks) == len({t["prompt"] for t in tasks}) == 100
    assert tasks == preference_tasks(100)
    assert {t["family"] for t in tasks} == set(range(10))
    for task in tasks:
        scope = {}
        exec(task["reference"], scope)
        exec(task["tests"], scope)


def test_preference_selection_requires_test_pass_and_failure():
    choose = function("choose_preference", "evaluate.py", {})
    task = {"prompt": "test", "id": "preference/0000"}
    sft = dict(source="sft", response="bad", status="failed_tests_or_runtime", hit_cap=False)
    base = dict(source="prompt_only", response="good", status="pass", hit_cap=False)
    assert choose(task, [sft, base])["chosen_source"] == "prompt_only"
    assert choose(task, [dict(sft, status="pass"), base]) is None
    assert choose(task, [sft, dict(base, status="pass", hit_cap=True)]) is None
