"""Tests for scripts/serve/merge_adapter.py's checks: merge.json is what serve.sh
trusts, so it must only describe a finished merge of the adapter it names.

Run:  python3 -m pytest scripts/serve          (not collected by `pytest tests/`)

No model: a two-tensor safetensors file stands in for the merged weights.
"""
import json
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (REPO / "src", REPO / "scripts", HERE):
    sys.path.insert(0, str(p))

import merge_adapter as M                              # noqa: E402

torch = pytest.importorskip("torch")
storch = pytest.importorskip("safetensors.torch")


def _merge_folder(path, names=("model.language_model.layers.0.w", "lm_head.weight")):
    path.mkdir(parents=True, exist_ok=True)
    storch.save_file({n: torch.ones(2, 2) * i for i, n in enumerate(names)}, str(path / "model.safetensors"))
    for name in ("config.json", "tokenizer_config.json"):
        (path / name).write_text("{}")
    return path


def _adapter(path, weights=b"adapter weights", config='{"r": 16, "lora_alpha": 32}'):
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_model.safetensors").write_bytes(weights)
    (path / "adapter_config.json").write_text(config)
    return path


def test_the_rename_replaces_the_file_whole_and_the_read_back_sees_it(tmp_path):
    out = _merge_folder(tmp_path / "merged")
    assert M.check_merge(out) == ["1 tensors still named model.language_model.*"]
    assert M.vllm_names(out) == 2
    assert M.check_merge(out) == []
    assert sorted(p.name for p in out.iterdir()) == ["config.json", "model.safetensors", "tokenizer_config.json"]
    from safetensors import safe_open
    with safe_open(str(out / "model.safetensors"), "pt") as f:
        assert sorted(f.keys()) == ["lm_head.weight", "model.layers.0.w"]
        assert float(f.get_tensor("model.layers.0.w")[0, 0]) == 0.0      # values unchanged


def test_a_truncated_or_incomplete_merge_fails_the_read_back(tmp_path):
    out = _merge_folder(tmp_path / "merged", names=("model.layers.0.w",))
    data = (out / "model.safetensors").read_bytes()
    (out / "model.safetensors").write_bytes(data[:-4])
    assert M.check_merge(out)[0].startswith("model.safetensors does not open")
    (out / "tokenizer_config.json").unlink()
    assert M.check_merge(out) == ["missing tokenizer_config.json"]


def test_a_finished_merge_is_reused_only_for_the_same_adapter_weights(tmp_path):
    adapter = _adapter(tmp_path / "best")
    out = _merge_folder(tmp_path / "merged", names=("model.layers.0.w",))
    want = {"hf_id": "org/base", "revision": "abc", "adapter": str(adapter),
            "adapter_sha256": M.adapter_digest(adapter)}
    (out / "merge.json").write_text(json.dumps(dict(want, tensor_names=M.TENSOR_NAMES)))
    assert M.reuse_problem(out, want) == ""
    # the same path, rewritten by a later run: the merge is of the old weights
    _adapter(adapter, b"retrained")
    again = dict(want, adapter_sha256=M.adapter_digest(adapter))
    assert "adapter_sha256" in M.reuse_problem(out, again)
    # a marker from before the digest was recorded cannot vouch for any weights
    (out / "merge.json").write_text(json.dumps({k: v for k, v in want.items() if k != "adapter_sha256"}))
    assert "adapter_sha256 None" in M.reuse_problem(out, want)


def test_the_same_weights_under_another_configuration_are_another_merge(tmp_path):
    """The fingerprint covered the tensors and not how they are applied: with lora_alpha
    doubled in the same folder it did not change, and the old merge was reused."""
    adapter = _adapter(tmp_path / "best")
    out = _merge_folder(tmp_path / "merged", names=("model.layers.0.w",))
    want = {"hf_id": "org/base", "revision": "abc", "adapter": str(adapter), "adapter_sha256": M.adapter_digest(adapter),
            "adapter_config_sha256": M.adapter_config_digest(adapter)}
    (out / "merge.json").write_text(json.dumps(dict(want, tensor_names=M.TENSOR_NAMES)))
    assert M.reuse_problem(out, want) == ""
    _adapter(adapter, config='{"r": 16, "lora_alpha": 64}')
    assert M.adapter_digest(adapter) == want["adapter_sha256"]
    again = dict(want, adapter_config_sha256=M.adapter_config_digest(adapter))
    assert "adapter_config_sha256" in M.reuse_problem(out, again)
    src = (HERE / "merge_adapter.py").read_text(encoding="utf-8")
    assert '"adapter_config_sha256": adapter_config_digest(args.adapter)}' in src


def test_serve_refuses_a_marker_without_the_rename():
    src = (HERE / "serve.sh").read_text(encoding="utf-8")
    assert "grep -q '\"tensor_names\"' \"$WEIGHTS/merge.json\"" in src
    merge = (HERE / "merge_adapter.py").read_text(encoding="utf-8")
    # the marker is the last thing a merge writes: after the rename and its read-back
    assert merge.index("    vllm_names(out)\n") < merge.index("problems = check_merge(out)") \
        < merge.index('(out / "merge.json").write_text(')
