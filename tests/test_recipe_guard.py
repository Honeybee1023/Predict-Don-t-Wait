"""Unit tests for training recipe guards in scripts/train_track1a_v2_balancing.py.

Uses AST extraction of `SUPPORTED_K_QUANT_MODES`, `validate_recipe_specs`, and the
pure-Python suite builders so the test runs locally without heavy GPU/numpy deps.
"""

import ast
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "train_track1a_v2_balancing.py"

_TARGET_FUNCS = {
    "validate_recipe_specs",
    "build_wave7_wgmma_v3_relu_s3_lab_specs",
    "build_wave7_wgmma_v3_relu_s3_polish_specs",
    "build_wave8b_direct_qk_reglu_s3_lab_specs",
    "build_wave8b_direct_qk_reglu_s3_polish_specs",
    "build_wave8c_reglu_fair_and_dirqk_scale_s3_lab_specs",
    "build_wave8c_reglu_fair_and_dirqk_scale_s3_polish_specs",
    "build_wave9_balancing_ablation_s3_lab_specs",
    "build_poster_clean_r_shift_ablation_specs",
}


def _load_pure_symbols():
    src = _SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_SCRIPT_PATH))
    ns = {"Dict": Dict, "List": List, "Tuple": Tuple}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "SUPPORTED_K_QUANT_MODES":
                    mod = ast.Module(body=[node], type_ignores=[])
                    exec(compile(mod, str(_SCRIPT_PATH), "exec"), ns)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "SUPPORTED_K_QUANT_MODES":
            mod = ast.Module(body=[node], type_ignores=[])
            exec(compile(mod, str(_SCRIPT_PATH), "exec"), ns)
        elif isinstance(node, ast.FunctionDef) and node.name in _TARGET_FUNCS:
            mod = ast.Module(body=[node], type_ignores=[])
            exec(compile(mod, str(_SCRIPT_PATH), "exec"), ns)
    return ns


_NS = _load_pure_symbols()
validate_recipe_specs = _NS["validate_recipe_specs"]


def test_reglu_leaky_guard_flags_exploit():
    warns = validate_recipe_specs(
        [
            {
                "name": "bad_leaky_reglu",
                "key_dim": 32,
                "heads_per_group": 8,
                "activation": "reglu",
                "w_bias_init": 0.025,
                "relu_leaky_steps": 80,
                "relu_leaky_slope": 0.05,
                "k_quant_mode": "none",
                "adapter_type": "direct_swiglu",
            }
        ]
    )
    assert any("leaky warmup" in w for w in warns)


def test_reglu_scale_guard_flags_large_w_bias_init():
    warns = validate_recipe_specs(
        [
            {
                "name": "bad_scale_reglu",
                "key_dim": 32,
                "heads_per_group": 8,
                "activation": "reglu",
                "w_bias_init": 0.25,
                "relu_leaky_steps": 0,
                "relu_leaky_slope": 0.0,
                "k_quant_mode": "none",
                "adapter_type": "direct_swiglu",
            }
        ]
    )
    assert any("w_bias_init" in w for w in warns)


def test_reglu_clean_recipe_passes_without_warnings():
    warns = validate_recipe_specs(
        [
            {
                "name": "good_reglu",
                "key_dim": 32,
                "heads_per_group": 8,
                "activation": "reglu",
                "w_bias_init": 0.025,
                "relu_leaky_steps": 0,
                "relu_leaky_slope": 0.0,
                "k_quant_mode": "none",
                "adapter_type": "direct_swiglu",
            }
        ]
    )
    assert warns == []


@pytest.mark.parametrize(
    "field,bad_val",
    [
        ("k_quant_mode", "int4_sym_per_layer"),
        ("activation", "geglu_invalid"),
        ("adapter_type", "bad_adapter"),
    ],
)
def test_invalid_enum_raises_value_error(field, bad_val):
    spec = {
        "name": "bad_enum",
        "key_dim": 32,
        "heads_per_group": 8,
        "activation": "relu",
        "w_balance_reg": 0.02,
        "k_quant_mode": "none",
        "adapter_type": "direct_swiglu",
    }
    spec[field] = bad_val
    with pytest.raises(ValueError, match="RECIPE_GUARD"):
        validate_recipe_specs([spec])


def test_wave7_and_wave8b_suites_have_valid_enums():
    for name in (
        "build_wave7_wgmma_v3_relu_s3_lab_specs",
        "build_wave7_wgmma_v3_relu_s3_polish_specs",
        "build_wave8b_direct_qk_reglu_s3_lab_specs",
        "build_wave8b_direct_qk_reglu_s3_polish_specs",
    ):
        specs = _NS[name]()
        assert len(specs) == 6
        validate_recipe_specs(specs)

    for name in (
        "build_wave8c_reglu_fair_and_dirqk_scale_s3_lab_specs",
        "build_wave8c_reglu_fair_and_dirqk_scale_s3_polish_specs",
    ):
        specs = _NS[name]()
        assert len(specs) == 6
        assert validate_recipe_specs(specs) == []

    w9_specs = _NS["build_wave9_balancing_ablation_s3_lab_specs"]()
    assert len(w9_specs) == 8
    assert validate_recipe_specs(w9_specs) == []

    rs_specs = _NS["build_poster_clean_r_shift_ablation_specs"]()
    assert len(rs_specs) == 14
    assert validate_recipe_specs(rs_specs) == []
    assert sorted(
        s["heads_per_group"]
        for s in rs_specs
        if s["activation"] == "lse" and s["input_shift"] == 4
    ) == [1, 2, 4, 8, 16]
    assert sorted(
        s["input_shift"]
        for s in rs_specs
        if s["activation"] == "lse" and s["heads_per_group"] == 2
    ) == [0, 1, 2, 3, 4]
    assert all(s["key_dim"] == 128 and s["rope_dim"] == 64 for s in rs_specs)


def test_invalid_contrib_balance_mode_raises():
    with pytest.raises(ValueError, match="contrib_balance_mode"):
        validate_recipe_specs(
            [
                {
                    "name": "bad_contrib_mode",
                    "key_dim": 32,
                    "heads_per_group": 8,
                    "activation": "relu",
                    "contrib_balance_reg": 0.02,
                    "contrib_balance_mode": "cosine_invalid",
                    "k_quant_mode": "none",
                    "adapter_type": "direct_swiglu",
                }
            ]
        )


def _load_sparse_pull_blocks_guard():
    sparse_path = (
        Path(__file__).resolve().parents[1]
        / "sparseattn"
        / "decode"
        / "sglang_qwen38_sparse.py"
    )
    src = sparse_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(sparse_path))
    from typing import Optional

    ns = {"Optional": Optional}
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "_warn_if_pull_blocks_exceeds_green_ar_sms"
        ):
            mod = ast.Module(body=[node], type_ignores=[])
            exec(compile(mod, str(sparse_path), "exec"), ns)
            return ns[node.name]
    raise AssertionError("_warn_if_pull_blocks_exceeds_green_ar_sms not found")


def test_pull_blocks_exceeds_green_ar_sms_warns_only_when_oversubscribed(capsys):
    guard = _load_sparse_pull_blocks_guard()
    assert guard(32, 32) is None
    assert guard(16, 32) is None
    assert guard(64, 0) is None
    assert capsys.readouterr().out == ""

    msg = guard(64, 16)
    assert msg is not None
    assert "ar_pull_blocks=64" in msg
    assert "AR Green Context SMs=16" in msg
    assert msg in capsys.readouterr().out
