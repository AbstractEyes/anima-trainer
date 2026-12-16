"""Tests for Lever 3 (IDF Token-Weighted Gradient Balancer) & Lever 4 (Masked Abstention) in anima-trainer."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

import geolip_anima_trainer as anima


_DP_REPO = Path(__file__).resolve().parents[2] / "diffusion-pipe"


def _sample_corpus():
    keys = [f"k_{i:02d}" for i in range(15)]
    captions = [
        "a brown dog on green grass in a sunny park",
        "a white dog on green grass in a sunny park",
        "a black dog on green grass in a sunny park",
        "a brown cat on green grass in a sunny park",
        "a white cat on green grass in a sunny park",
        "a brown dog near green grass in a park",
        "a red bicycle beside a stone brick wall",
        "a blue bicycle beside a wooden fence",
        "a silver train crossing an iron railway bridge",
        "a yellow tram on a cobblestone street",
        "a sailboat across turquoise harbor water",
        "an iridescent pangolin beneath bioluminescent stalactites",
        "a brass astrolabe atop parchment cartography",
        "a glassblower shaping molten cobalt amphora inside crucible",
        "a vintage harpsichord adorned with gilded baroque marquetry",
    ]
    return keys, captions


def _base_ufd_cfg(tmp_path: Path) -> anima.TrainConfig:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    model = anima.unified_flow_dit_model(
        "AbstractPhil/unified-flow-dit-base-coco512-lucia2b",
        trunk_lr=0.0,
        use_mask_governed_loss=True,
        use_sample_weights=True,
        abstention_weight=1.0,
        abstention_mode="per_member",
        abstention_min_outside_tokens=2.0,
        mask_loss_domain_weights={"face": 2.0, "body": 1.0},
        mask_experts=[
            {"name": "face", "mask_domain": "face", "layer_indices": [1, 2], "num_heads": 4},
            {"name": "body", "mask_domain": "body", "layer_indices": [1, 2], "num_heads": 4},
        ],
    )
    return anima.TrainConfig(
        run=anima.RunConfig(
            output_dir=str(tmp_path / "out"),
            epochs=1,
            micro_batch_size_per_gpu=2,
            gradient_accumulation_steps=4,
            pipeline_stages=1,
            seed=42,
        ),
        model=model,
        adapter=None,
        optimizer=anima.preset_optimizer(model),
        dataset=anima.DatasetConfig(
            resolutions=[512],
            directories=[anima.DirectoryConfig(path=str(data_dir), num_repeats=1)],
        ),
    )


def test_config_roundtrip_and_validation_for_lever3_and_lever4(tmp_path: Path):
    cfg = _base_ufd_cfg(tmp_path)
    lora_p, ds_p = anima.render_train_toml(cfg, tmp_path / "rendered")
    raw = tomllib.loads(lora_p.read_text(encoding="utf-8"))
    assert raw["model"]["use_sample_weights"] is True
    assert raw["model"]["abstention_weight"] == pytest.approx(1.0)
    assert raw["model"]["abstention_mode"] == "per_member"
    assert raw["model"]["abstention_min_outside_tokens"] == pytest.approx(2.0)

    loaded = anima.load_train_config(lora_p, ds_p)
    assert loaded.model.use_sample_weights is True
    assert loaded.model.abstention_weight == pytest.approx(1.0)
    assert loaded.model.abstention_mode == "per_member"
    assert loaded.model.abstention_min_outside_tokens == pytest.approx(2.0)

    # Overrides
    ov = anima.apply_overrides(cfg, abstention_weight=2.0, abstention_mode="union", use_sample_weights=False)
    assert ov.model.abstention_weight == pytest.approx(2.0)
    assert ov.model.abstention_mode == "union"
    assert ov.model.use_sample_weights is False

    # Validation guards
    with pytest.raises(anima.ConfigError, match="abstention_weight"):
        anima.apply_overrides(cfg, abstention_weight=-0.5)
    with pytest.raises(anima.ConfigError, match="abstention_mode"):
        anima.apply_overrides(cfg, abstention_mode="invalid_mode")

    bad_pp = anima.TrainConfig(
        run=anima.RunConfig(output_dir=str(tmp_path / "pp"), pipeline_stages=2),
        model=cfg.model,
        adapter=None,
        optimizer=cfg.optimizer,
        dataset=cfg.dataset,
    )
    with pytest.raises(anima.ConfigError, match="pipeline_stages == 1"):
        anima.validate(bad_pp)


def _linked_repo_root(tmp_path: Path) -> Path:
    root = tmp_path / "repo_root"
    ext = root / "external"
    ext.mkdir(parents=True, exist_ok=True)
    link = ext / "diffusion-pipe"
    if not link.exists():
        link.symlink_to(_DP_REPO)
    return root


def test_build_idf_manifest_and_ablation_suites(tmp_path: Path):
    keys, captions = _sample_corpus()
    repo_root = _linked_repo_root(tmp_path)
    manifest_p = tmp_path / "idf_beta05.json"
    info = anima.build_idf_manifest(
        anima.IDFBalancerConfig(
            source_path="",
            out_manifest=str(manifest_p),
            beta=0.5,
            control_mode="true",
            save_idf_sidecar=True,
        ),
        repo_root=repo_root,
        keys=keys,
        captions=captions,
    )
    assert Path(info["out_manifest"]).is_file()
    assert Path(info["idf_sidecar"]).is_file()
    assert info["stats"]["weight_mean"] == pytest.approx(1.0, abs=1e-6)
    sidecar = json.loads(Path(info["idf_sidecar"]).read_text(encoding="utf-8"))
    assert "idf_table" in sidecar and len(sidecar["quintile_thresholds"]) == 4

    base = _base_ufd_cfg(tmp_path)

    # 1. Lever 4 abstention ablation suite (4 arms: off, lam1, lam2, wrong_mask)
    l4 = anima.build_abstention_ablation_suite(
        base,
        suite_root=tmp_path / "suite_l4",
        repo_root=repo_root,
        abstention_mode="per_member",
        lambdas=(0.0, 1.0, 2.0),
        include_wrong_mask=True,
    )
    assert [a.name for a in l4.arms] == ["abst_off", "abst_lam1", "abst_lam2", "abst_wrong_mask"]
    wm_toml = tomllib.loads(l4.arms[-1].lora_toml.read_text(encoding="utf-8"))
    assert wm_toml["model"]["abstention_weight"] == pytest.approx(1.0)
    assert all(e["mask_mode"] == "wrong_mask" for e in wm_toml["model"]["mask_experts"])
    assert len({a.plan.master_port for a in l4.arms}) == 4

    # 2. Lever 3 IDF balancer suite (5 arms: beta0_ref, beta0_repeat, beta0p5, beta1, shuffled)
    l3 = anima.build_idf_ablation_suite(
        base,
        suite_root=tmp_path / "suite_l3",
        keys=keys,
        captions=captions,
        repo_root=repo_root,
    )
    assert [a.name for a in l3.arms] == [
        "idf_beta0_ref",
        "idf_beta0_repeat",
        "idf_beta0p5",
        "idf_beta1",
        "idf_shuffled",
    ]
    assert len(l3.manifests) == 5
    # Noise-bar repeat gets seed + 1
    ref_cfg = tomllib.loads(l3.arms[0].lora_toml.read_text(encoding="utf-8"))
    rep_cfg = tomllib.loads(l3.arms[1].lora_toml.read_text(encoding="utf-8"))
    assert rep_cfg["seed"] == ref_cfg["seed"] + 1

    # 3. Combined 2x2 suite
    s2x2 = anima.build_2x2_balancing_suite(
        base,
        suite_root=tmp_path / "suite_2x2",
        keys=keys,
        captions=captions,
        repo_root=repo_root,
        abstention_weight=1.0,
        idf_beta=0.5,
    )
    assert [a.name for a in s2x2.arms] == [
        "cell_00_off_off",
        "cell_10_abst_only",
        "cell_01_idf_only",
        "cell_11_both",
        "cell_00_repeat",
    ]


def test_lever4_and_lever3_quantitative_gates():
    # Lever 4 abstention gate: pass + fail cases
    base_m = {"outside_drift_l2": 0.40, "inside_focal_mse": {"face": 0.25, "body": 0.30}}
    good_m = {
        "outside_drift_l2": 0.08,
        "inside_focal_mse": {"face": 0.253, "body": 0.298},
        "write_erank": 12.0,
        "snap_out_max_diff": 0.0,
    }
    wrong_m = {"write_erank": 4.0}
    res_ok = anima.evaluate_abstention_gate(good_m, base_m, noise_bar=0.01, wrong_mask_metrics=wrong_m)
    assert res_ok["passed"] is True
    assert res_ok["outside_drift_ratio"] == pytest.approx(0.20)
    assert res_ok["snap_out_exact"] is True

    # Fail when inside focal loss rises above noise_bar
    bad_in = dict(good_m, inside_focal_mse={"face": 0.29, "body": 0.30})
    assert anima.evaluate_abstention_gate(bad_in, base_m, noise_bar=0.01)["passed"] is False

    # Fail when snap_out_max_diff > 0
    bad_snap = dict(good_m, snap_out_max_diff=1e-4)
    assert anima.evaluate_abstention_gate(bad_snap, base_m, noise_bar=0.01)["passed"] is False

    # Lever 3 IDF gate with automatic noise_bar from repeat
    b0_ref = {"overall": 0.500, "rare_fifth": 0.620, "common_fifth": 0.410}
    b0_rep = {"overall": 0.504, "rare_fifth": 0.625, "common_fifth": 0.413}  # noise_bar = 0.005
    cand = {"overall": 0.488, "rare_fifth": 0.585, "common_fifth": 0.412}
    shuf = {"overall": 0.502, "rare_fifth": 0.618, "common_fifth": 0.415}
    g3 = anima.evaluate_idf_balancer_gate(
        cand,
        b0_ref,
        baseline_beta0_repeat_bands=b0_rep,
        shuffled_bands=shuf,
        repo_root=_DP_REPO,
    )
    assert g3["passed"] is True
    assert g3["noise_bar"] == pytest.approx(0.005)
