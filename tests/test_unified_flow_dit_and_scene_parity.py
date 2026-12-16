"""Tests for UnifiedFlowDiT (lucia-diffusion) config, non-zero GPU launch safety, Scene Bucketing, and 4-card parity."""
from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

import geolip_anima_trainer as anima
from geolip_anima_trainer import config as C
from geolip_anima_trainer import launch as L
from geolip_anima_trainer import parity_runner as P
from geolip_anima_trainer import scene_buckets as S


def _fake_fork_pipe(tmp_path: Path) -> Path:
    """Create a fake AbstractEyes diffusion-pipe fork checkout with unified_flow_dit & previews."""
    dp = tmp_path / "external" / "diffusion-pipe"
    (dp / "models").mkdir(parents=True)
    (dp / "utils").mkdir(parents=True)
    (dp / "train.py").write_text("# fake\n", encoding="utf-8")
    (dp / "models" / "unified_flow_dit.py").write_text("# fake\n", encoding="utf-8")
    (dp / "utils" / "previews.py").write_text("# fake\n", encoding="utf-8")
    return tmp_path


def test_unified_flow_dit_config_round_trip_and_validation(tmp_path: Path):
    model = anima.unified_flow_dit_model(
        "AbstractPhil/unified-flow-dit-base-coco512-lucia2b-c007",
        text_encoder_lora="AbstractPhil/lucia-2b-v1.2",
        mask_experts=[
            {"name": "face", "mask_domain": "face", "layer_indices": [8, 9, 10, 11], "member_dropout": 0.25},
        ],
    )
    model.mask_expert_dtype = "float32"
    model.use_mask_governed_loss = True
    model.mask_loss_domain_weights = {"face": 2.0}
    model.mask_loss_min_domain_tokens = 4.0
    model.save_mask_experts_only = True
    cfg = C.TrainConfig(
        run=C.RunConfig(
            output_dir=str(tmp_path / "runs" / "ufd"),
            epochs=2,
            max_steps=400,
            seed=42,
            lr_scheduler="cosine",
            phema_gammas=[4.0, 8.0, 16.0],
            deterministic_parity_rng=True,
            communication_data_type="float32",
            micro_batch_size_per_gpu=4,
            gradient_accumulation_steps=4,
            pipeline_stages=1,
        ),
        model=model,
        adapter=C.AdapterConfig(
            rank=32, alpha=32.0, dtype="float32",
            exclude_modules=["patch_in", "patch_out"],
        ),
        optimizer=C.preset_optimizer(model),
        dataset=C.DatasetConfig(
            resolutions=[512],
            scene_batch_mode="homogeneous",
            reshuffle_each_epoch=True,
            bucket_manifest=str(tmp_path / "scene_manifest.parquet"),
            cache_backend="parquet",
            directories=[
                C.DirectoryConfig(
                    type="parquet",
                    parquet_files="/workspace/datasets/mega_liminal/*.parquet",
                    image_column="image",
                    caption_column="caption",
                    caption_format="text",
                    cache_root="/content/cache/mega_liminal",
                )
            ],
        ),
        samples=C.SamplesConfig(prompts=["an empty neon hallway"], width=512, height=512, steps=20, cfg=5.0, shift=2.5),
    )

    lora_path, ds_path = C.render_train_toml(cfg, tmp_path / "cfg")
    parsed_lora = tomllib.loads(lora_path.read_text(encoding="utf-8"))
    parsed_ds = tomllib.loads(ds_path.read_text(encoding="utf-8"))

    assert parsed_lora["model"]["type"] == "unified_flow_dit"
    assert parsed_lora["model"]["dtype"] == "float32"
    assert parsed_lora["model"]["autocast_dtype"] == "bfloat16"
    assert parsed_lora["model"]["x0_weight"] == 0.25
    assert parsed_lora["model"]["mask_experts"][0]["name"] == "face"
    assert parsed_lora["model"]["mask_expert_dtype"] == "float32"
    assert parsed_lora["model"]["use_mask_governed_loss"] is True
    assert parsed_lora["model"]["mask_loss_domain_weights"] == {"face": 2.0}
    assert parsed_lora["model"]["save_mask_experts_only"] is True
    assert parsed_lora["deterministic_parity_rng"] is True
    assert parsed_lora["communication_data_type"] == "float32"
    assert parsed_lora["optimizer"]["type"] == "muon_adam_readout"
    assert parsed_lora["optimizer"]["muon_lr"] == 6e-4
    assert parsed_lora["phema"]["gammas"] == [4.0, 8.0, 16.0]
    assert parsed_lora["max_steps"] == 400 and parsed_lora["seed"] == 42
    assert parsed_ds["scene_batch_mode"] == "homogeneous"
    assert parsed_ds["reshuffle_each_epoch"] is True
    assert parsed_ds["directory"][0]["type"] == "parquet"

    loaded = C.load_train_config(lora_path, ds_path)
    assert loaded.model.type == "unified_flow_dit"
    assert loaded.model.autocast_dtype == "bfloat16"
    assert loaded.model.mask_expert_dtype == "float32"
    assert loaded.model.use_mask_governed_loss is True
    assert loaded.model.mask_loss_domain_weights == {"face": 2.0}
    assert loaded.model.save_mask_experts_only is True
    assert loaded.run.deterministic_parity_rng is True
    assert loaded.run.communication_data_type == "float32"
    assert loaded.run.phema_gammas == [4.0, 8.0, 16.0]
    assert loaded.run.max_steps == 400 and loaded.run.seed == 42
    assert loaded.optimizer.muon_lr == 6e-4
    assert loaded.adapter is not None and loaded.adapter.alpha == 32.0
    assert loaded.dataset.scene_batch_mode == "homogeneous"
    assert loaded.dataset.directories[0].type == "parquet"

    # Bad scene_batch_mode and Anima-only llm_adapter_lr must fail validation
    bad = C.load_train_config(lora_path, ds_path)
    bad.dataset.scene_batch_mode = "bogus"
    with pytest.raises(C.ConfigError, match="scene_batch_mode"):
        C.validate(bad)
    bad.dataset.scene_batch_mode = "mixed"
    bad.model.llm_adapter_lr = 1e-6
    with pytest.raises(C.ConfigError, match="no LLM adapter"):
        C.validate(bad)


def test_nonzero_gpu_ids_do_not_clobber_cuda_visible_devices_and_forward_port(tmp_path: Path):
    root = _fake_fork_pipe(tmp_path)
    lora = tmp_path / "ufd.toml"
    lora.write_text(
        "pipeline_stages = 1\nmicro_batch_size_per_gpu = 4\ngradient_accumulation_steps = 4\n"
        "[model]\ntype = 'unified_flow_dit'\n",
        encoding="utf-8",
    )

    # Non-zero single GPU pin (GPU 2): MUST NOT set CUDA_VISIBLE_DEVICES=2 alongside --include localhost:2
    p2 = L.build_plan(config_toml=lora, repo_root=root, gpu_ids=[2], master_port=29512, safe_multigpu_env=True)
    argv2 = p2.argv()
    env2 = p2.env_prefix()
    assert "--include" in argv2 and "localhost:2" in argv2
    assert "--master_port=29512" in argv2
    assert "--master_port" in argv2 and "29512" in argv2
    assert "CUDA_VISIBLE_DEVICES" not in env2
    assert env2["MASTER_PORT"] == "29512"
    assert env2["OMP_NUM_THREADS"] == "8"
    assert env2["NCCL_P2P_DISABLE"] == "1"

    # Contiguous from 0 (GPUs 0..3): CUDA_VISIBLE_DEVICES=0,1,2,3 stays set
    p03 = L.build_plan(config_toml=lora, repo_root=root, gpu_ids=[0, 1, 2, 3], master_port=29515)
    assert p03.env_prefix()["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"

    # Upstream checkout without models/unified_flow_dit.py must refuse loudly
    (root / "external" / "diffusion-pipe" / "models" / "unified_flow_dit.py").unlink()
    with pytest.raises(L.DiffusionPipeNotFound, match="models/unified_flow_dit.py"):
        L.build_plan(config_toml=lora, repo_root=root, gpu_ids=[0])


def test_four_card_parity_suite_effective_batch_and_isolation(tmp_path: Path):
    root = _fake_fork_pipe(tmp_path)
    model = anima.unified_flow_dit_model("AbstractPhil/lucia-diffusion-c007")
    base = C.TrainConfig(
        run=C.RunConfig(
            output_dir=str(tmp_path / "base"),
            epochs=1,
            max_steps=200,
            micro_batch_size_per_gpu=4,
            gradient_accumulation_steps=4,
            pipeline_stages=1,
            phema_gammas=[4.0, 8.0],
        ),
        model=model,
        adapter=C.AdapterConfig(rank=32, dtype="float32"),
        optimizer=C.preset_optimizer(model),
        dataset=C.DatasetConfig(
            resolutions=[512],
            directories=[C.DirectoryConfig(path="/workspace/datasets/mega_liminal")],
        ),
    )

    suite = P.build_four_card_parity_suite(
        base,
        suite_root=tmp_path / "parity",
        manifest_path=tmp_path / "manifest.parquet",
        repo_root=root,
        base_port=29600,
        seed=77,
    )

    # Cache plan uses GPU 0 and --cache_only
    assert "--cache_only" in suite.cache_plan.plan.argv()
    assert suite.cache_plan.plan.gpu_ids == (0,)

    # 4 single-card arms have disjoint GPUs, disjoint ports, disjoint logs, exact effective batch 16
    assert len(suite.single_card_arms) == 4
    gpu_sets = [a.plan.gpu_ids for a in suite.single_card_arms]
    ports = [a.plan.master_port for a in suite.single_card_arms]
    logs = [a.log_path for a in suite.single_card_arms]
    assert gpu_sets == [(0,), (1,), (2,), (3,)]
    assert len(set(ports)) == 4 and suite.cache_plan.plan.master_port not in ports
    assert len(set(logs)) == 4
    for a in suite.single_card_arms:
        assert a.plan.effective_batch == 16
        assert "--trust_cache" in a.plan.argv()

    # 4-card DDP arm matches effective batch 16 exactly (micro=4 * grad_accum=1 * dp=4)
    assert suite.ddp_arm.plan.gpu_ids == (0, 1, 2, 3)
    assert suite.ddp_arm.plan.dp_size == 4
    assert suite.ddp_arm.plan.gradient_accumulation_steps == 1
    assert suite.ddp_arm.plan.effective_batch == 16
    assert suite.ddp_arm.plan.master_port not in ports

    # Ledger gate evaluator: passes when within tol & speedup, fails when regressed
    ok = P.compare_parity_ledgers(
        {"step1_loss": 0.4123, "final_loss": 0.210, "mean_step_sec": 1.60},
        {"step1_loss": 0.4125, "final_loss": 0.212, "mean_step_sec": 0.45},
    )
    assert ok["all_passed"] is True and ok["speedup_factor"] > 3.5

    bad = P.compare_parity_ledgers(
        {"step1_loss": 0.4123, "final_loss": 0.210, "mean_step_sec": 1.60},
        {"step1_loss": 0.4250, "final_loss": 0.240, "mean_step_sec": 1.20},
    )
    assert bad["all_passed"] is False
    assert bad["gates"]["step1_loss_parity_pass"] is False
    assert bad["gates"]["throughput_speedup_pass"] is False


def test_scene_manifest_summary_roundtrip(tmp_path: Path):
    # Test summarize_scene_manifest directly on a JSON manifest (works without diffusion-pipe checkout)
    manifest = tmp_path / "scene_manifest.json"
    manifest.write_text(
        '{"rows": ['
        '{"key": "a.png", "bucket": "corridor_dim_empty", "num_repeats": 2, "complexity_tier": "minimal", "depth_layout": "deep_corridor"},'
        '{"key": "b.png", "bucket": "pool_indoor_tile", "num_repeats": 3, "complexity_tier": "simple", "depth_layout": "interior"}'
        ']}',
        encoding="utf-8",
    )
    rep = S.summarize_scene_manifest(manifest)
    assert rep["num_rows"] == 2 and rep["num_buckets"] == 2 and rep["effective_samples"] == 5
    assert rep["complexity_tiers"] == {"minimal": 1, "simple": 1}
