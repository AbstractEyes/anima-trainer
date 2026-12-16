#!/usr/bin/env python3
"""
api.py — the public Python API for geolip_anima_trainer.

Thin wrappers over the bridge scripts (download / inspect / export / build), the
diffusion-pipe orchestrator (cache / train), the environment doctor, and the config
"elemental construction" engine. The wrappers IMPORT the existing functions rather
than duplicating them, so there is a single source of truth for every behavior.

    import geolip_anima_trainer as anima
    paths = anima.download_models("models/anima", base="base-v1.0")
    info  = anima.inspect_source("AbstractPhil/diffusion-pretrain-set-ft1", "qwen_90k")
    cfg   = anima.single_concept_preset("datasets/anima_qwen90k/qwen_90k",
                                        output_dir="runs/anima", model=anima.ModelConfig(**paths.__dict__))
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import logging

from . import balancing as _balancing
from . import build_multiconcept_dataset as _build
from . import download_anima as _dl
from . import download_sana as _dl_sana
from . import hf_to_diffusion_pipe as _bridge
from . import launch as _launch
from . import parity_runner as _parity
from . import scene_buckets as _scenes
from . import subject_buckets as _subjects

log = logging.getLogger("anima.api")
from .config import (  # re-exported "elemental construction" surface
    ABSTENTION_MODES, MODEL_TYPES, SCENE_BATCH_MODES, AdapterConfig, ConfigError, DatasetConfig,
    DirectoryConfig, ModelConfig, OptimizerConfig, RunConfig, SamplesConfig, TrainConfig,
    apply_overrides, load_dataset_config, load_train_config,
    multi_concept_preset, preset_optimizer, rebalance, render_dataset_toml, render_lora_toml,
    render_train_toml, single_concept_preset, sweep, unified_flow_dit_model, validate, validate_bridge,
)
from .doctor import DoctorReport, doctor

# Bridge configs re-exported under disambiguated names.
ExportConfig = _bridge.BridgeConfig
DatasetTomlConfig = _build.BaseConfig
SubjectBucketConfig = _subjects.SubjectBucketConfig
CaptionMode = _subjects.CaptionMode
SceneBucketConfig = _scenes.SceneBucketConfig
build_scene_manifest = _scenes.build_scene_manifest
summarize_scene_manifest = _scenes.summarize_scene_manifest
IDFBalancerConfig = _balancing.IDFBalancerConfig
AblationSuite = _balancing.AblationSuite
build_idf_manifest = _balancing.build_idf_manifest
build_abstention_ablation_suite = _balancing.build_abstention_ablation_suite
build_idf_ablation_suite = _balancing.build_idf_ablation_suite
build_2x2_balancing_suite = _balancing.build_2x2_balancing_suite
evaluate_abstention_gate = _balancing.evaluate_abstention_gate
evaluate_idf_balancer_gate = _balancing.evaluate_idf_balancer_gate
ParityArmSpec = _parity.ParityArmSpec
PlannedArm = _parity.PlannedArm
FourCardParitySuite = _parity.FourCardParitySuite
DEFAULT_FOUR_CARD_ARMS = _parity.DEFAULT_FOUR_CARD_ARMS
build_four_card_parity_suite = _parity.build_four_card_parity_suite
compare_parity_ledgers = _parity.compare_parity_ledgers
write_parity_report = _parity.write_parity_report

__all__ = [
    # config engine
    "ABSTENTION_MODES", "MODEL_TYPES", "SCENE_BATCH_MODES", "ModelConfig", "AdapterConfig",
    "OptimizerConfig", "RunConfig", "SamplesConfig", "DatasetConfig", "DirectoryConfig",
    "TrainConfig", "ConfigError",
    "load_train_config", "load_dataset_config", "render_train_toml",
    "render_lora_toml", "render_dataset_toml", "apply_overrides", "rebalance",
    "single_concept_preset", "multi_concept_preset", "preset_optimizer", "sweep",
    "unified_flow_dit_model", "validate", "validate_bridge",
    # bridge configs & scene/balancing/parity helpers
    "ExportConfig", "DatasetTomlConfig", "SubjectBucketConfig", "CaptionMode", "ModelPaths",
    "SceneBucketConfig", "build_scene_manifest", "summarize_scene_manifest",
    "IDFBalancerConfig", "AblationSuite", "build_idf_manifest",
    "build_abstention_ablation_suite", "build_idf_ablation_suite", "build_2x2_balancing_suite",
    "evaluate_abstention_gate", "evaluate_idf_balancer_gate",
    "ParityArmSpec", "PlannedArm", "FourCardParitySuite", "DEFAULT_FOUR_CARD_ARMS",
    "build_four_card_parity_suite", "compare_parity_ledgers", "write_parity_report",
    # operations
    "download_models", "download_sana", "sana_model",
    "inspect_source", "export_dataset", "export_subject_buckets",
    "build_dataset_toml", "build_mode_tomls", "cache", "cache_push", "cache_pull",
    "reconstruct_dataset", "prune_source_cache", "keepalive", "gpu_keepalive",
    "train", "train_before_after",
    "doctor", "DoctorReport", "WindowsTrainingRefused", "DiffusionPipeNotFound",
]

WindowsTrainingRefused = _launch.WindowsTrainingRefused
DiffusionPipeNotFound = _launch.DiffusionPipeNotFound


@dataclass
class ModelPaths:
    """The resolved local paths for the [model] block."""
    transformer_path: str
    vae_path: str
    llm_path: str


# =============================================================================
# 1. download
# =============================================================================
def download_models(dest: str | Path, base: str = "base-v1.0") -> ModelPaths:
    """Fetch the three Anima files via huggingface_hub. Returns resolved paths."""
    dest = Path(dest).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    base_file = f"split_files/diffusion_models/{_dl.BASE_CHOICES[base]}"
    return ModelPaths(
        transformer_path=_dl.fetch(base_file, dest),
        vae_path=_dl.fetch(_dl.VAE, dest),
        llm_path=_dl.fetch(_dl.TEXT_ENCODER, dest),
    )


def download_sana(dest: str | Path, variant: str = _dl_sana.DEFAULT_VARIANT) -> str:
    """Fetch one diffusers-format Sana checkpoint (precision variants skipped) into dest/<repo>.
    Returns the folder for ModelConfig(type='sana', diffusers_path=...); the dataset resolution
    is the variant's native size (_dl_sana.SANA_REPOS[variant][1])."""
    dest = Path(dest).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    return _dl_sana.fetch(_dl_sana.SANA_REPOS[variant][0], dest)


def sana_model(diffusers_path: str | Path, *, shift: float = 3.0) -> ModelConfig:
    """The [model] block for a Sana run (bf16; shift 3.0 = the checkpoints' own sampling shift).
    Needs the AbstractEyes diffusion-pipe fork (build_plan refuses a checkout without it)."""
    return ModelConfig(type="sana", diffusers_path=str(diffusers_path), shift=shift)


# =============================================================================
# 2. inspect (read-only probe)
# =============================================================================
def inspect_source(repo: str, config: str, *, split: str = "train",
                   n: int = 200, verbose: bool = False) -> dict:
    """Sample n rows from one HF config and return columns / caption fill rates /
    audit + age gate distributions. Wraps hf_to_diffusion_pipe.inspect."""
    cfg = ExportConfig(repo=repo, configs=[config], split=split)
    return _bridge.inspect(cfg, n, verbose=verbose)


# =============================================================================
# 3. export (stream parquet -> img + .txt dirs)
# =============================================================================
def export_dataset(cfg: "ExportConfig | None" = None, /, **overrides) -> dict:
    """Stream the configured HF configs into per-concept image+.txt folders.
    Accepts an ExportConfig and/or field overrides. Returns per-concept counts."""
    cfg = cfg or ExportConfig()
    if overrides:
        cfg = replace(cfg, **overrides)
    counts: dict = {}
    for ds_config in cfg.configs:
        _bridge.export_config(ds_config, cfg, counts)
    return counts


# =============================================================================
# 4. build dataset.toml
# =============================================================================
def build_dataset_toml(root: str | Path, out: str | Path,
                       cfg: "DatasetTomlConfig | None" = None, /, **overrides) -> Path:
    """Scan concept folders, balance num_repeats, write a dataset.toml (utf-8)."""
    cfg = cfg or DatasetTomlConfig()
    if overrides:
        cfg = replace(cfg, **overrides)
    root = Path(root).expanduser().resolve()
    concepts = _build.discover_concepts(root, cfg)
    if not concepts:
        raise FileNotFoundError(f"No concept subfolders with images under {root}")
    _build.compute_repeats(concepts, cfg)
    out = Path(out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_build.render_toml(concepts, cfg), encoding="utf-8")
    return out


# ---- 4b. subject-bucket export (columnar; JSON caption verbatim) ----------
def export_subject_buckets(cfg: "SubjectBucketConfig | None" = None, /, **overrides) -> dict:
    """Columnar extraction into subject buckets, training caption_vlm_json verbatim
    (+ caption_animetimm_json as a second sample when present). Returns a report dict
    (final bucket sizes, merge actions, caption stats)."""
    cfg = cfg or SubjectBucketConfig()
    if overrides:
        cfg = replace(cfg, **overrides)
    return _subjects.export_subject_buckets(cfg)


# =============================================================================
# 5/6. orchestration: cache + train (diffusion-pipe / deepspeed)
# =============================================================================
def cache(config_toml: str | Path, *, repo_root: str | Path | None = None,
          num_gpus: int = 1, gpu_ids: list[int] | None = None,
          regenerate: bool = False, dry_run: bool = False,
          progress: bool = False, progress_interval: float = 30.0,
          captions_per_image: int | None = None,
          log_path: str | Path | None = None, on_update=None,
          backup_repo: str | None = None, backup_interval: float = 1800.0,
          backup_token: str | None = None, backup_root: str | Path | None = None,
          trust_cache: bool = False):
    """Precache latents/text-embeds: deepspeed ... train.py --cache_only.

    progress=True attaches the cache_monitor: a live `[cache] done/total (%) ETA` line
    every progress_interval seconds (counted from the cache SQLite metadata.db). Pair with
    log_path to send diffusion-pipe's own output to a file so the progress line stays clean.

    backup_repo: an HF *dataset* repo to PERIODICALLY push the CACHE subtree to during the run
    — on every committed-record bump (a 10 GB shard just finalized = a new restorable
    checkpoint) or every backup_interval seconds, PLUS a guaranteed final push even if the run
    fails. So a Colab reset never loses more than the in-progress <=10 GB shard. The dataset
    itself must be frozen once to the same repo via cache_push(include_dataset=True).
    backup_root: the tree to push from (so the repo layout matches the freeze). For before_after
    pass the anima_subjects parent (e.g. SUBJECTS_ROOT) so vlm/ and animetimm/ caches land under
    the same repo root as the frozen dataset; default = the toml's own [[directory]] ancestor.
    trust_cache: pass --trust_cache so a restored cache's metadata loads without re-validation
    (faster, stabler resume); it does NOT bypass the latent fingerprint (DATA_ROOT must match)."""
    plan = _launch.build_plan(config_toml=config_toml, repo_root=repo_root,
                              num_gpus=num_gpus, gpu_ids=gpu_ids,
                              cache_only=True, regenerate_cache=regenerate,
                              trust_cache=trust_cache)

    pusher, composed = None, on_update
    if backup_repo and not dry_run:
        from . import cache_sync as _cs
        folder = Path(backup_root).expanduser() if backup_root else _cs.out_root_of(config_toml)
        composed, pusher = _cs.make_periodic_pusher(
            folder, backup_repo, token=backup_token,
            interval=backup_interval, user_on_update=on_update)

    monitor = None
    if (progress or backup_repo) and not dry_run:
        from . import cache_monitor as _cm
        dirs = _cm.dataset_dirs_from_toml(config_toml)
        monitor = _cm.make_monitor(
            cache_roots=_cm.cache_roots_for(dirs), dataset_dirs=dirs,
            captions_per_image=captions_per_image, interval=progress_interval,
            log_path=log_path, on_update=composed)
    try:
        return _launch.launch(plan, dry_run=dry_run, monitor=monitor, log_path=log_path)
    finally:
        if pusher is not None:      # final push even if the run failed (the "8h lost" case)
            from . import cache_monitor as _cm2
            with _cm2.gpu_keepalive():   # the subprocess has exited -> keep the GPU warm so the
                pusher()                  # final push doesn't run idle and get the pod reclaimed


def keepalive(*, interval: float = 60.0, deadline_s: float | None = None, gpu: bool = True,
              stop_file: str | Path | None = None, on_tick=None) -> dict:
    """Hold a cloud GPU pod alive AFTER caching (or any long job) so it isn't idle-reclaimed in
    the gap before training. cache()'s monitor only loops while the cache subprocess runs and
    exits the instant it finishes — leaving the GPU idle. Run this at the end of the cache cell:
    each tick keeps the GPU warm (a tiny CUDA op — the load-bearing signal) + keeps the kernel
    busy + prints a heartbeat. Interrupt the cell (■) to proceed to training, or bound it with
    deadline_s / stop_file. Covers RunPod / Lambda / generic Jupyter pods; NOT consumer Colab
    (browser-UI idle) or vast.ai spot (preemption). Returns {ticks, elapsed, stopped_by}; never
    raises (every I/O is guarded)."""
    from . import cache_monitor as _cm
    return _cm.keepalive(interval=max(float(interval), 1.0), deadline_s=deadline_s, gpu=gpu,
                         stop_file=stop_file, on_tick=on_tick)


def gpu_keepalive(*, interval: float = 20.0, gpu: bool = True):
    """Context manager: keep the GPU warm on a background daemon thread for a CPU/network-bound
    block (an HF cache push, a deepspeed relaunch) so a GPU-utilization idle-reclaimer can't kill
    the pod while no CUDA work runs. `with anima.gpu_keepalive(): anima.cache_push(...)`. Quiet;
    the thread never raises into the caller; stops on block exit. cache() already wraps its own
    final push in this — use it in a notebook to also bracket the explicit cache_push + the gap
    between phases."""
    from . import cache_monitor as _cm
    return _cm.gpu_keepalive(interval=max(float(interval), 1.0), gpu=gpu)


def cache_push(out_root_or_toml: str | Path, repo_id: str, *, token: str | None = None,
               include_dataset: bool = True, commit_message: str = "cache sync",
               dry_run: bool = False) -> str:
    """Push the cache + reconstruct index to an HF *dataset* repo (incremental). Accepts an out_root
    DIR or a dataset/lora toml (resolves the common-ancestor out_root). **Images and .txt are NEVER
    uploaded** — only `cache/anima/**` + `index.jsonl` (which carries the captions + bucket placement
    + source id/shard) so a fresh box rebuilds the images by columnar-refetching from the source
    parquet (cache_pull does this). Saves ~the entire image footprint on HF."""
    from . import cache_sync as _cs
    p = Path(out_root_or_toml).expanduser()
    folder = p if p.is_dir() else _cs.out_root_of(p)
    if folder is None:
        raise FileNotFoundError(f"could not resolve an out_root from {out_root_or_toml}")
    return _cs.sync_up(folder, repo_id, token=token, include_dataset=include_dataset,
                       commit_message=commit_message, dry_run=dry_run)


def cache_pull(out_root: str | Path, repo_id: str, *, token: str | None = None,
               reconstruct: bool = True, dry_run: bool = False) -> str:
    """Pull the cache + reconstruct INDEX from HF into a FIXED local out_root, then (reconstruct=True)
    rebuild the images byte-identically by columnar-refetching from the SOURCE parquet — the images
    are NOT stored on HF (they already exist there by id). Restore to the SAME absolute out_root every
    session: the cache fingerprint embeds absolute paths. Returns the local path."""
    from . import cache_sync as _cs
    local = _cs.sync_down(out_root, repo_id, token=token, dry_run=dry_run)
    if not dry_run and reconstruct and (Path(out_root).expanduser() / _subjects.INDEX_NAME).exists():
        _subjects.reconstruct_from_index(out_root, token=token)
    return local


def reconstruct_dataset(out_root: str | Path, *, token: str | None = None,
                        only_missing: bool = True, verify_sha: bool = False) -> dict:
    """Rebuild the extracted image tree from `<out_root>/index.jsonl` by columnar-refetching from the
    source parquet (no images stored on HF). Used by cache_pull; also callable standalone."""
    return _subjects.reconstruct_from_index(out_root, token=token, only_missing=only_missing,
                                            verify_sha=verify_sha)


def prune_source_cache(repo: str, *, hf_home: str | None = None, also=None) -> dict:
    """Free disk: delete the SOURCE parquet shards cached under HF_HOME (the #1 Colab bloat — dead
    weight once images are extracted; refetchable from the index). `also` = extra dirs whose `.cache`
    upload-state to clear (e.g. SUBJECTS_ROOT). Returns {freed_bytes, removed}."""
    from . import cache_sync as _cs
    return _cs.prune_source_cache(repo, hf_home=hf_home, also=also)


def train(config_toml: str | Path, *, repo_root: str | Path | None = None,
          num_gpus: int = 1, gpu_ids: list[int] | None = None,
          pipeline_stages: int | None = None,
          resume: bool | str = False, dry_run: bool = False):
    """Launch training: deepspeed --num_gpus=N train.py --deepspeed --config ..."""
    plan = _launch.build_plan(config_toml=config_toml, repo_root=repo_root,
                              num_gpus=num_gpus, gpu_ids=gpu_ids,
                              pipeline_stages=pipeline_stages,
                              resume_from_checkpoint=resume)
    return _launch.launch(plan, dry_run=dry_run)


def _toml_output_dir(lora_toml: str | Path) -> str | None:
    import tomllib
    return tomllib.loads(Path(lora_toml).read_text(encoding="utf-8")).get("output_dir")


def train_before_after(lora_vlm: str | Path, lora_animetimm: str | Path, *,
                       repo_root: str | Path | None = None, num_gpus: int = 1,
                       gpu_ids: list[int] | None = None, dry_run: bool = False,
                       configs_dir: str | Path | None = None,
                       log_dir: str | Path | None = None) -> list:
    """The BEFORE_AFTER first-LoRA recipe: run the full VLM phase, then the full animetimm
    phase resuming the VLM adapter. diffusion-pipe has one Dataset + one LR schedule and a
    mandatory shuffle, so phase ordering is achieved as TWO chained runs handed off via
    [adapter].init_from_existing (rewritten into a temp toml). log_dir -> each phase's
    output goes to <log_dir>/{vlm,animetimm}.log. Returns per-phase rc/plans."""
    def _log(phase):
        if not log_dir:
            return None
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        return str(Path(log_dir) / f"{phase}.log")

    plan1 = _launch.build_plan(config_toml=lora_vlm, repo_root=repo_root,
                               num_gpus=num_gpus, gpu_ids=gpu_ids)
    if dry_run:
        _launch.launch(plan1, dry_run=True)
        plan2 = _launch.build_plan(config_toml=lora_animetimm, repo_root=repo_root,
                                   num_gpus=num_gpus, gpu_ids=gpu_ids)
        print("# phase 2 init_from_existing is resolved from phase 1's latest epoch at runtime")
        _launch.launch(plan2, dry_run=True)
        return [plan1, plan2]

    rc1 = _launch.launch(plan1, log_path=_log("vlm"))
    lora2 = lora_animetimm
    out1 = _toml_output_dir(lora_vlm)
    epoch = _launch.latest_epoch_dir(out1) if out1 else None
    if epoch is not None:
        tmp = Path(configs_dir or Path(lora_animetimm).parent) / "_animetimm_resumed.toml"
        lora2 = _launch.rewrite_init_from_existing(lora_animetimm, epoch, tmp)
    else:
        log.warning("no phase-1 epoch found under %s; phase 2 trains from base", out1)
    plan2 = _launch.build_plan(config_toml=lora2, repo_root=repo_root,
                               num_gpus=num_gpus, gpu_ids=gpu_ids)
    rc2 = _launch.launch(plan2, log_path=_log("animetimm"))
    return [rc1, rc2]


def build_mode_tomls(out_root, cfg=None, *, configs_dir, **kw):
    """Build the dataset toml(s) for an extracted subject-bucket tree, per caption mode."""
    cfg = cfg or SubjectBucketConfig()
    return _subjects.build_mode_tomls(out_root, cfg, configs_dir=configs_dir, **kw)
