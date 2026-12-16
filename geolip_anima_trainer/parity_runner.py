#!/usr/bin/env python3
"""
parity_runner.py — 4-card single-GPU vs 4-card DDP parity orchestrator.

Implements Phil & Claude's 4-card A40 parity protocol cleanly in core `anima-trainer`:
  Phase 0 (Cache once):
    Single-GPU `--cache_only` plan that encodes all latents + text embeddings ONCE into
    a shared cache root before any training arm starts (prevents 4-way cache race).
  Phase A (4 concurrent single-card arms on GPUs 0, 1, 2, 3):
    Each arm gets its own `master_port` (`base_port + i`), pinned `gpu_ids=[i]`, distinct
    `output_dir` and append-only log file, identical seed + shared Scene Bucket manifest:
      - GPU 0: `arm0_legacy`      (`scene_batch_mode='legacy'`, control)
      - GPU 1: `arm1_mixed`       (`scene_batch_mode='mixed'`, pass-spread scene repeats)
      - GPU 2: `arm2_homogeneous` (`scene_batch_mode='homogeneous'`, pure-scene batches)
      - GPU 3: `arm3_stratified`  (`scene_batch_mode='stratified'`, balanced multi-scene)
  Phase B (4-card multi-GPU DDP parity check, `pipeline_stages = 1`):
    Runs on GPUs `0, 1, 2, 3` with matched effective batch size
    (`grad_accum_4gpu = max(1, grad_accum_1gpu // 4)`) and identical seed + manifest so
    step-1 and step-N loss, throughput scaling, and pHEMA weights can be compared directly.
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from . import config as C
from . import launch as L


@dataclass(frozen=True)
class ParityArmSpec:
    """One arm in the 4-card concurrent single-GPU matrix."""
    name: str
    gpu_id: int
    scene_batch_mode: str = "legacy"
    reshuffle_each_epoch: bool = False
    use_manifest: bool = True
    seed: int | None = None
    extra_overrides: dict[str, Any] = field(default_factory=dict)


DEFAULT_FOUR_CARD_ARMS: tuple[ParityArmSpec, ...] = (
    ParityArmSpec(name="arm0_legacy", gpu_id=0, scene_batch_mode="legacy", reshuffle_each_epoch=False, use_manifest=False),
    ParityArmSpec(name="arm1_mixed", gpu_id=1, scene_batch_mode="mixed", reshuffle_each_epoch=True, use_manifest=True),
    ParityArmSpec(name="arm2_homogeneous", gpu_id=2, scene_batch_mode="homogeneous", reshuffle_each_epoch=True, use_manifest=True),
    ParityArmSpec(name="arm3_stratified", gpu_id=3, scene_batch_mode="stratified", reshuffle_each_epoch=True, use_manifest=True),
)


@dataclass(frozen=True)
class PlannedArm:
    """Resolved TOMLs, LaunchPlan, and distinct log path for one parity arm."""
    name: str
    lora_toml: Path
    dataset_toml: Path
    output_dir: Path
    log_path: Path
    plan: L.LaunchPlan


@dataclass(frozen=True)
class FourCardParitySuite:
    """Full resolved suite: Phase 0 cache plan + Phase A single-card arms + Phase B 4-card DDP."""
    suite_root: Path
    cache_plan: PlannedArm
    single_card_arms: tuple[PlannedArm, ...]
    ddp_arm: PlannedArm


def build_four_card_parity_suite(
    base_cfg: C.TrainConfig,
    *,
    suite_root: str | Path,
    manifest_path: str | Path | None = None,
    repo_root: str | Path | None = None,
    arms: tuple[ParityArmSpec, ...] = DEFAULT_FOUR_CARD_ARMS,
    ddp_source_arm: str = "arm1_mixed",
    ddp_gpu_ids: tuple[int, ...] = (0, 1, 2, 3),
    base_port: int = 29510,
    seed: int = 42,
    safe_multigpu_env: bool = True,
    deterministic_parity_rng: bool = True,
) -> FourCardParitySuite:
    """Materialize TOMLs and LaunchPlans for Phase 0 cache, Phase A 4×1-GPU, and Phase B 4-GPU DDP.

    Raises ValueError if `base_cfg.run.gradient_accumulation_steps` is not divisible by
    `len(ddp_gpu_ids)` so effective batch parity between 1-card and 4-card DDP is exact!
    """
    n_ddp = len(ddp_gpu_ids)
    ga_1gpu = int(base_cfg.run.gradient_accumulation_steps)
    if ga_1gpu % n_ddp != 0:
        raise ValueError(
            f"Exact 1-card vs {n_ddp}-card DDP batch parity requires "
            f"gradient_accumulation_steps ({ga_1gpu}) divisible by {n_ddp}."
        )
    if base_cfg.run.pipeline_stages != 1:
        raise ValueError("4-card DDP parity requires pipeline_stages == 1.")

    root = Path(suite_root).expanduser().resolve()
    cfg_dir = root / "configs"
    runs_dir = root / "runs"
    logs_dir = root / "logs"
    for d in (cfg_dir, runs_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    m_str = str(Path(manifest_path).expanduser().resolve()) if manifest_path else None

    # ---- Phase 0: Shared read-before-train cache plan (single card GPU 0) ----
    cache_cfg = deepcopy(base_cfg)
    cache_cfg.run = replace(cache_cfg.run, output_dir=str(runs_dir / "phase0_cache"), seed=seed)
    if m_str:
        cache_cfg.dataset = replace(
            cache_cfg.dataset,
            bucket_manifest=m_str,
            directories=[replace(d, bucket_manifest=m_str) for d in cache_cfg.dataset.directories],
        )
    cache_lora, cache_ds = C.render_train_toml(cache_cfg, cfg_dir / "phase0_cache")
    cache_plan = PlannedArm(
        name="phase0_cache",
        lora_toml=cache_lora,
        dataset_toml=cache_ds,
        output_dir=runs_dir / "phase0_cache",
        log_path=logs_dir / "phase0_cache.log",
        plan=L.build_plan(
            config_toml=cache_lora,
            repo_root=repo_root,
            gpu_ids=[ddp_gpu_ids[0]],
            cache_only=True,
            master_port=base_port,
            safe_multigpu_env=safe_multigpu_env,
        ),
    )

    # ---- Phase A: 4 concurrent single-card arms (distinct ports, GPU IDs, logs) ----
    planned_singles: list[PlannedArm] = []
    arm_cfgs: dict[str, C.TrainConfig] = {}
    for idx, spec in enumerate(arms):
        ac = deepcopy(base_cfg)
        ac.run = replace(
            ac.run,
            output_dir=str(runs_dir / spec.name),
            seed=spec.seed if spec.seed is not None else seed,
            deterministic_parity_rng=bool(deterministic_parity_rng),
        )
        eff_manifest = m_str if spec.use_manifest else None
        ac.dataset = replace(
            ac.dataset,
            scene_batch_mode=spec.scene_batch_mode,
            reshuffle_each_epoch=spec.reshuffle_each_epoch,
            bucket_manifest=eff_manifest,
            directories=[replace(d, bucket_manifest=eff_manifest) for d in ac.dataset.directories],
        )
        if spec.extra_overrides:
            ac = C.apply_overrides(ac, **spec.extra_overrides)
        arm_cfgs[spec.name] = ac
        lp, dp = C.render_train_toml(ac, cfg_dir / spec.name)
        pl = L.build_plan(
            config_toml=lp,
            repo_root=repo_root,
            gpu_ids=[spec.gpu_id],
            trust_cache=True,
            master_port=base_port + 1 + idx,
            safe_multigpu_env=safe_multigpu_env,
        )
        planned_singles.append(
            PlannedArm(
                name=spec.name,
                lora_toml=lp,
                dataset_toml=dp,
                output_dir=runs_dir / spec.name,
                log_path=logs_dir / f"{spec.name}.log",
                plan=pl,
            )
        )

    # ---- Phase B: 4-card DDP parity run matched to `ddp_source_arm` ----
    if ddp_source_arm not in arm_cfgs:
        raise KeyError(f"ddp_source_arm={ddp_source_arm!r} not in arms {[a.name for a in arms]}")
    ddp_cfg = deepcopy(arm_cfgs[ddp_source_arm])
    ddp_name = f"ddp{n_ddp}_{ddp_source_arm}"
    ddp_cfg.run = replace(
        ddp_cfg.run,
        output_dir=str(runs_dir / ddp_name),
        gradient_accumulation_steps=ga_1gpu // n_ddp,
        pipeline_stages=1,
    )
    ddp_lora, ddp_ds = C.render_train_toml(ddp_cfg, cfg_dir / ddp_name)
    ddp_plan = L.build_plan(
        config_toml=ddp_lora,
        repo_root=repo_root,
        gpu_ids=list(ddp_gpu_ids),
        trust_cache=True,
        master_port=base_port + 1 + len(arms),
        safe_multigpu_env=safe_multigpu_env,
    )
    ddp_arm = PlannedArm(
        name=ddp_name,
        lora_toml=ddp_lora,
        dataset_toml=ddp_ds,
        output_dir=runs_dir / ddp_name,
        log_path=logs_dir / f"{ddp_name}.log",
        plan=ddp_plan,
    )

    # Verify exact effective batch parity invariant!
    ref_single = next(a for a in planned_singles if a.name == ddp_source_arm)
    assert ref_single.plan.effective_batch == ddp_arm.plan.effective_batch, (
        f"Effective batch mismatch: single={ref_single.plan.effective_batch} vs ddp={ddp_arm.plan.effective_batch}"
    )

    return FourCardParitySuite(
        suite_root=root,
        cache_plan=cache_plan,
        single_card_arms=tuple(planned_singles),
        ddp_arm=ddp_arm,
    )


def compare_parity_ledgers(
    single_metrics: dict[str, Any],
    ddp_metrics: dict[str, Any],
    *,
    step1_loss_tol: float = 1e-3,
    min_speedup: float = 2.5,
) -> dict[str, Any]:
    """Compare single-card vs 4-card DDP run metrics and return explicit pass/fail gates."""
    s1_loss_a = float(single_metrics.get("step1_loss", float("nan")))
    s1_loss_b = float(ddp_metrics.get("step1_loss", float("nan")))
    s1_gap = abs(s1_loss_a - s1_loss_b)

    t_single = float(single_metrics.get("mean_step_sec", float("nan")))
    t_ddp = float(ddp_metrics.get("mean_step_sec", float("nan")))
    speedup = (t_single / t_ddp) if (t_ddp > 0 and math.isfinite(t_single)) else float("nan")

    final_a = float(single_metrics.get("final_loss", float("nan")))
    final_b = float(ddp_metrics.get("final_loss", float("nan")))
    final_gap = abs(final_a - final_b)

    gates = {
        "step1_loss_parity_pass": bool(math.isfinite(s1_gap) and s1_gap <= step1_loss_tol),
        "throughput_speedup_pass": bool(math.isfinite(speedup) and speedup >= min_speedup),
    }
    return {
        "step1_loss_single": s1_loss_a,
        "step1_loss_ddp": s1_loss_b,
        "step1_loss_abs_gap": s1_gap,
        "final_loss_single": final_a,
        "final_loss_ddp": final_b,
        "final_loss_abs_gap": final_gap,
        "mean_step_sec_single": t_single,
        "mean_step_sec_ddp": t_ddp,
        "speedup_factor": speedup,
        "gates": gates,
        "all_passed": all(gates.values()),
    }


def write_parity_report(report: dict[str, Any], out_path: str | Path) -> Path:
    """Persist a parity comparison dictionary cleanly as JSON."""
    p = Path(out_path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return p
