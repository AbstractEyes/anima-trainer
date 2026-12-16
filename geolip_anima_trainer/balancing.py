#!/usr/bin/env python3
"""
balancing.py — Lever 3 (IDF Token-Weighted Gradient Balancer) & Lever 4 (Flow-Form Masked
Abstention) manifest builders, ablation suite planners, and quantitative gate evaluators.

Delegates core IDF math and rarity-quintile gating directly to AbstractEyes `diffusion-pipe`'s
`utils/token_weight_balancer.py` so trainer and orchestrator share a single source of truth.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import config as C
from . import launch as L
from . import parity_runner as P
from . import scene_buckets as S


@dataclass
class IDFBalancerConfig:
    """Configuration for building an IDF sample-weighted BucketManifest (num_repeats = 1)."""
    source_path: str
    out_manifest: str
    caption_column: str = "caption"
    key_column: str | None = None
    beta: float = 0.5
    w_min: float = 0.25
    w_max: float = 4.0
    control_mode: str = "true"         # 'true' | 'shuffled' | 'uniform'
    shuffle_seed: int = 42
    caption_extension: str = ".txt"
    save_idf_sidecar: bool = True


@dataclass(frozen=True)
class AblationSuite:
    """Resolved ablation suite sharing one latent cache and matched seeds across arms."""
    name: str
    suite_root: Path
    cache_plan: P.PlannedArm
    arms: tuple[P.PlannedArm, ...]
    manifests: dict[str, str]
    metadata: dict[str, Any]


def _load_dp_token_weight_module(repo_root: str | Path | None = None):
    """Import diffusion-pipe's `utils/token_weight_balancer.py` cleanly without GPU deps."""
    dp_dir: Path | None = None
    if repo_root is not None:
        direct = Path(repo_root).expanduser().resolve()
        if (direct / "utils" / "token_weight_balancer.py").is_file():
            dp_dir = direct
    if dp_dir is None:
        train_py = L.find_diffusion_pipe(repo_root)
        dp_dir = train_py.parent
    mod_path = dp_dir / "utils" / "token_weight_balancer.py"
    if not mod_path.is_file():
        raise FileNotFoundError(
            f"utils/token_weight_balancer.py not found under {dp_dir}; "
            "update AbstractEyes/diffusion-pipe to a commit that includes Lever 3 IDF balancing."
        )
    dp_root = str(dp_dir)
    if dp_root not in sys.path:
        sys.path.insert(0, dp_root)
    spec = importlib.util.spec_from_file_location("_dp_token_weight_balancer", str(mod_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_dp_token_weight_balancer"] = mod
    spec.loader.exec_module(mod)
    return mod


def build_idf_manifest(
    cfg: IDFBalancerConfig,
    *,
    repo_root: str | Path | None = None,
    keys: Sequence[str] | None = None,
    captions: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Build a deterministic `BucketManifest` with `num_repeats = 1` and global mean-1 IDF weights."""
    twb = _load_dp_token_weight_module(repo_root)
    if keys is None or captions is None:
        sb_cfg = S.SceneBucketConfig(
            source_path=cfg.source_path,
            out_manifest=cfg.out_manifest,
            caption_column=cfg.caption_column,
            key_column=cfg.key_column,
            caption_extension=cfg.caption_extension,
        )
        records = S._iter_source_records(sb_cfg)
        keys = [r["key"] for r in records]
        captions = [r["caption"] for r in records]

    out_path, res = twb.build_idf_weighted_manifest(
        keys,
        captions,
        cfg.out_manifest,
        beta=cfg.beta,
        w_min=cfg.w_min,
        w_max=cfg.w_max,
        control_mode=cfg.control_mode,
        shuffle_seed=cfg.shuffle_seed,
    )

    sidecar_path: str | None = None
    if cfg.save_idf_sidecar:
        sc = Path(str(out_path) + ".idf.json")
        sc.write_text(
            json.dumps(
                {
                    "beta": res.beta,
                    "w_min": res.w_min,
                    "w_max": res.w_max,
                    "control_mode": res.control_mode,
                    "shuffle_seed": res.shuffle_seed,
                    "mean_rarity": res.mean_rarity,
                    "quintile_thresholds": list(res.quintile_thresholds),
                    "stats": res.stats,
                    "idf_table": res.idf_table,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        sidecar_path = str(sc)

    return {
        "out_manifest": str(out_path),
        "idf_sidecar": sidecar_path,
        "beta": res.beta,
        "control_mode": res.control_mode,
        "shuffle_seed": res.shuffle_seed,
        "mean_rarity": res.mean_rarity,
        "quintile_thresholds": list(res.quintile_thresholds),
        "stats": dict(res.stats),
    }


def _with_manifest(ds: C.DatasetConfig, manifest_path: str | None) -> C.DatasetConfig:
    return replace(
        ds,
        bucket_manifest=manifest_path,
        directories=[replace(d, num_repeats=1, bucket_manifest=manifest_path) for d in ds.directories],
    )


def _plan_cache_arm(
    base_cfg: C.TrainConfig,
    *,
    cfg_dir: Path,
    runs_dir: Path,
    logs_dir: Path,
    manifest_path: str | None,
    repo_root: str | Path | None,
    gpu_id: int,
    master_port: int,
    seed: int,
    safe_multigpu_env: bool,
) -> P.PlannedArm:
    cache_cfg = deepcopy(base_cfg)
    cache_cfg.run = replace(cache_cfg.run, output_dir=str(runs_dir / "phase0_cache"), seed=seed)
    if manifest_path is not None:
        cache_cfg.dataset = _with_manifest(cache_cfg.dataset, manifest_path)
    lora_p, ds_p = C.render_train_toml(cache_cfg, cfg_dir / "phase0_cache")
    return P.PlannedArm(
        name="phase0_cache",
        lora_toml=lora_p,
        dataset_toml=ds_p,
        output_dir=runs_dir / "phase0_cache",
        log_path=logs_dir / "phase0_cache.log",
        plan=L.build_plan(
            config_toml=lora_p,
            repo_root=repo_root,
            gpu_ids=[gpu_id],
            cache_only=True,
            master_port=master_port,
            safe_multigpu_env=safe_multigpu_env,
        ),
    )


def build_abstention_ablation_suite(
    base_cfg: C.TrainConfig,
    *,
    suite_root: str | Path,
    repo_root: str | Path | None = None,
    abstention_mode: str = "union",
    lambdas: tuple[float, ...] = (0.0, 1.0, 2.0),
    include_wrong_mask: bool = True,
    wrong_mask_lambda: float = 1.0,
    gpu_ids: tuple[int, ...] = (0, 1, 2, 3),
    base_port: int = 29610,
    seed: int = 42,
    safe_multigpu_env: bool = True,
    deterministic_parity_rng: bool = True,
) -> AblationSuite:
    """Plan Claude's Lever 4 flow-form masked abstention ablation suite.

    Default 4 arms (fits cleanly across 4 single GPUs in parallel):
      - `abst_off`        (`abstention_weight = 0.0`, control)
      - `abst_lam1`       (`abstention_weight = 1.0`, true masks)
      - `abst_lam2`       (`abstention_weight = 2.0`, true masks)
      - `abst_wrong_mask` (`abstention_weight = 1.0`, expert `mask_mode = 'wrong_mask'`)
    """
    if base_cfg.model.type != "unified_flow_dit":
        raise C.ConfigError("Lever 4 abstention ablation requires model.type == 'unified_flow_dit'.")
    if not base_cfg.model.mask_experts:
        raise C.ConfigError("Lever 4 abstention ablation requires at least one model.mask_experts spec.")
    if base_cfg.run.pipeline_stages != 1:
        raise C.ConfigError("Lever 4 abstention requires pipeline_stages == 1 (DDP mode).")

    root = Path(suite_root).expanduser().resolve()
    cfg_dir, runs_dir, logs_dir = root / "configs", root / "runs", root / "logs"
    for d in (cfg_dir, runs_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    cache_arm = _plan_cache_arm(
        base_cfg,
        cfg_dir=cfg_dir,
        runs_dir=runs_dir,
        logs_dir=logs_dir,
        manifest_path=base_cfg.dataset.bucket_manifest,
        repo_root=repo_root,
        gpu_id=gpu_ids[0],
        master_port=base_port,
        seed=seed,
        safe_multigpu_env=safe_multigpu_env,
    )

    arm_defs: list[tuple[str, float, str]] = []
    for lam in lambdas:
        tag = "abst_off" if float(lam) == 0.0 else f"abst_lam{str(lam).rstrip('0').rstrip('.').replace('.', 'p')}"
        arm_defs.append((tag, float(lam), "true"))
    if include_wrong_mask:
        arm_defs.append(("abst_wrong_mask", float(wrong_mask_lambda), "wrong_mask"))

    planned: list[P.PlannedArm] = []
    for idx, (arm_name, lam, mask_mode) in enumerate(arm_defs):
        ac = deepcopy(base_cfg)
        specs = [dict(s, mask_mode=mask_mode) for s in (ac.model.mask_experts or [])]
        ac.model = replace(
            ac.model,
            mask_experts=specs,
            use_mask_governed_loss=True,
            abstention_weight=lam,
            abstention_mode=abstention_mode,
        )
        ac.run = replace(
            ac.run,
            output_dir=str(runs_dir / arm_name),
            seed=seed,
            deterministic_parity_rng=bool(deterministic_parity_rng),
        )
        lora_p, ds_p = C.render_train_toml(ac, cfg_dir / arm_name)
        gid = gpu_ids[idx % len(gpu_ids)]
        planned.append(
            P.PlannedArm(
                name=arm_name,
                lora_toml=lora_p,
                dataset_toml=ds_p,
                output_dir=runs_dir / arm_name,
                log_path=logs_dir / f"{arm_name}.log",
                plan=L.build_plan(
                    config_toml=lora_p,
                    repo_root=repo_root,
                    gpu_ids=[gid],
                    master_port=base_port + 1 + idx,
                    safe_multigpu_env=safe_multigpu_env,
                ),
            )
        )

    return AblationSuite(
        name="lever4_abstention",
        suite_root=root,
        cache_plan=cache_arm,
        arms=tuple(planned),
        manifests={},
        metadata={
            "abstention_mode": abstention_mode,
            "lambdas": list(lambdas),
            "include_wrong_mask": include_wrong_mask,
            "seed": seed,
        },
    )


def build_idf_ablation_suite(
    base_cfg: C.TrainConfig,
    *,
    suite_root: str | Path,
    keys: Sequence[str],
    captions: Sequence[Any],
    repo_root: str | Path | None = None,
    betas: tuple[float, ...] = (0.0, 0.5, 1.0),
    w_min: float = 0.25,
    w_max: float = 4.0,
    include_noise_bar_repeat: bool = True,
    include_shuffled_control: bool = True,
    shuffled_beta: float = 0.5,
    shuffle_seed: int = 42,
    gpu_ids: tuple[int, ...] = (0, 1, 2, 3),
    base_port: int = 29630,
    seed: int = 42,
    safe_multigpu_env: bool = True,
    deterministic_parity_rng: bool = True,
) -> AblationSuite:
    """Plan Claude's Lever 3 IDF Token-Weighted Gradient Balancer ablation suite.

    All arms share ONE latent cache (`num_repeats = 1`, `sample_weight` excluded from latent
    fingerprint) and include:
      - `idf_beta0_ref`       (uniform baseline, `beta = 0`)
      - `idf_beta0_repeat`    (seed + 1 noise-bar repeat)
      - `idf_beta0p5` / `idf_beta1` (true IDF sample weights)
      - `idf_shuffled`        (permuted exact weight vector at `shuffled_beta`)
    """
    root = Path(suite_root).expanduser().resolve()
    cfg_dir, runs_dir, logs_dir, man_dir = root / "configs", root / "runs", root / "logs", root / "manifests"
    for d in (cfg_dir, runs_dir, logs_dir, man_dir):
        d.mkdir(parents=True, exist_ok=True)

    twb = _load_dp_token_weight_module(repo_root)
    manifests: dict[str, str] = {}
    arm_specs: list[tuple[str, float, str, int]] = []

    for b in betas:
        bf = float(b)
        if bf == 0.0:
            arm_specs.append(("idf_beta0_ref", 0.0, "uniform", seed))
            if include_noise_bar_repeat:
                arm_specs.append(("idf_beta0_repeat", 0.0, "uniform", seed + 1))
        else:
            tag = f"idf_beta{str(bf).rstrip('0').rstrip('.').replace('.', 'p')}"
            arm_specs.append((tag, bf, "true", seed))
    if include_shuffled_control:
        arm_specs.append(("idf_shuffled", float(shuffled_beta), "shuffled", seed))

    manifest_stats: dict[str, Any] = {}
    for arm_name, bf, cmode, _ in arm_specs:
        m_path = man_dir / f"{arm_name}.json"
        out_p, res = twb.build_idf_weighted_manifest(
            keys,
            captions,
            m_path,
            beta=bf,
            w_min=w_min,
            w_max=w_max,
            control_mode=cmode,
            shuffle_seed=shuffle_seed,
        )
        manifests[arm_name] = str(out_p)
        manifest_stats[arm_name] = dict(res.stats)

    first_manifest = next(iter(manifests.values()))
    cache_arm = _plan_cache_arm(
        base_cfg,
        cfg_dir=cfg_dir,
        runs_dir=runs_dir,
        logs_dir=logs_dir,
        manifest_path=first_manifest,
        repo_root=repo_root,
        gpu_id=gpu_ids[0],
        master_port=base_port,
        seed=seed,
        safe_multigpu_env=safe_multigpu_env,
    )

    planned: list[P.PlannedArm] = []
    for idx, (arm_name, _bf, _cmode, arm_seed) in enumerate(arm_specs):
        ac = deepcopy(base_cfg)
        ac.model = replace(ac.model, use_sample_weights=True)
        ac.dataset = _with_manifest(ac.dataset, manifests[arm_name])
        ac.run = replace(
            ac.run,
            output_dir=str(runs_dir / arm_name),
            seed=arm_seed,
            deterministic_parity_rng=bool(deterministic_parity_rng),
        )
        lora_p, ds_p = C.render_train_toml(ac, cfg_dir / arm_name)
        gid = gpu_ids[idx % len(gpu_ids)]
        planned.append(
            P.PlannedArm(
                name=arm_name,
                lora_toml=lora_p,
                dataset_toml=ds_p,
                output_dir=runs_dir / arm_name,
                log_path=logs_dir / f"{arm_name}.log",
                plan=L.build_plan(
                    config_toml=lora_p,
                    repo_root=repo_root,
                    gpu_ids=[gid],
                    master_port=base_port + 1 + idx,
                    safe_multigpu_env=safe_multigpu_env,
                ),
            )
        )

    return AblationSuite(
        name="lever3_idf_balancer",
        suite_root=root,
        cache_plan=cache_arm,
        arms=tuple(planned),
        manifests=manifests,
        metadata={
            "betas": list(betas),
            "w_min": w_min,
            "w_max": w_max,
            "shuffle_seed": shuffle_seed,
            "manifest_stats": manifest_stats,
        },
    )


def build_2x2_balancing_suite(
    base_cfg: C.TrainConfig,
    *,
    suite_root: str | Path,
    keys: Sequence[str],
    captions: Sequence[Any],
    repo_root: str | Path | None = None,
    abstention_weight: float = 1.0,
    abstention_mode: str = "union",
    idf_beta: float = 0.5,
    w_min: float = 0.25,
    w_max: float = 4.0,
    include_noise_bar_repeat: bool = True,
    gpu_ids: tuple[int, ...] = (0, 1, 2, 3),
    base_port: int = 29650,
    seed: int = 42,
    safe_multigpu_env: bool = True,
    deterministic_parity_rng: bool = True,
) -> AblationSuite:
    """Plan Claude's combined 2x2 factorial suite: (abstention off/on) x (IDF beta=0/beta>0) + repeat."""
    if base_cfg.model.type != "unified_flow_dit":
        raise C.ConfigError("2x2 balancing suite requires model.type == 'unified_flow_dit'.")
    if not base_cfg.model.mask_experts:
        raise C.ConfigError("2x2 balancing suite requires model.mask_experts.")

    root = Path(suite_root).expanduser().resolve()
    cfg_dir, runs_dir, logs_dir, man_dir = root / "configs", root / "runs", root / "logs", root / "manifests"
    for d in (cfg_dir, runs_dir, logs_dir, man_dir):
        d.mkdir(parents=True, exist_ok=True)

    twb = _load_dp_token_weight_module(repo_root)
    m_off, _ = twb.build_idf_weighted_manifest(keys, captions, man_dir / "idf_off.json", beta=0.0, control_mode="uniform")
    m_on, _ = twb.build_idf_weighted_manifest(keys, captions, man_dir / "idf_on.json", beta=idf_beta, w_min=w_min, w_max=w_max, control_mode="true")
    manifests = {"idf_off": str(m_off), "idf_on": str(m_on)}

    cache_arm = _plan_cache_arm(
        base_cfg,
        cfg_dir=cfg_dir,
        runs_dir=runs_dir,
        logs_dir=logs_dir,
        manifest_path=str(m_off),
        repo_root=repo_root,
        gpu_id=gpu_ids[0],
        master_port=base_port,
        seed=seed,
        safe_multigpu_env=safe_multigpu_env,
    )

    cells: list[tuple[str, float, str, int]] = [
        ("cell_00_off_off", 0.0, str(m_off), seed),
        ("cell_10_abst_only", float(abstention_weight), str(m_off), seed),
        ("cell_01_idf_only", 0.0, str(m_on), seed),
        ("cell_11_both", float(abstention_weight), str(m_on), seed),
    ]
    if include_noise_bar_repeat:
        cells.append(("cell_00_repeat", 0.0, str(m_off), seed + 1))

    planned: list[P.PlannedArm] = []
    for idx, (arm_name, lam, man_path, arm_seed) in enumerate(cells):
        ac = deepcopy(base_cfg)
        ac.model = replace(
            ac.model,
            use_mask_governed_loss=True,
            use_sample_weights=True,
            abstention_weight=lam,
            abstention_mode=abstention_mode,
        )
        ac.dataset = _with_manifest(ac.dataset, man_path)
        ac.run = replace(
            ac.run,
            output_dir=str(runs_dir / arm_name),
            seed=arm_seed,
            deterministic_parity_rng=bool(deterministic_parity_rng),
        )
        lora_p, ds_p = C.render_train_toml(ac, cfg_dir / arm_name)
        gid = gpu_ids[idx % len(gpu_ids)]
        planned.append(
            P.PlannedArm(
                name=arm_name,
                lora_toml=lora_p,
                dataset_toml=ds_p,
                output_dir=runs_dir / arm_name,
                log_path=logs_dir / f"{arm_name}.log",
                plan=L.build_plan(
                    config_toml=lora_p,
                    repo_root=repo_root,
                    gpu_ids=[gid],
                    master_port=base_port + 1 + idx,
                    safe_multigpu_env=safe_multigpu_env,
                ),
            )
        )

    return AblationSuite(
        name="lever3_lever4_2x2",
        suite_root=root,
        cache_plan=cache_arm,
        arms=tuple(planned),
        manifests=manifests,
        metadata={
            "abstention_weight": float(abstention_weight),
            "abstention_mode": abstention_mode,
            "idf_beta": float(idf_beta),
            "seed": seed,
        },
    )


def evaluate_abstention_gate(
    candidate_metrics: Mapping[str, Any],
    baseline_off_metrics: Mapping[str, Any],
    *,
    noise_bar: float,
    wrong_mask_metrics: Mapping[str, Any] | None = None,
    max_outside_ratio: float = 0.50,
    max_wrong_erank_ratio: float = 0.75,
    max_snap_out_diff: float = 0.0,
) -> dict[str, Any]:
    """Evaluate Claude's exact Lever 4 pass gate.

    Required metric keys:
      - `outside_drift_l2`: float (propagated outside-mask L2 drift vs `v_bare`)
      - `inside_focal_mse`: float OR mapping `domain -> float`
      - Optional: `write_erank` (float), `snap_out_max_diff` (float)
    """
    bar = max(0.0, float(noise_bar))
    base_drift = float(baseline_off_metrics["outside_drift_l2"])
    cand_drift = float(candidate_metrics["outside_drift_l2"])
    drift_ratio = (cand_drift / base_drift) if base_drift > 1e-12 else (0.0 if cand_drift <= 1e-12 else float("inf"))
    outside_dropped = drift_ratio <= float(max_outside_ratio)

    cand_in = candidate_metrics["inside_focal_mse"]
    base_in = baseline_off_metrics["inside_focal_mse"]
    if isinstance(cand_in, Mapping) and isinstance(base_in, Mapping):
        domain_deltas = {
            str(k): round(float(cand_in[k]) - float(base_in[k]), 6)
            for k in cand_in
            if k in base_in
        }
        inside_protected = all(delta <= bar for delta in domain_deltas.values())
    else:
        delta = round(float(cand_in) - float(base_in), 6)
        domain_deltas = {"all": delta}
        inside_protected = delta <= bar

    wrong_mask_ok: bool | None = None
    wrong_erank_ratio: float | None = None
    if wrong_mask_metrics is not None and "write_erank" in wrong_mask_metrics and "write_erank" in candidate_metrics:
        c_erank = float(candidate_metrics["write_erank"])
        w_erank = float(wrong_mask_metrics["write_erank"])
        wrong_erank_ratio = (w_erank / c_erank) if c_erank > 1e-12 else float("inf")
        wrong_mask_ok = wrong_erank_ratio <= float(max_wrong_erank_ratio)

    snap_out_ok: bool | None = None
    if "snap_out_max_diff" in candidate_metrics:
        snap_out_ok = float(candidate_metrics["snap_out_max_diff"]) <= float(max_snap_out_diff)

    passed = bool(
        outside_dropped
        and inside_protected
        and (wrong_mask_ok is not False)
        and (snap_out_ok is not False)
    )
    return {
        "passed": passed,
        "noise_bar": bar,
        "outside_drift_baseline": round(base_drift, 6),
        "outside_drift_candidate": round(cand_drift, 6),
        "outside_drift_ratio": round(drift_ratio, 6),
        "outside_drift_dropped": outside_dropped,
        "inside_focal_deltas": domain_deltas,
        "inside_within_bar": inside_protected,
        "wrong_mask_erank_ratio": round(wrong_erank_ratio, 6) if wrong_erank_ratio is not None else None,
        "wrong_mask_low_erank": wrong_mask_ok,
        "snap_out_exact": snap_out_ok,
    }


def evaluate_idf_balancer_gate(
    candidate_bands: Mapping[str, float],
    baseline_beta0_bands: Mapping[str, float],
    *,
    noise_bar: float | None = None,
    baseline_beta0_repeat_bands: Mapping[str, float] | None = None,
    shuffled_bands: Mapping[str, float] | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate Claude's exact Lever 3 rarity-quintile gate via `diffusion-pipe/utils/token_weight_balancer.py`."""
    twb = _load_dp_token_weight_module(repo_root)
    if noise_bar is None:
        if baseline_beta0_repeat_bands is None:
            raise ValueError("Provide either explicit `noise_bar` or `baseline_beta0_repeat_bands`.")
        diffs = [
            abs(float(baseline_beta0_repeat_bands[k]) - float(baseline_beta0_bands[k]))
            for k in ("rare_fifth", "common_fifth", "overall")
            if k in baseline_beta0_repeat_bands and k in baseline_beta0_bands
        ]
        noise_bar = max(diffs) if diffs else 0.0
    return twb.evaluate_rarity_quintile_gate(
        candidate_bands,
        baseline_beta0_bands,
        noise_bar=float(noise_bar),
        shuffled_bands=shuffled_bands,
    )
