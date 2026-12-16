#!/usr/bin/env python3
"""
launch.py — build and run diffusion-pipe's deepspeed training command.

Design: the command is a PURE, immutable data structure (LaunchPlan) built by a
side-effect-free function (build_plan). Execution (launch) is a separate, platform-
guarded step. This is what makes the Windows dry-run smoke test trivial — you build
and assert on the exact argv on ANY OS, and only launch() touches the platform.

diffusion-pipe is launched natively multi-GPU via deepspeed:
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      deepspeed --num_gpus=N train.py --deepspeed --config <lora.toml> [--cache_only]

Multi-GPU on a SHARED box: prefer explicit --gpu-ids (-> deepspeed --include
localhost:i,j + matching CUDA_VISIBLE_DEVICES) so a job pins to the cards you own,
rather than --num-gpus which grabs the first N visible devices.
"""

from __future__ import annotations

import logging
import os
import platform
import shlex
import subprocess
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger("anima.launch")


class WindowsTrainingRefused(RuntimeError):
    """Raised when a real (non-dry-run) deepspeed launch is attempted on Windows."""


class DiffusionPipeNotFound(FileNotFoundError):
    """Raised when external/diffusion-pipe/train.py cannot be located."""


_CLONE_REMEDY = (
    "git clone --recurse-submodules "
    "https://github.com/tdrussell/diffusion-pipe external/diffusion-pipe"
)
# Model types that only the AbstractEyes fork ships (upstream diffusion-pipe lacks them).
_FORK_ONLY_MODELS = {
    "sana": "models/sana.py",
    "unified_flow_dit": "models/unified_flow_dit.py",
}
_FORK_REMEDY = (
    "git clone --recurse-submodules https://github.com/AbstractEyes/diffusion-pipe <dir>\n"
    "  then point ANIMA_DIFFUSION_PIPE at <dir> (or clone it as external/diffusion-pipe)"
)


# =============================================================================
# PLAN  (pure data; building it never touches GPUs / never execs)
# =============================================================================
@dataclass(frozen=True)
class LaunchPlan:
    train_py: Path
    config_toml: Path
    num_gpus: int | None = None              # data-parallel world size
    gpu_ids: tuple[int, ...] | None = None   # explicit devices -> --include localhost:i,j
    pipeline_stages: int = 1                  # from the toml; for batch-math + validation
    micro_batch_size_per_gpu: int = 1
    gradient_accumulation_steps: int = 1
    cache_only: bool = False
    regenerate_cache: bool = False
    trust_cache: bool = False                 # load restored metadata without re-validating (resume)
    resume_from_checkpoint: bool | str = False
    env: dict[str, str] = field(default_factory=dict)
    extra_args: tuple[str, ...] = ()
    master_port: int | None = None            # distinct per process when several train side by side

    # ---- derived -----------------------------------------------------------
    @property
    def world_size(self) -> int:
        if self.gpu_ids is not None:
            return len(self.gpu_ids)
        return self.num_gpus or 1

    @property
    def dp_size(self) -> int:
        return self.world_size // self.pipeline_stages

    @property
    def effective_batch(self) -> int:
        return self.micro_batch_size_per_gpu * self.gradient_accumulation_steps * self.dp_size

    # ---- rendering ---------------------------------------------------------
    def argv(self) -> list[str]:
        """The exact argv list (no shell, no quoting bugs)."""
        cmd = ["deepspeed"]
        if self.gpu_ids is not None:
            cmd += ["--include", "localhost:" + ",".join(str(i) for i in self.gpu_ids)]
        elif self.num_gpus is not None:
            cmd += [f"--num_gpus={self.num_gpus}"]
        if self.master_port is not None:
            cmd += [f"--master_port={self.master_port}"]
        cmd += [str(self.train_py), "--deepspeed", "--config", str(self.config_toml)]
        if self.master_port is not None:
            cmd += ["--master_port", str(self.master_port)]
        if self.cache_only:
            cmd += ["--cache_only"]
        if self.regenerate_cache:
            cmd += ["--regenerate_cache"]
        if self.trust_cache:
            cmd += ["--trust_cache"]
        if self.resume_from_checkpoint is True:
            cmd += ["--resume_from_checkpoint"]
        elif isinstance(self.resume_from_checkpoint, str):
            cmd += ["--resume_from_checkpoint", self.resume_from_checkpoint]
        cmd += list(self.extra_args)
        return cmd

    def env_prefix(self) -> dict[str, str]:
        """Env overlay applied on top of os.environ at exec time."""
        e = dict(self.env)
        e.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        # diffusion-pipe reports caching progress via bare print()/tqdm. When stdout is a
        # PIPE (our log_path) rather than a TTY, those print() phase markers ("Enumerating
        # all files.", "caching latents: ...") are block-buffered and don't appear for
        # minutes — making a slow warm-up look hung. Force line/unbuffered so they stream
        # immediately (also lets cache_monitor tail the log during the no-shards-yet phase).
        e.setdefault("PYTHONUNBUFFERED", "1")
        if self.master_port is not None:
            e.setdefault("MASTER_PORT", str(self.master_port))
        # Auto-apply the diffusion-pipe compat shim (datasets Dataset.map mkdir fix) in the
        # subprocess: prepend our shim dir so Python imports its sitecustomize.py at startup,
        # BEFORE diffusion-pipe forks its caching child. Without it, --cache_only crashes with
        # FileNotFoundError on an uncreated ar_frames_*/metadata/ dir and then HANGS forever
        # (the dead child never signals its queue sentinel). See dp_compat.py.
        from .dp_compat import shim_dir
        prev_pp = e.get("PYTHONPATH") or os.environ.get("PYTHONPATH", "")
        e["PYTHONPATH"] = shim_dir() + (os.pathsep + prev_pp if prev_pp else "")
        if self.gpu_ids is not None:
            # DeepSpeed --include localhost:i,j expects physical indices relative to visible
            # devices. Setting CUDA_VISIBLE_DEVICES=2 alongside --include localhost:2 causes
            # DeepSpeed to see only 1 visible GPU (index 0) and fail on ordinal 2! Only mirror
            # CUDA_VISIBLE_DEVICES when gpu_ids is contiguous from 0 (e.g. [0], [0, 1]); for
            # non-zero pins like [2] or [1, 3], let DeepSpeed --include bind the exact cards.
            if self.gpu_ids == tuple(range(len(self.gpu_ids))):
                e.setdefault("CUDA_VISIBLE_DEVICES", ",".join(str(i) for i in self.gpu_ids))
        return e

    def pretty(self) -> str:
        """A copy-pasteable shell line (for dry-run / docs / Linux operators)."""
        env = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(self.env_prefix().items()))
        return env + " \\\n  " + " ".join(shlex.quote(a) for a in self.argv())

    def batch_summary(self) -> str:
        return (f"GPUs={self.world_size}  pipeline_stages={self.pipeline_stages} "
                f"-> dp_size={self.dp_size}\n"
                f"micro_batch_size_per_gpu={self.micro_batch_size_per_gpu}  "
                f"grad_accum={self.gradient_accumulation_steps}  "
                f"-> effective_batch = {self.micro_batch_size_per_gpu} * "
                f"{self.gradient_accumulation_steps} * {self.dp_size} = {self.effective_batch}")


# =============================================================================
# LOCATE  diffusion-pipe
# =============================================================================
def find_diffusion_pipe(repo_root: str | Path | None = None) -> Path:
    """Locate external/diffusion-pipe/train.py.

    If repo_root is given it is AUTHORITATIVE — only that location is checked (no
    silent fallback to an unrelated clone). When repo_root is None the resolution
    order is $ANIMA_DIFFUSION_PIPE -> walk up from cwd. Raises with the clone remedy.
    """
    candidates: list[Path] = []
    if repo_root is not None:
        candidates.append(Path(repo_root) / "external" / "diffusion-pipe" / "train.py")
    else:
        env = os.environ.get("ANIMA_DIFFUSION_PIPE")
        if env:
            p = Path(env)
            candidates += [p / "train.py", p]  # may point at the dir or the file
        here = Path.cwd().resolve()
        for parent in [here, *here.parents]:
            candidates.append(parent / "external" / "diffusion-pipe" / "train.py")
    for c in candidates:
        if c.is_file():
            return c.resolve()
        if c.name != "train.py" and (c / "train.py").is_file():
            return (c / "train.py").resolve()
    raise DiffusionPipeNotFound(
        "Could not find external/diffusion-pipe/train.py. Clone it with:\n  " + _CLONE_REMEDY
    )


# =============================================================================
# BUILD  (OS-agnostic; fails loud)
# =============================================================================
def build_plan(
    *,
    config_toml: str | Path,
    repo_root: str | Path | None = None,
    num_gpus: int = 1,
    gpu_ids: list[int] | None = None,
    pipeline_stages: int | None = None,
    cache_only: bool = False,
    regenerate_cache: bool = False,
    trust_cache: bool = False,
    resume_from_checkpoint: bool | str = False,
    expandable_segments: bool = True,
    safe_multigpu_env: bool = False,
    extra_env: dict[str, str] | None = None,
    extra_args: list[str] | None = None,
    master_port: int | None = None,
) -> LaunchPlan:
    """Construct a fully-resolved LaunchPlan. Reads (but never writes) the toml for
    batch math + topology validation. Never spawns, never touches the GPU.
    master_port: the deepspeed rendezvous port (default 29500); give each of several
    trainings that run at once on one machine its own."""
    train_py = find_diffusion_pipe(repo_root)

    cfg_path = Path(config_toml).expanduser().resolve()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config toml not found: {cfg_path}")

    toml = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    toml_stages = int(toml.get("pipeline_stages", 1))
    micro = int(toml.get("micro_batch_size_per_gpu", 1))
    grad_accum = int(toml.get("gradient_accumulation_steps", 1))
    stages = int(pipeline_stages) if pipeline_stages is not None else toml_stages

    # Reconcile gpu_ids vs num_gpus.
    ids = tuple(gpu_ids) if gpu_ids else None
    if ids is not None:
        world = len(ids)
        if num_gpus not in (1, world):
            raise ValueError(f"--num-gpus={num_gpus} conflicts with {len(ids)} --gpu-ids")
        num_gpus_field: int | None = None  # use --include, not --num_gpus
    else:
        if num_gpus < 1:
            raise ValueError("--num-gpus must be >= 1")
        world = num_gpus
        num_gpus_field = num_gpus

    # Topology checks.
    if stages < 1:
        raise ValueError("pipeline_stages must be >= 1")
    if stages > world:
        raise ValueError(f"pipeline_stages={stages} exceeds world size {world}")
    if world % stages != 0:
        raise ValueError(f"world size {world} not divisible by pipeline_stages={stages}")
    if master_port is not None and not 1024 <= int(master_port) <= 65535:
        raise ValueError(f"master_port={master_port} is outside 1024-65535")

    # A model type only the fork ships: fail here, not minutes into the deepspeed launch.
    model_type = str((toml.get("model") or {}).get("type", ""))
    fork_file = _FORK_ONLY_MODELS.get(model_type)
    if fork_file and not (train_py.parent / fork_file).is_file():
        raise DiffusionPipeNotFound(
            f"model type '{model_type}' needs {fork_file}, which {train_py.parent} does not have "
            f"(upstream diffusion-pipe lacks it). Use the AbstractEyes fork:\n  " + _FORK_REMEDY)

    # Training previews ([samples]) render on every rank with the whole model, and only a
    # diffusion-pipe that ships utils/previews.py knows the table (upstream silently ignores it).
    if (toml.get("samples") or {}).get("prompts"):
        if stages != 1:
            raise ValueError("[samples] training previews need pipeline_stages = 1")
        if not (train_py.parent / "utils" / "previews.py").is_file():
            log.warning("[samples] is set, but %s has no utils/previews.py: this diffusion-pipe "
                        "ignores the table and renders no previews (use the AbstractEyes fork).",
                        train_py.parent)

    env = dict(extra_env or {})
    if not expandable_segments:
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    else:
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if safe_multigpu_env or world > 1:
        env.setdefault("OMP_NUM_THREADS", "8")
        env.setdefault("MKL_NUM_THREADS", "8")
    if safe_multigpu_env:
        env.setdefault("NCCL_P2P_DISABLE", "1")
        env.setdefault("NCCL_IB_DISABLE", "1")

    return LaunchPlan(
        train_py=train_py, config_toml=cfg_path,
        num_gpus=num_gpus_field, gpu_ids=ids,
        pipeline_stages=stages, micro_batch_size_per_gpu=micro,
        gradient_accumulation_steps=grad_accum,
        cache_only=cache_only, regenerate_cache=regenerate_cache,
        trust_cache=trust_cache, resume_from_checkpoint=resume_from_checkpoint,
        env=env, extra_args=tuple(extra_args or ()),
        master_port=int(master_port) if master_port is not None else None,
    )


# =============================================================================
# EXEC  (platform-guarded)
# =============================================================================
def launch(plan: LaunchPlan, *, dry_run: bool = False, check: bool = True,
           monitor: "Callable[[object], None] | None" = None,
           log_path: str | Path | None = None,
           append_log: bool = True) -> Any:
    """Execute the plan. dry_run prints the command on any OS and returns the plan.
    On Windows a real launch raises WindowsTrainingRefused (smoke-test box). On Linux
    it execs deepspeed from the diffusion-pipe dir.

    monitor=None -> blocking subprocess.run, inherited stdio (unchanged, back-compat).
    monitor set  -> Popen (stdout/stderr -> log_path if given, else inherited) and the
                    monitor(proc) callable polls until exit (used for the cache facelift)."""
    if plan.pipeline_stages > 1:
        print("[warn] pipeline parallelism is unnecessary for a 2B model on 96GB; "
              "data-parallel (pipeline_stages=1) is faster.")

    if dry_run:
        print(plan.batch_summary())
        print(plan.pretty())
        return plan

    _refuse_on_windows(plan)
    env = {**os.environ, **plan.env_prefix()}
    cwd = str(plan.train_py.parent)
    if monitor is None and log_path is None:
        rc = subprocess.run(plan.argv(), env=env, cwd=cwd).returncode
    else:
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append_log else "w"
        logf = open(log_path, mode, encoding="utf-8") if log_path else None
        try:
            proc = subprocess.Popen(
                plan.argv(), env=env, cwd=cwd,
                stdout=(logf or None),
                stderr=(subprocess.STDOUT if logf else None))
            if monitor is not None:
                monitor(proc)        # polls + prints progress until the process exits
            rc = proc.wait()
        finally:
            if logf:
                logf.close()
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, plan.argv())
    return rc


def spawn(plan: LaunchPlan, log_path: str | Path, *, append_log: bool = True) -> subprocess.Popen:
    """Start the plan in the background (stdout + stderr -> log_path) and return the
    process for the caller to poll. Several plans can train at once on one machine
    when each has its own master_port."""
    _refuse_on_windows(plan)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append_log else "w"
    with open(log_path, mode, encoding="utf-8") as logf:     # the child keeps its own handle
        return subprocess.Popen(plan.argv(), env={**os.environ, **plan.env_prefix()},
                                cwd=str(plan.train_py.parent),
                                stdout=logf, stderr=subprocess.STDOUT)


def _refuse_on_windows(plan: LaunchPlan) -> None:
    if platform.system() == "Windows":
        raise WindowsTrainingRefused(
            "diffusion-pipe + deepspeed do not run on Windows. This box is INSTALL + "
            "IMPORT + smoke-test only. Use --dry-run to print the command, or run on the "
            "Linux target. Constructed command:\n" + plan.pretty()
        )


def rewrite_init_from_existing(lora_toml: str | Path, epoch_dir: str | Path,
                               out_toml: str | Path) -> Path:
    """Write a copy of a lora toml with [adapter].init_from_existing set to epoch_dir
    (the adapter handoff for before_after phase 2 — diffusion-pipe reads this only from
    the toml, there is no CLI flag). Reuses the config engine for a clean round-trip."""
    from . import config as _cfg
    tc = _cfg.load_train_config(lora_toml)
    if tc.adapter is None:
        raise ValueError("cannot set init_from_existing on a full fine-tune (no [adapter])")
    from dataclasses import replace
    tc = replace(tc, adapter=replace(tc.adapter, init_from_existing=str(epoch_dir)))
    out_toml = Path(out_toml)
    out_toml.parent.mkdir(parents=True, exist_ok=True)
    out_toml.write_text(_cfg.render_lora_toml(tc), encoding="utf-8")
    return out_toml


def latest_epoch_dir(output_dir: str | Path) -> Path | None:
    """The newest run/epoch* dir under a phase's output_dir (for the adapter handoff).
    diffusion-pipe writes runs/<timestamp>/epoch{N}/adapter_model.safetensors."""
    p = Path(output_dir)
    if not p.is_dir():
        return None
    epochs = list(p.glob("**/epoch*"))
    epochs = [e for e in epochs if e.is_dir() and any(e.glob("*.safetensors"))]
    return max(epochs, key=lambda e: e.stat().st_mtime) if epochs else None
