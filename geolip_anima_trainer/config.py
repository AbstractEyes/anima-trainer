#!/usr/bin/env python3
"""
config.py — the "elemental construction" layer for Anima finetuning.

This module models a diffusion-pipe training run as composable dataclasses
(model / adapter / optimizer / run / dataset / directory), so a run can be built,
overridden, swept, and validated PROGRAMMATICALLY instead of by hand-editing TOML.

Design rules (kept deliberately minimal — see PRELIM_PLAN.md / CLAUDE.md):
  * stdlib @dataclass only (no pydantic) — matches the existing scripts, zero deps.
  * tomllib (stdlib, 3.11+) for READS; TOML is hand-rendered for WRITES so the
    load-bearing domain comments (tag-order rule, two-phase llm_adapter_lr
    protocol, balance notes) survive — a generic serializer would erase them.
  * Reuse, never duplicate: balancing/discovery come from
    build_multiconcept_dataset; caption rendering/gates from hf_to_diffusion_pipe.

The Anima invariants that MUST NOT be lost are encoded in validate():
  * tag-order sensitive  -> shuffle_caption = false unless keep_tokens is set.
  * llm_adapter_lr = 0   -> adapter frozen; raising it is a phase-2 opt-in (<=5e-6).
  * bf16 throughout, no fp8, no flash-attn, no block-swap on the 96GB target.

Sana (model type 'sana') is the second supported model. It needs the AbstractEyes diffusion-pipe
fork (models/sana.py) and takes one diffusers-format folder; validate() enforces its own rules
(no LLM adapter, preview sizes a multiple of 32, a warning when the dataset resolution is not the
checkpoint's native one).
"""

from __future__ import annotations

import json
import logging
import tomllib
from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
from itertools import product
from pathlib import Path
from typing import Any, Iterator

log = logging.getLogger("anima.config")


class ConfigError(ValueError):
    """Raised by validate() on an incoherent / illegal run configuration."""


# =============================================================================
# LORA-SIDE ELEMENTS  (tables of anima_lora.toml)
# =============================================================================
MODEL_TYPES = ("anima", "sana", "unified_flow_dit")
SCENE_BATCH_MODES = ("legacy", "mixed", "homogeneous", "stratified")
ABSTENTION_MODES = ("union", "per_member")


@dataclass
class ModelConfig:
    """[model] — Anima: the DiT + VAE + Qwen text encoder files, and the frozen LLM adapter.
    Sana (type='sana'): one diffusers-format folder (diffusers_path) holding the transformer,
    the DC-AE autoencoder and the Gemma-2 text encoder; see download_sana.py.
    UnifiedFlowDiT / lucia-diffusion (type='unified_flow_dit'): FLUX.2 32ch VAE + Lucia/Qwen
    text encoder + UnifiedFlowDiT checkpoint with optional snappable mask experts."""
    type: str = "anima"
    transformer_path: str = ""
    vae_path: str = ""
    llm_path: str = ""
    diffusers_path: str = ""         # Sana only: e.g. a local Sana_600M_512px_diffusers folder.
    dtype: str = "bfloat16"          # bf16 everywhere for Anima/Sana; float32 + autocast_dtype='bfloat16' for lucia-diffusion.
    # The LLM adapter carries an outsized share of the model's knowledge and
    # degrades easily. 0 = FROZEN (the non-negotiable default). Phase-2 opt-in
    # only, ceiling 5e-6, A/B'd against a frozen baseline. validate() enforces this.
    # Anima only: Sana and unified_flow_dit have no LLM adapter.
    llm_adapter_lr: float = 0.0
    # Training timestep shift (diffusion-pipe reads `shift` from [model]); None -> omitted.
    # Sana: 3.0 = the checkpoints' own sampling shift (scheduler_config.json flow_shift).
    shift: float | None = None
    # ---- UnifiedFlowDiT (lucia-diffusion) optional fields (omitted for Anima/Sana) ----
    pretrained_path: str = ""        # HF repo or local dir containing model.safetensors + config.json
    text_encoder_path: str = ""      # e.g. Qwen/Qwen3.5-2B or local path
    text_encoder_lora: str | None = None   # optional Lucia LoRA adapter on text encoder
    autocast_dtype: str | None = None      # decoupled compute autocast dtype (e.g. 'bfloat16' with fp32 weights)
    x0_weight: float | None = None         # exact algebraic x0 loss fold weight (e.g. 0.25)
    grad_weight: float | None = None       # 2D spatial-gradient sharpness loss weight (e.g. 0.15)
    trunk_lr: float | None = None          # 0.0 freezes trunk for mask-expert / bridge-only training
    mask_experts: list[dict[str, Any]] | None = None  # [[model.mask_experts]] specs
    mask_expert_dtype: str | None = None   # defaults to 'float32' in diffusion-pipe
    use_mask_governed_loss: bool | None = None
    mask_loss_domain_weights: dict[str, float] | None = None
    mask_loss_min_domain_tokens: float | None = None
    save_mask_experts_only: bool | None = None
    # Lever 3 (IDF sample-weighted gradient balancer) & Lever 4 (flow-form masked abstention)
    use_sample_weights: bool | None = None
    abstention_weight: float | None = None
    abstention_mode: str | None = None     # 'union' (v_bare ref) or 'per_member' (nested v_without_k ref)
    abstention_min_outside_tokens: float | None = None


@dataclass
class AdapterConfig:
    """[adapter] — LoRA. Set TrainConfig.adapter=None for a full fine-tune."""
    type: str = "lora"
    rank: int = 32                   # single-concept default; 64 for multi-concept.
    dtype: str = "bfloat16"
    init_from_existing: str | None = None   # continue a LoRA; omitted when None.
    alpha: float | None = None              # optional LoRA alpha (defaults to rank in diffusion-pipe)
    target_modules: list[str] | None = None
    exclude_modules: list[str] | None = None


@dataclass
class OptimizerConfig:
    """[optimizer] — adamw_optimi auto-applies Kahan summation for correct bf16."""
    type: str = "adamw_optimi"
    lr: float = 2e-5                 # author's rank-32 start; Anima likes LOW lr.
    betas: tuple[float, float] = (0.9, 0.99)
    weight_decay: float = 0.01
    eps: float = 1e-8
    muon_lr: float | None = None     # used when type='muon_adam_readout'


@dataclass
class SamplesConfig:
    """[samples] — training previews: the prompts are rendered at every save (and once before the
    first step) into <run>/samples/<save>/ and TensorBoard. Needs a diffusion-pipe that ships
    utils/previews.py (the AbstractEyes fork); upstream diffusion-pipe ignores the table.
    TrainConfig.samples = None (the default) renders no table."""
    prompts: list[str] = field(default_factory=list)
    negative_prompt: str = ""        # used when cfg > 1
    width: int = 1024                # multiples of 16
    height: int = 1024
    steps: int = 30
    cfg: float = 4.0                 # the Anima card recommends CFG 4-5 for the base model
    shift: float = 3.0               # matches ComfyUI's Anima sampling shift
    seed: int = 42                   # prompt i starts from seed + i at every save
    before_first_step: bool = True   # one render of the untouched model at step 0


@dataclass
class RunConfig:
    """Top-level keys of anima_lora.toml (everything outside the named tables)."""
    output_dir: str = ""             # a new subdir is made per run.
    epochs: int = 100
    micro_batch_size_per_gpu: int = 4
    pipeline_stages: int = 1         # 1 = data-parallel; >1 = pipeline parallel.
    gradient_accumulation_steps: int = 1
    gradient_clipping: float = 1.0
    warmup_steps: int = 50
    eval_every_n_epochs: int = 1
    eval_before_first_step: bool = True
    eval_micro_batch_size_per_gpu: int = 4
    eval_gradient_accumulation_steps: int = 1
    save_every_n_epochs: int = 5
    # Step-based model saving — for long epochs (e.g. the full 90k run at ~18 h/epoch, where
    # save_every_n_epochs is far too coarse). None -> omit (diffusion-pipe needs at least ONE of
    # save_every_n_{epochs,steps,examples}, train.py:95; we always emit epochs so the assert holds).
    save_every_n_steps: int | None = None
    checkpoint_every_n_minutes: int = 30
    save_dtype: str = "bfloat16"
    # activation_checkpointing is a VRAM<->speed TRADE, not a free win. OFF keeps all 28 DiT
    # blocks' activations resident (the bulk of VRAM at 1024² — ~89 GB at micro_batch 4) but
    # is ~25-33% FASTER per step. ON recomputes each block in backward -> drops VRAM to ~25-30
    # GB but costs that recompute. On the 96 GB box leave it OFF for speed; turn it ON only to
    # FREE VRAM for a bigger micro_batch / higher resolution (the activation term is linear in both).
    activation_checkpointing: bool = False
    # torch.compile(dynamic=True) on the DiT — the ONE real throughput lever (~+10-25%). Costs a
    # one-time compile + one recompile per distinct AR-bucket shape, so it amortizes over a real
    # multi-epoch run but is net-negative for a tiny smoke test. Maskless SDPA already uses the
    # efficient (flash/mem-efficient) backend on sm_120/cu128 (PyTorch PR 145602) — NOT math — so
    # ~2.8 samples/s at 1024² is compute-bound-normal, not a fallback; compile is the lever left.
    compile: bool = False
    partition_method: str = "parameters"
    # Caching throughput (--cache_only is decode/plumbing-bound, NOT GPU-bound; the 2B DiT
    # never loads, so VRAM is low by design). map_num_proc = the image-DECODE worker pool =
    # the real bottleneck (diffusion-pipe caps it at min(8, cpu); raise to the box's core
    # count). None -> leave at default. caching_batch_size is NOT a throughput knob: it only
    # sets how many images a worker decodes+stacks into ONE VAE forward before the first shard
    # (and the VRAM that spikes) — keep small (8, <=16); big values delay the first shard / OOM.
    caching_batch_size: int = 8
    map_num_proc: int | None = None
    steps_per_print: int = 10
    blocks_to_swap: int = 0          # 0 = disabled; VRAM is abundant.
    # fp32 MASTER weights over the bf16 trainable leaves (the AbstractEyes fork's MasterWeightsAdam, [optimizer]
    # type 'adam' only). Without it a plain optimizer steps directly on bf16 leaves and any update under half a
    # bf16 ULP at the weight's magnitude rounds to nothing (a LoRA's A matrix at Anima's 2e-5 learning rate).
    # Emitted only when True, so existing configs are unchanged.
    bf16_master_weights: bool = False
    # Optional scheduler/parity/EMA knobs (omitted when None/False so existing TOML files stay identical).
    max_steps: int | None = None
    seed: int | None = None
    lr_scheduler: str | None = None
    phema_gammas: list[float] | None = None
    deterministic_parity_rng: bool = False
    communication_data_type: str | None = None


# =============================================================================
# DATASET-SIDE ELEMENTS  (anima_dataset.toml)
# =============================================================================
@dataclass
class DirectoryConfig:
    """One [[directory]] block — either a folder of images + .txt sidecars or a Parquet source."""
    path: str = ""
    caption_extension: str = ".txt"
    num_repeats: int = 1
    # Carried for balancing/reporting; NOT serialized into the toml.
    name: str | None = None
    image_count: int | None = None
    caption_count: int | None = None
    # Optional Parquet source fields (emitted only when type == 'parquet')
    type: str | None = None
    parquet_files: str | None = None
    hf_dataset: str | None = None
    hf_config: str | None = None
    image_column: str | None = None
    caption_column: str | None = None
    caption_format: str | None = None
    cache_root: str | None = None
    bucket_manifest: str | None = None


@dataclass
class DatasetConfig:
    """Top-level of anima_dataset.toml + the balancing policy."""
    resolutions: list[int] = field(default_factory=lambda: [1024])
    enable_ar_bucket: bool = True
    min_ar: float = 0.5
    max_ar: float = 2.0
    num_ar_buckets: int = 7
    frame_buckets: list[int] = field(default_factory=lambda: [1])
    shuffle_caption: bool = False    # Anima is tag-order sensitive.
    keep_tokens: int | None = None   # required iff shuffle_caption is True.
    directories: list[DirectoryConfig] = field(default_factory=list)
    # Balancing policy (folded in from the builder script's BaseConfig):
    #   repeats(c) = round((top/images(c)) ** (1-balance_alpha)), capped — a
    #   diminishing-returns weighting so sparse concepts don't overtrain
    #   (balance_alpha=0 -> legacy equalization; 0.5 -> sqrt default; 1 -> all 1x).
    target_effective: int | None = None
    balance_alpha: float = 0.5
    cap_mult: float = 1.25
    max_repeats: int = 8
    # Scene Bucketing & Parquet cache knobs (omitted when None/False for back-compat)
    scene_batch_mode: str | None = None      # legacy | mixed | homogeneous | stratified
    reshuffle_each_epoch: bool = False
    bucket_manifest: str | None = None
    cache_backend: str | None = None         # parquet | arrow


# =============================================================================
# COMPOSITION ROOT
# =============================================================================
@dataclass
class TrainConfig:
    """A full run: the lora side (run/model/adapter/optimizer) + the dataset side."""
    run: RunConfig = field(default_factory=RunConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    adapter: AdapterConfig | None = field(default_factory=AdapterConfig)  # None => FFT
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    # Where the dataset toml will be written; becomes `dataset =` in the lora toml.
    dataset_toml_path: str = "configs/anima_dataset.toml"
    eval_dataset: DatasetConfig | None = None
    samples: SamplesConfig | None = None   # training previews; None -> no [samples] table


# =============================================================================
# LOAD  (tomllib — stdlib, read-only)
# =============================================================================
def _take(d: dict, cls: type) -> dict:
    """Filter a dict to the fields of a dataclass; warn on (ignored) extra keys."""
    known = {f.name for f in fields(cls)}
    extra = set(d) - known
    if extra:
        log.warning("%s: ignoring unknown TOML keys %s", cls.__name__, sorted(extra))
    out = {k: v for k, v in d.items() if k in known}
    # tomllib yields lists; coerce the one tuple field (betas) so equality/round-trip hold.
    if cls is OptimizerConfig and isinstance(out.get("betas"), list):
        out["betas"] = tuple(out["betas"])
    return out


def load_dataset_config(path: str | Path) -> DatasetConfig:
    """Parse an anima_dataset.toml into a DatasetConfig (comments dropped)."""
    d = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    dirs = [DirectoryConfig(**_take(b, DirectoryConfig)) for b in d.get("directory", [])]
    top = {k: v for k, v in d.items() if k != "directory"}
    return DatasetConfig(directories=dirs, **_take(top, DatasetConfig))


def load_train_config(lora_toml: str | Path,
                      dataset_toml: str | Path | None = None) -> TrainConfig:
    """Parse anima_lora.toml (+ its referenced dataset toml) into a TrainConfig.

    Comments are NOT preserved (tomllib does not retain them); render_*_toml
    regenerates the canonical comments from code. Documented, intentional.
    """
    lora = tomllib.loads(Path(lora_toml).read_text(encoding="utf-8"))
    model = ModelConfig(**_take(lora.get("model", {}), ModelConfig))
    adapter = (AdapterConfig(**_take(lora["adapter"], AdapterConfig))
               if "adapter" in lora else None)
    optimizer = OptimizerConfig(**_take(lora.get("optimizer", {}), OptimizerConfig))
    samples = None
    if "samples" in lora:
        samples = SamplesConfig(**_take(lora["samples"], SamplesConfig))
        if isinstance(samples.prompts, str):
            samples.prompts = [samples.prompts]
    run_keys = {k: v for k, v in lora.items()
                if k not in ("model", "adapter", "optimizer", "dataset", "samples", "phema")}
    if "phema" in lora and isinstance(lora["phema"], dict) and "gammas" in lora["phema"]:
        run_keys["phema_gammas"] = [float(g) for g in lora["phema"]["gammas"]]
    run = RunConfig(**_take(run_keys, RunConfig))

    ds_path = dataset_toml or lora.get("dataset")
    dataset = load_dataset_config(ds_path) if ds_path and Path(ds_path).is_file() \
        else DatasetConfig()
    return TrainConfig(run=run, model=model, adapter=adapter, optimizer=optimizer,
                       dataset=dataset,
                       dataset_toml_path=str(ds_path) if ds_path else "",
                       samples=samples)


# =============================================================================
# RENDER  (hand-rendered; the ONLY writers — comment-preserving)
# =============================================================================
def _toml_scalar(v: Any) -> str:
    """Render a Python value as a TOML scalar."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return f"'{v}'"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_scalar(x) for x in v) + "]"
    return repr(v)


def _toml_str(v: str) -> str:
    """A TOML basic string (JSON escaping is valid TOML), safe for prompts with quotes or unicode."""
    return json.dumps(v, ensure_ascii=False)


_DATASET_CAPTION_NOTE = {
    "anima": ["# Anima is TAG-ORDER sensitive: quality -> subject -> character -> series ->",
              "# @artist -> general. Do NOT shuffle_caption unless keep_tokens protects the",
              "# leading ordered block."],
    "sana": ["# Sana reads natural-language captions (Gemma-2): shuffle_caption would scramble",
             "# sentences; leave it off. Resolutions: the checkpoint's native size (512 or 1024)."],
    "unified_flow_dit": [
        "# UnifiedFlowDiT (lucia-diffusion) reads natural-language + Lucia scene captions.",
        "# Leave shuffle_caption=false. Scene Bucketing (scene_batch_mode + bucket_manifest)",
        "# keeps batch composition aligned without invalidating the cached FLUX.2 latents.",
    ],
}


def render_dataset_toml(cfg: DatasetConfig, *, model_type: str = "anima") -> str:
    """Render a DatasetConfig to anima_dataset.toml text, balance comments intact."""
    lines = [
        "# =============================================================================",
        "# anima_dataset.toml  —  MULTI-CONCEPT dataset config (generated)",
        "# Referenced by anima_lora.toml via `dataset = '...'`. Regenerate whenever",
        "# images change so num_repeats stays balanced across concepts.",
        *_DATASET_CAPTION_NOTE.get(model_type, _DATASET_CAPTION_NOTE["anima"]),
        "# =============================================================================",
        f"resolutions = {_toml_scalar(cfg.resolutions)}",
        f"enable_ar_bucket = {_toml_scalar(cfg.enable_ar_bucket)}",
        f"min_ar = {cfg.min_ar}",
        f"max_ar = {cfg.max_ar}",
        f"num_ar_buckets = {cfg.num_ar_buckets}",
        f"frame_buckets = {_toml_scalar(cfg.frame_buckets)}",
        f"shuffle_caption = {_toml_scalar(cfg.shuffle_caption)}",
    ]
    if cfg.keep_tokens is not None:
        lines.append(f"keep_tokens = {cfg.keep_tokens}")
    if cfg.scene_batch_mode is not None:
        lines.append(f"scene_batch_mode = {_toml_scalar(cfg.scene_batch_mode)}")
    if cfg.reshuffle_each_epoch:
        lines.append("reshuffle_each_epoch = true")
    if cfg.bucket_manifest is not None:
        lines.append(f"bucket_manifest = {_toml_scalar(cfg.bucket_manifest)}")
    if cfg.cache_backend is not None:
        lines.append(f"cache_backend = {_toml_scalar(cfg.cache_backend)}")
    lines.append("")
    for c in cfg.directories:
        head = "[[directory]]"
        if c.image_count is not None:
            head += (f"   # {c.name or Path(c.path).name}: {c.image_count} imgs "
                     f"x{c.num_repeats} = {c.image_count * c.num_repeats} effective")
        if c.type == "parquet":
            lines.append(head)
            lines.append("type = 'parquet'")
            if c.path:
                lines.append(f"path = {_toml_scalar(c.path)}")
            for opt_k in ("parquet_files", "hf_dataset", "hf_config", "image_column",
                          "caption_column", "caption_format", "cache_root", "bucket_manifest"):
                val = getattr(c, opt_k)
                if val is not None:
                    lines.append(f"{opt_k} = {_toml_scalar(val)}")
            lines += [f"num_repeats = {c.num_repeats}", ""]
        else:
            lines += [
                head,
                f"path = {_toml_scalar(c.path)}",
                f"caption_extension = {_toml_scalar(c.caption_extension)}",
                f"num_repeats = {c.num_repeats}",
                "",
            ]
            if c.bucket_manifest is not None:
                lines.insert(-1, f"bucket_manifest = {_toml_scalar(c.bucket_manifest)}")
    return "\n".join(lines)


_LORA_HEADER = """\
# =============================================================================
# anima_lora.toml  —  diffusion-pipe training config for CircleStone Anima (2B)
# Trainer: tdrussell/diffusion-pipe (model type 'anima' is native).
# Target: RTX PRO 6000 Blackwell, 96GB -> bf16, no fp8, no block swap, SDPA only.
# Generated by geolip_anima_trainer.config — edit via the Python API or by hand.
# Run:
#   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
#     deepspeed --num_gpus=N train.py --deepspeed --config <this file>
# ============================================================================="""

_ADAPTER_NOTE = """\
# MULTI-CONCEPT wants more representational room than the single-concept default
# of 32. 64 is a solid start for ~3-8 concepts; push to 96/128 for many/complex
# concepts. More rank = more capacity but more overfit risk on small concepts."""

_LLM_ADAPTER_NOTE = """\
# CRITICAL Anima knob — TWO-PHASE PROTOCOL. The LLM adapter maps Qwen3 embeddings
# into the Cosmos cond space and carries outsized knowledge; it degrades easily.
#   PHASE 1 (default): llm_adapter_lr = 0  -> adapter FROZEN. Train + evaluate.
#   PHASE 2 (only if a brand-new concept won't converge frozen): set a very low LR
#   (1e-6 .. 5e-6 ceiling, never higher) and A/B against the frozen baseline.
#   If general quality drops or other concepts regress, revert to 0. Frozen wins ties."""

_SAMPLES_NOTE = """\
# Training previews: these prompts are rendered with the in-training weights at every save
# (and once before the first step) into <output_dir>/<run>/samples/<save>/ and TensorBoard.
# Needs a diffusion-pipe with utils/previews.py (the AbstractEyes fork); upstream ignores it."""

_SANA_LORA_HEADER = """\
# =============================================================================
# sana_lora.toml  —  diffusion-pipe training config for Sana (diffusers format)
# Trainer: the AbstractEyes diffusion-pipe fork (model type 'sana' lives in its
# models/sana.py; upstream tdrussell/diffusion-pipe does not have it).
# Generated by geolip_anima_trainer.config — edit via the Python API or by hand.
# Run:
#   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
#     deepspeed --num_gpus=N train.py --deepspeed --config <this file>
# ============================================================================="""

_SANA_MODEL_NOTE = """\
# One diffusers-format Sana folder (transformer + DC-AE autoencoder + Gemma-2 text encoder),
# e.g. from `anima download --model sana`. The autoencoder and the text encoder load in bf16;
# captions are encoded as the diffusers SanaPipeline encodes prompts (the same instruction
# prefix and 300-token selection), so a trained LoRA sees what inference feeds it.
# shift = the checkpoints' own sampling shift (scheduler_config.json flow_shift = 3.0)."""

_UFD_LORA_HEADER = """\
# =============================================================================
# lucia_diffusion.toml — diffusion-pipe training config for UnifiedFlowDiT (lucia-diffusion)
# Trainer: AbstractEyes diffusion-pipe fork (models/unified_flow_dit.py).
# FLUX.2 32ch VAE (raw fp32 latents) + Lucia/Qwen text encoder + fp32 weights / bf16 autocast.
# Generated by geolip_anima_trainer.config — edit via the Python API or by hand.
# Run:
#   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
#     deepspeed --num_gpus=N train.py --deepspeed --config <this file>
# ============================================================================="""

_UFD_MODEL_NOTE = """\
# UnifiedFlowDiT (lucia-diffusion): keeps trainable master weights in float32 while running
# forward/backward under autocast_dtype='bfloat16' (no ds_config['bf16'] scheduler drift).
# x0_weight folds x0 supervision algebraically into rectified-flow MSE; grad_weight sharpens 2D edges."""


def render_lora_toml(cfg: TrainConfig) -> str:
    """Render a TrainConfig to anima_lora.toml text, canonical comments baked in."""
    r = cfg.run
    if cfg.model.type == "sana":
        header = _SANA_LORA_HEADER
    elif cfg.model.type == "unified_flow_dit":
        header = _UFD_LORA_HEADER
    else:
        header = _LORA_HEADER
    lines = [header, ""]
    lines.append(f"output_dir = {_toml_scalar(r.output_dir)}")
    lines.append(f"dataset    = {_toml_scalar(cfg.dataset_toml_path)}")
    lines.append("")
    for name in ("epochs", "micro_batch_size_per_gpu", "pipeline_stages",
                 "gradient_accumulation_steps", "gradient_clipping", "warmup_steps",
                 "eval_every_n_epochs", "eval_before_first_step",
                 "eval_micro_batch_size_per_gpu", "eval_gradient_accumulation_steps",
                 "save_every_n_epochs", "checkpoint_every_n_minutes", "save_dtype",
                 "activation_checkpointing", "compile", "partition_method",
                 "caching_batch_size", "steps_per_print", "blocks_to_swap"):
        lines.append(f"{name} = {_toml_scalar(getattr(r, name))}")
    if r.save_every_n_steps is not None:   # step-based saving (omitted -> epoch-based only)
        lines.append(f"save_every_n_steps = {r.save_every_n_steps}")
    if r.map_num_proc is not None:    # decode-worker pool (omitted -> diffusion-pipe default)
        lines.append(f"map_num_proc = {r.map_num_proc}")
    if r.bf16_master_weights:         # fp32 masters over the bf16 trainable weights (fork: utils/master_adam.py)
        lines.append("bf16_master_weights = true")
    if r.max_steps is not None:
        lines.append(f"max_steps = {r.max_steps}")
    if r.seed is not None:
        lines.append(f"seed = {r.seed}")
    if r.lr_scheduler is not None:
        lines.append(f"lr_scheduler = {_toml_scalar(r.lr_scheduler)}")
    if r.deterministic_parity_rng:
        lines.append("deterministic_parity_rng = true")
    if r.communication_data_type is not None:
        lines.append(f"communication_data_type = {_toml_scalar(r.communication_data_type)}")

    m = cfg.model
    if m.type == "sana":
        lines += ["", "[model]",
                  f"type = {_toml_scalar(m.type)}",
                  _SANA_MODEL_NOTE,
                  f"diffusers_path = {_toml_scalar(m.diffusers_path)}",
                  f"dtype = {_toml_scalar(m.dtype)}"]
    elif m.type == "unified_flow_dit":
        lines += ["", "[model]",
                  f"type = {_toml_scalar(m.type)}",
                  _UFD_MODEL_NOTE]
        if m.pretrained_path:
            lines.append(f"pretrained_path = {_toml_scalar(m.pretrained_path)}")
        if m.vae_path:
            lines.append(f"vae_path = {_toml_scalar(m.vae_path)}")
        if m.text_encoder_path:
            lines.append(f"text_encoder_path = {_toml_scalar(m.text_encoder_path)}")
        if m.text_encoder_lora:
            lines.append(f"text_encoder_lora = {_toml_scalar(m.text_encoder_lora)}")
        lines.append(f"dtype = {_toml_scalar(m.dtype)}")
        if m.autocast_dtype is not None:
            lines.append(f"autocast_dtype = {_toml_scalar(m.autocast_dtype)}")
        if m.x0_weight is not None:
            lines.append(f"x0_weight = {_toml_scalar(float(m.x0_weight))}")
        if m.grad_weight is not None:
            lines.append(f"grad_weight = {_toml_scalar(float(m.grad_weight))}")
        if m.trunk_lr is not None:
            lines.append(f"trunk_lr = {_toml_scalar(float(m.trunk_lr))}")
        if m.mask_expert_dtype is not None:
            lines.append(f"mask_expert_dtype = {_toml_scalar(m.mask_expert_dtype)}")
        if m.use_mask_governed_loss is not None:
            lines.append(f"use_mask_governed_loss = {_toml_scalar(bool(m.use_mask_governed_loss))}")
        if m.mask_loss_min_domain_tokens is not None:
            lines.append(f"mask_loss_min_domain_tokens = {_toml_scalar(float(m.mask_loss_min_domain_tokens))}")
        if m.save_mask_experts_only is not None:
            lines.append(f"save_mask_experts_only = {_toml_scalar(bool(m.save_mask_experts_only))}")
        if m.use_sample_weights is not None:
            lines.append(f"use_sample_weights = {_toml_scalar(bool(m.use_sample_weights))}")
        if m.abstention_weight is not None:
            lines.append(f"abstention_weight = {_toml_scalar(float(m.abstention_weight))}")
        if m.abstention_mode is not None:
            lines.append(f"abstention_mode = {_toml_scalar(m.abstention_mode)}")
        if m.abstention_min_outside_tokens is not None:
            lines.append(f"abstention_min_outside_tokens = {_toml_scalar(float(m.abstention_min_outside_tokens))}")
    else:
        lines += ["", "[model]",
                  f"type = {_toml_scalar(m.type)}",
                  f"transformer_path = {_toml_scalar(m.transformer_path)}",
                  f"vae_path         = {_toml_scalar(m.vae_path)}",
                  f"llm_path         = {_toml_scalar(m.llm_path)}",
                  f"dtype = {_toml_scalar(m.dtype)}",
                  _LLM_ADAPTER_NOTE,
                  f"llm_adapter_lr = {_toml_scalar(m.llm_adapter_lr)}"]
    if m.shift is not None:
        lines.append(f"shift = {_toml_scalar(float(m.shift))}")
    if m.type == "unified_flow_dit" and m.mask_loss_domain_weights:
        lines.append("")
        lines.append("[model.mask_loss_domain_weights]")
        for dk, dv in m.mask_loss_domain_weights.items():
            lines.append(f"{dk} = {_toml_scalar(float(dv))}")
    if m.type == "unified_flow_dit" and m.mask_experts:
        for spec in m.mask_experts:
            lines.append("")
            lines.append("[[model.mask_experts]]")
            for ek, ev in spec.items():
                lines.append(f"{ek} = {_toml_scalar(ev)}")

    if cfg.adapter is not None:
        a = cfg.adapter
        lines += ["", "[adapter]", _ADAPTER_NOTE,
                  f"type = {_toml_scalar(a.type)}",
                  f"rank = {a.rank}",
                  f"dtype = {_toml_scalar(a.dtype)}"]
        if a.alpha is not None:
            lines.append(f"alpha = {_toml_scalar(float(a.alpha))}")
        if a.target_modules is not None:
            lines.append(f"target_modules = {_toml_scalar(list(a.target_modules))}")
        if a.exclude_modules is not None:
            lines.append(f"exclude_modules = {_toml_scalar(list(a.exclude_modules))}")
        if a.init_from_existing:
            lines.append(f"init_from_existing = {_toml_scalar(a.init_from_existing)}")
    else:
        lines += ["", "# FULL FINE-TUNE: [adapter] omitted; keep optimizer lr low (~5e-6..1e-5)."]

    o = cfg.optimizer
    lines += ["", "[optimizer]",
              f"type = {_toml_scalar(o.type)}",
              f"lr = {_toml_scalar(o.lr)}",
              f"betas = {_toml_scalar(list(o.betas))}",
              f"weight_decay = {o.weight_decay}",
              f"eps = {_toml_scalar(o.eps)}"]
    if o.muon_lr is not None:
        lines.append(f"muon_lr = {_toml_scalar(float(o.muon_lr))}")
    lines.append("")

    if r.phema_gammas:
        lines += ["[phema]",
                  f"gammas = {_toml_scalar([float(g) for g in r.phema_gammas])}", ""]

    s = cfg.samples
    if s is not None and s.prompts:
        lines += ["[samples]", _SAMPLES_NOTE, "prompts = ["]
        lines += [f"    {_toml_str(p)}," for p in s.prompts]
        lines += ["]",
                  f"negative_prompt = {_toml_str(s.negative_prompt)}",
                  f"width = {s.width}",
                  f"height = {s.height}",
                  f"steps = {s.steps}",
                  f"cfg = {_toml_scalar(float(s.cfg))}",
                  f"shift = {_toml_scalar(float(s.shift))}",
                  f"seed = {s.seed}",
                  f"before_first_step = {_toml_scalar(s.before_first_step)}", ""]
    return "\n".join(lines)


def render_train_toml(cfg: TrainConfig, out_dir: str | Path,
                      *, validate_first: bool = True) -> tuple[Path, Path]:
    """Write both toml files into out_dir; wire the lora `dataset =` to the dataset
    path. Returns (lora_path, dataset_path). The single writer in the system."""
    if validate_first:
        validate(cfg)
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_path = out_dir / "anima_dataset.toml"
    ds_path.write_text(render_dataset_toml(cfg.dataset, model_type=cfg.model.type), encoding="utf-8")
    cfg = replace(cfg, dataset_toml_path=str(ds_path))
    lora_path = out_dir / "anima_lora.toml"
    lora_path.write_text(render_lora_toml(cfg), encoding="utf-8")
    return lora_path, ds_path


# =============================================================================
# BALANCING ADAPTERS  (reuse build_multiconcept_dataset — do NOT reimplement)
# =============================================================================
def discover_directories(root: str | Path) -> list[DirectoryConfig]:
    """Scan concept subfolders into DirectoryConfigs (counts filled, repeats=1)."""
    from . import build_multiconcept_dataset as _b
    cfg = _b.BaseConfig()
    concepts = _b.discover_concepts(Path(root).expanduser().resolve(), cfg)
    return [DirectoryConfig(path=c["path"], name=c["name"],
                            image_count=c["images"], caption_count=c["captions"])
            for c in concepts]


def rebalance(ds: DatasetConfig) -> None:
    """Recompute num_repeats in place via the canonical compute_repeats balancer."""
    from . import build_multiconcept_dataset as _b
    if not any(d.image_count for d in ds.directories):
        return
    bcfg = _b.BaseConfig(target_effective=ds.target_effective, max_repeats=ds.max_repeats,
                         balance_alpha=ds.balance_alpha, cap_mult=ds.cap_mult)
    concepts = [{"name": d.name, "path": d.path, "images": d.image_count or 0,
                 "captions": d.caption_count or 0} for d in ds.directories]
    _b.compute_repeats(concepts, bcfg)
    for d, c in zip(ds.directories, concepts):
        d.num_repeats = c["repeats"]


# =============================================================================
# OPTIMIZABLE SURFACE  (overrides, presets, sweeps)
# =============================================================================
# The real sweep axes — a flat, deliberate allowlist (not reflective magic).
_OVERRIDE_AXES = {
    "rank", "lr", "llm_adapter_lr", "resolutions", "target_effective",
    "balance_alpha", "cap_mult",
    "output_dir", "micro_batch_size_per_gpu", "gradient_accumulation_steps",
    "abstention_weight", "abstention_mode", "use_sample_weights",
}


def apply_overrides(base: TrainConfig, /, **ov: Any) -> TrainConfig:
    """Return a NEW validated TrainConfig with overrides applied (base untouched)."""
    unknown = set(ov) - _OVERRIDE_AXES
    if unknown:
        raise ConfigError(f"unknown override axes {sorted(unknown)}; "
                          f"allowed: {sorted(_OVERRIDE_AXES)}")
    cfg = deepcopy(base)
    if "rank" in ov:
        if cfg.adapter is None:
            raise ConfigError("cannot override rank on a full fine-tune (adapter=None)")
        cfg.adapter = replace(cfg.adapter, rank=ov["rank"])
    if "lr" in ov:
        cfg.optimizer = replace(cfg.optimizer, lr=ov["lr"])
    if "llm_adapter_lr" in ov:
        cfg.model = replace(cfg.model, llm_adapter_lr=ov["llm_adapter_lr"])
    if "abstention_weight" in ov:
        cfg.model = replace(cfg.model, abstention_weight=ov["abstention_weight"])
    if "abstention_mode" in ov:
        cfg.model = replace(cfg.model, abstention_mode=ov["abstention_mode"])
    if "use_sample_weights" in ov:
        cfg.model = replace(cfg.model, use_sample_weights=ov["use_sample_weights"])
    if "resolutions" in ov:
        cfg.dataset = replace(cfg.dataset, resolutions=list(ov["resolutions"]))
    if "target_effective" in ov:
        cfg.dataset = replace(cfg.dataset, target_effective=ov["target_effective"])
        rebalance(cfg.dataset)
    if "balance_alpha" in ov:
        cfg.dataset = replace(cfg.dataset, balance_alpha=ov["balance_alpha"])
        rebalance(cfg.dataset)
    if "cap_mult" in ov:
        cfg.dataset = replace(cfg.dataset, cap_mult=ov["cap_mult"])
        rebalance(cfg.dataset)
    if "output_dir" in ov:
        cfg.run = replace(cfg.run, output_dir=ov["output_dir"])
    if "micro_batch_size_per_gpu" in ov:
        cfg.run = replace(cfg.run, micro_batch_size_per_gpu=ov["micro_batch_size_per_gpu"])
    if "gradient_accumulation_steps" in ov:
        cfg.run = replace(cfg.run, gradient_accumulation_steps=ov["gradient_accumulation_steps"])
    return validate(cfg)


def preset_optimizer(model: ModelConfig) -> OptimizerConfig:
    """The preset optimizer per model. Anima: adamw_optimi at the author's low 2e-5. Sana: plain
    Adam (weight decay 0) at 1e-4, the learning rate of the diffusers Sana LoRA example
    (examples/dreambooth/README_sana.md); 'adam' is wired in the AbstractEyes fork, which Sana
    needs anyway. UnifiedFlowDiT (lucia-diffusion): dual Muon+Adam readout optimizer."""
    if model.type == "sana":
        return OptimizerConfig(type="adam", lr=1e-4, weight_decay=0.0)
    if model.type == "unified_flow_dit":
        return OptimizerConfig(type="muon_adam_readout", lr=2e-4, muon_lr=6e-4, weight_decay=0.0)
    return OptimizerConfig(lr=2e-5)


def unified_flow_dit_model(
    pretrained_path: str,
    *,
    vae_path: str = "black-forest-labs/FLUX.2-klein-4B",
    text_encoder_path: str = "Qwen/Qwen3.5-2B",
    text_encoder_lora: str | None = "AbstractPhil/qwen3.5-2b-think-symbolic-image",
    dtype: str = "float32",
    autocast_dtype: str = "bfloat16",
    shift: float = 2.5,
    x0_weight: float = 0.25,
    grad_weight: float = 0.15,
    trunk_lr: float | None = None,
    mask_experts: list[dict[str, Any]] | None = None,
    use_mask_governed_loss: bool | None = None,
    mask_loss_domain_weights: dict[str, float] | None = None,
    mask_loss_min_domain_tokens: float | None = None,
    save_mask_experts_only: bool | None = None,
    use_sample_weights: bool | None = None,
    abstention_weight: float | None = None,
    abstention_mode: str | None = None,
    abstention_min_outside_tokens: float | None = None,
) -> ModelConfig:
    """Construct the [model] block for UnifiedFlowDiT (codename: lucia-diffusion).

    Uses fp32 trainable master weights with decoupled bf16 compute autocast (no DeepSpeed
    bf16 optimizer scheduler drift) and FLUX.2 32-channel raw fp32 VAE latents.
    """
    return ModelConfig(
        type="unified_flow_dit",
        pretrained_path=str(pretrained_path),
        vae_path=str(vae_path),
        text_encoder_path=str(text_encoder_path),
        text_encoder_lora=text_encoder_lora,
        dtype=dtype,
        autocast_dtype=autocast_dtype,
        shift=shift,
        x0_weight=x0_weight,
        grad_weight=grad_weight,
        trunk_lr=trunk_lr,
        mask_experts=mask_experts,
        use_mask_governed_loss=use_mask_governed_loss,
        mask_loss_domain_weights=mask_loss_domain_weights,
        mask_loss_min_domain_tokens=mask_loss_min_domain_tokens,
        save_mask_experts_only=save_mask_experts_only,
        use_sample_weights=use_sample_weights,
        abstention_weight=abstention_weight,
        abstention_mode=abstention_mode,
        abstention_min_outside_tokens=abstention_min_outside_tokens,
    )


def single_concept_preset(concept_dir: str, *, output_dir: str,
                          model: ModelConfig, resolution: int = 1024) -> TrainConfig:
    """PRELIM_PLAN single-concept decision: rank 32, ONE [[directory]], adapter frozen.
    Sana: pass the checkpoint's native resolution (512 for the 512px models)."""
    return validate(TrainConfig(
        run=RunConfig(output_dir=output_dir),
        model=replace(model, llm_adapter_lr=0.0),
        adapter=AdapterConfig(rank=32),
        optimizer=preset_optimizer(model),
        dataset=DatasetConfig(resolutions=[resolution],
                              directories=[DirectoryConfig(path=concept_dir, num_repeats=1)]),
    ))


def multi_concept_preset(root: str, *, output_dir: str, model: ModelConfig,
                         rank: int = 64, resolution: int = 1024,
                         target_effective: int | None = None) -> TrainConfig:
    """PRELIM_PLAN multi-concept decision: rank 64, balanced multi-dir, adapter frozen."""
    dirs = discover_directories(root)
    ds = DatasetConfig(resolutions=[resolution], directories=dirs,
                       target_effective=target_effective)
    rebalance(ds)
    return validate(TrainConfig(
        run=RunConfig(output_dir=output_dir),
        model=replace(model, llm_adapter_lr=0.0),
        adapter=AdapterConfig(rank=rank),
        optimizer=preset_optimizer(model), dataset=ds,
    ))


def sweep(base: TrainConfig, *, ranks: list[int], lrs: list[float],
          runs_root: str, configs_root: str = "configs/sweep") -> Iterator[tuple[str, Path]]:
    """Emit one resolved (tag, lora_toml_path) per rank x lr grid point. No hand-editing.

    Each grid point gets its own output_dir (runs_root/tag) and config dir so trainer
    invocations never collide. Yields lazily so callers can launch as they go.
    """
    for rank, lr in product(ranks, lrs):
        tag = f"r{rank}_lr{lr:.0e}"
        cfg = apply_overrides(base, rank=rank, lr=lr,
                              output_dir=str(Path(runs_root) / tag))
        lora_path, _ = render_train_toml(cfg, out_dir=str(Path(configs_root) / tag))
        yield tag, lora_path


# =============================================================================
# VALIDATION  (one home for the Anima invariants)
# =============================================================================
def _sana_native_resolution(diffusers_path: str) -> int | None:
    """The pixel size a Sana checkpoint was trained at (transformer sample_size x 32), read from
    <diffusers_path>/transformer/config.json; None when the folder is not there (yet)."""
    p = Path(diffusers_path).expanduser() / "transformer" / "config.json"
    try:
        size = json.loads(p.read_text(encoding="utf-8")).get("sample_size")
    except (OSError, ValueError):
        return None
    return int(size) * 32 if isinstance(size, int) else None


def validate(cfg: TrainConfig, *, strict: bool = True) -> TrainConfig:
    """Enforce the non-negotiable Anima rules. Errors stop (strict); warnings advise."""
    errs: list[str] = []
    warns: list[str] = []
    sana = cfg.model.type == "sana"
    ufd = cfg.model.type == "unified_flow_dit"

    # -- model type -------------------------------------------------------------
    if cfg.model.type not in MODEL_TYPES:
        errs.append(f"model.type={cfg.model.type!r}: supported types are {list(MODEL_TYPES)}.")

    # -- tag-order invariant --------------------------------------------------
    if cfg.dataset.shuffle_caption and cfg.dataset.keep_tokens is None:
        errs.append("shuffle_caption=true requires keep_tokens: " + (
            "Sana's captions are natural language and shuffling would scramble the sentences."
            if sana else (
                "UnifiedFlowDiT captions are natural-language / Lucia scene documents."
                if ufd else
                "it protects the ordered quality->subject->character->series->@artist block "
                "(Anima is tag-order sensitive).")))

    # -- scene bucketing mode -------------------------------------------------
    if cfg.dataset.scene_batch_mode is not None and cfg.dataset.scene_batch_mode not in SCENE_BATCH_MODES:
        errs.append(
            f"dataset.scene_batch_mode={cfg.dataset.scene_batch_mode!r}: "
            f"supported modes are {list(SCENE_BATCH_MODES)}."
        )

    # -- frozen-adapter invariant (Anima) / no adapter at all (Sana & UFD) ----
    lr = cfg.model.llm_adapter_lr
    if sana or ufd:
        if lr != 0:
            errs.append(f"llm_adapter_lr={lr}: {cfg.model.type} has no LLM adapter (an Anima-only knob).")
    elif lr < 0:
        errs.append("llm_adapter_lr must be >= 0.")
    elif lr > 5e-6:
        errs.append(f"llm_adapter_lr={lr} exceeds the 5e-6 ceiling; the adapter degrades. "
                    "Frozen (0) is the default; phase-2 opt-in tops out at 5e-6.")
    elif lr > 0:
        warns.append(f"llm_adapter_lr={lr}: phase-2 opt-in — A/B against a frozen baseline "
                     "and revert if general quality or other concepts regress.")

    # -- Sana: the checkpoint's native resolution ------------------------------
    if sana and cfg.model.diffusers_path:
        native = _sana_native_resolution(cfg.model.diffusers_path)
        if native and any(r != native for r in cfg.dataset.resolutions):
            warns.append(f"resolutions={cfg.dataset.resolutions}: this Sana checkpoint was trained at "
                         f"{native} px (transformer sample_size x 32); train at its native size.")

    # -- optimizer lr ---------------------------------------------------------
    if cfg.optimizer.lr <= 0:
        errs.append("optimizer.lr must be > 0.")
    if cfg.optimizer.muon_lr is not None and cfg.optimizer.muon_lr <= 0:
        errs.append("optimizer.muon_lr must be > 0.")

    # -- rank sanity ----------------------------------------------------------
    if cfg.adapter is not None:
        r = cfg.adapter.rank
        n_dirs = len(cfg.dataset.directories)
        if r <= 0:
            errs.append("adapter.rank must be > 0.")
        elif r & (r - 1):
            warns.append(f"rank={r} is not a power of two (unusual).")
        if r > 256:
            warns.append(f"rank={r} is very high; overfit risk on small data.")
        if n_dirs == 1 and r > 32:
            warns.append(f"single [[directory]] with rank={r}: PRELIM_PLAN suggests rank 32.")
        if n_dirs > 1 and r < 64:
            warns.append(f"multi-concept ({n_dirs} dirs) with rank={r}: capacity may be tight.")

    # -- precision / hardware guards -----------------------------------------
    for label, val in (("model.dtype", cfg.model.dtype),
                       ("optimizer.type", cfg.optimizer.type),
                       ("save_dtype", cfg.run.save_dtype)):
        s = str(val).lower()
        if "fp8" in s or "e4m3" in s:
            warns.append(f"{label}={val}: fp8/e4m3 degrades this lineage; bf16 only on 96GB.")
    if cfg.model.dtype != "bfloat16" and not (ufd and cfg.model.dtype == "float32"):
        warns.append(f"model.dtype={cfg.model.dtype}: the brief mandates bf16 throughout.")
    if cfg.run.bf16_master_weights:
        if cfg.optimizer.type.lower() != "adam":
            errs.append(f"bf16_master_weights needs [optimizer] type 'adam' (got {cfg.optimizer.type!r}).")
        if cfg.model.dtype != "bfloat16":
            errs.append(f"bf16_master_weights needs model.dtype 'bfloat16' (got {cfg.model.dtype!r}).")
    if cfg.run.blocks_to_swap or cfg.run.activation_checkpointing:
        warns.append("block_swap/activation_checkpointing enabled: unnecessary on 96GB, slower.")
    if cfg.run.max_steps is not None and cfg.run.max_steps <= 0:
        errs.append("run.max_steps must be > 0.")

    # -- topology -------------------------------------------------------------
    if cfg.run.pipeline_stages < 1:
        errs.append("pipeline_stages must be >= 1.")

    # -- masked abstention (Lever 4) ------------------------------------------
    if cfg.model.abstention_weight is not None:
        aw = float(cfg.model.abstention_weight)
        if aw < 0.0:
            errs.append(f"model.abstention_weight={aw} must be >= 0.")
        if aw > 0.0 and cfg.run.pipeline_stages != 1:
            errs.append("model.abstention_weight > 0 requires pipeline_stages == 1 (DDP mode).")
    if cfg.model.abstention_mode is not None and cfg.model.abstention_mode not in ABSTENTION_MODES:
        errs.append(
            f"model.abstention_mode={cfg.model.abstention_mode!r}: "
            f"supported modes are {list(ABSTENTION_MODES)}."
        )
    if cfg.model.abstention_min_outside_tokens is not None and float(cfg.model.abstention_min_outside_tokens) <= 0.0:
        errs.append("model.abstention_min_outside_tokens must be > 0.")

    # -- training previews ----------------------------------------------------
    s = cfg.samples
    if s is not None and s.prompts:
        def _int(v: Any) -> bool:
            return isinstance(v, int) and not isinstance(v, bool)
        if not all(isinstance(p, str) and p.strip() for p in s.prompts):
            errs.append("samples.prompts must be non-empty strings.")
        mult = 32 if sana else 16          # Sana's autoencoder compresses 32x per side; Anima/UFD 16x
        for label, v in (("width", s.width), ("height", s.height)):
            if not _int(v) or v <= 0 or v % mult:
                errs.append(f"samples.{label}={v!r} must be a positive multiple of {mult}.")
        if not _int(s.steps) or s.steps < 1:
            errs.append(f"samples.steps={s.steps!r} must be >= 1.")
        if not _int(s.seed):
            errs.append(f"samples.seed={s.seed!r} must be an integer.")
        if s.cfg <= 0 or s.shift <= 0:
            errs.append("samples.cfg and samples.shift must be > 0.")
        if cfg.run.pipeline_stages != 1:
            errs.append("samples (training previews) need pipeline_stages = 1: every rank must "
                        "hold the whole model to render.")

    # -- train/eval resolution consistency (shared latent cache) -------------
    if cfg.eval_dataset and cfg.eval_dataset.resolutions != cfg.dataset.resolutions:
        errs.append("eval resolutions must match train resolutions (they share the cache).")

    # -- balance sanity -------------------------------------------------------
    effs = [(d.image_count or 0) * d.num_repeats for d in cfg.dataset.directories
            if d.image_count]
    # Under diminishing-returns weighting (balance_alpha>0) a >3x effective spread is
    # INTENDED (sparse concepts are deliberately under-exposed to avoid overtraining),
    # so only warn in legacy equalization mode.
    if (cfg.dataset.balance_alpha == 0 and len(effs) > 1
            and min(effs) and max(effs) > 3 * min(effs)):
        warns.append("effective sample counts differ >3x across concepts; re-balance "
                     "(call rebalance() / build_multiconcept_dataset.py).")

    for w in warns:
        log.warning(w)
    if errs and strict:
        raise ConfigError("invalid TrainConfig:\n  - " + "\n  - ".join(errs))
    return cfg


def validate_bridge(cfg, *, audit_filled: bool | None = None,
                    age_filled: bool | None = None):
    """Warn when quality gates are ON but --inspect reported the column empty/unpopulated
    (qwen_90k may not carry these flags). `cfg` is a BridgeConfig."""
    if getattr(cfg, "require_audit_approved", False) and audit_filled is False:
        log.warning("audit gate is ON but the audit column looks unpopulated for this "
                    "source — pass --no-audit-filter or all rows will be dropped.")
    if getattr(cfg, "require_age_pass", False) and age_filled is False:
        log.warning("age gate is ON but age_classifier_pass looks unpopulated for this "
                    "source — pass --no-age-filter or most rows will be dropped.")
    return cfg
