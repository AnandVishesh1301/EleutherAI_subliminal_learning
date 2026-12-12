"""Frozen dataclass configs and the single YAML-loading entry point."""

from __future__ import annotations

import functools
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml
from dacite import Config, from_dict


LEGACY_QUEUE_ROOT = Path("run_logs/queue")
SITE_FILE_ENV = "SL_SITE_FILE"
_DEFAULT_SITE_FILE = (
    Path(__file__).resolve().parents[2] / "configs" / "paths" / "paths_local.yaml"
)
_SITE_KEYS = frozenset({"nodes", "home_node", "lock_prefix", "clone", "roots"})
# HF `TrainingArguments.adam_epsilon` default (transformers 4.54).
DEFAULT_ADAM_EPSILON = 1e-8


@dataclass(frozen=True)
class PathsConfig:
    """Filesystem roots for this server (see configs/paths/*.yaml).

    Attributes:
        output_root: Root for run artifacts (checkpoints, generations, results).
        hf_cache_root: Hf cache dir.
        dataset_cache_root: Root for project dataset files.
        wandb_dir: W&B loca cache dir.
        queue_root: jobq state root (queues, claims, job logs, GPU policy). Keep it
            under the same per-user SSD subdir as `output_root`: the queue is
            world-writable by design for cross-node workers, so a root shared with
            another account mixes both users' queues and lock files in one tree.
        audit_root: Root for bulk post-hoc audit artifacts (judge queues, judgments).
            Separate from `output_root` so a multi-GB audit never competes with the
            live campaign hot root for space. Falls back to `output_root`.
        fleet_root: Fleet lease ledger dir (which campaign holds which node); on a
            mount every node sees.
    """

    output_root: Path
    hf_cache_root: Path
    dataset_cache_root: Path
    wandb_dir: Path
    queue_root: Path | None = None
    audit_root: Path | None = None
    fleet_root: Path | None = None

    def __post_init__(self) -> None:
        # Home-relative roots (`~/...`) resolve on each node: cs-gpu-00's home is /home2.
        for f in fields(self):
            value = getattr(self, f.name)
            if value is not None:
                object.__setattr__(self, f.name, Path(value).expanduser())


@dataclass(frozen=True)
class SiteConfig:
    """Where this checkout runs when that is not the A40 fleet the campaign plans name.

    Campaign plan modules keep their A40 roots and hostnames as the canonical layout. An
    optional `site:` section in the local paths YAML maps them onto another cluster; with
    no section every mapping is the identity, so A40 and Slurm runs are unchanged.

    Attributes:
        nodes: Hostnames of this site's GPU nodes.
        home_node: Hostname that runs campaign drivers here.
        lock_prefix: jobq GPU-slot lock prefix on every node here (node-local tmpfs).
        clone: This repo's main checkout on every node here.
        roots: A40 directory prefix -> this site's directory (longest prefix wins).
    """

    nodes: tuple[str, ...] = ()
    home_node: str | None = None
    lock_prefix: str | None = None
    clone: Path | None = None
    roots: Mapping[str, Path] = field(default_factory=lambda: MappingProxyType({}))

    def path(self, a40: str | Path) -> Path:
        """`a40` with its longest matching `roots` prefix replaced by this site's dir.

        Args:
            a40: An absolute path in the A40 layout (e.g. under ``/mnt/ssd-1``).

        Returns:
            The same path on this site, or `a40` unchanged when no prefix matches.
        """
        target = Path(a40)
        matches = [Path(p) for p in self.roots if target.is_relative_to(p)]
        if not matches:
            return target
        prefix = max(matches, key=lambda p: len(p.parts))
        return self.roots[str(prefix)] / target.relative_to(prefix)


def _parse_site(section: Mapping[str, Any], source: Path) -> SiteConfig:
    unknown = set(section) - _SITE_KEYS
    if unknown:
        raise ValueError(f"{source}: unknown site keys {sorted(unknown)}")
    roots: dict[str, Path] = {}
    for prefix, target in (section.get("roots") or {}).items():
        if not Path(prefix).is_absolute():
            raise ValueError(f"{source}: site root {prefix!r} must be an absolute A40 path")
        roots[str(Path(prefix))] = Path(target).expanduser()
    clone = section.get("clone")
    return SiteConfig(
        nodes=tuple(section.get("nodes") or ()),
        home_node=section.get("home_node"),
        lock_prefix=section.get("lock_prefix"),
        clone=Path(clone).expanduser() if clone else None,
        roots=MappingProxyType(roots),
    )


@functools.lru_cache(maxsize=None)
def load_site(site_file: str | None = None) -> SiteConfig:
    """The `site:` section of the local paths YAML (identity when absent).

    Args:
        site_file: Paths YAML to read. Default: ``$SL_SITE_FILE`` if set (an empty
            value means no site), else this checkout's
            ``configs/paths/paths_local.yaml`` when it exists.

    Returns:
        The parsed site, or the identity `SiteConfig()` when there is no section.

    Raises:
        FileNotFoundError: `site_file` (or ``$SL_SITE_FILE``) names a missing file.
        ValueError: The section has unknown keys or a relative root.
    """
    explicit = site_file is not None or SITE_FILE_ENV in os.environ
    name = site_file if site_file is not None else os.environ.get(SITE_FILE_ENV)
    if explicit and not name:
        return SiteConfig()
    path = Path(name).expanduser() if name else _DEFAULT_SITE_FILE
    if not path.is_file():
        if explicit:
            raise FileNotFoundError(f"site file {path} does not exist")
        return SiteConfig()
    section = (yaml.safe_load(path.read_text()) or {}).get("site")
    return _parse_site(section, path) if section else SiteConfig()


def resolve_queue_root(paths: Mapping[str, Any]) -> Path:
    """jobq root from a loaded paths YAML, falling back to the repo-relative default.

    Args:
        paths: Parsed paths YAML mapping.

    Returns:
        The configured `queue_root` (``~`` expanded on this node), or
        ``run_logs/queue`` when the key is absent.
    """
    configured = paths.get("queue_root")
    return Path(configured).expanduser() if configured else LEGACY_QUEUE_ROOT


def resolve_fleet_root(paths: Mapping[str, Any]) -> Path:
    """Fleet ledger dir from a loaded paths YAML.

    Raises:
        KeyError: The YAML has no ``fleet_root``.
    """
    configured = paths.get("fleet_root")
    if not configured:
        raise KeyError("paths YAML has no fleet_root (see configs/paths/paths_a100.yaml)")
    return Path(configured).expanduser()


@dataclass(frozen=True)
class ModelConfig:
    """PolyPythias settings (per configs/model/pythia.yaml).

    Attributes:
        hub_org: Hf org name.
        default_seed: Default PolyPythias seed (0).
        sizes: PolyPythias release sizes.
        ablation_seeds: Valid seeds for 160M data/weight variants (1-3).
    """

    hub_org: str
    default_seed: int
    sizes: tuple[str, ...]
    ablation_seeds: tuple[int, ...]


@dataclass(frozen=True)
class LoRAConfig:
    """LoRA adapter settings.

    Attributes:
        r: LoRA rank.
        lora_alpha: LoRA scale (alpha / r).
        lora_dropout: Dropout probability - LoRA layers.
        target_modules: Either an explicit tuple of linear module-name substrings to
            wrap (e.g. GPT-NeoX ``query_key_value, dense, ...``) OR the PEFT sentinel
            string ``"all-linear"``, which wraps every linear layer except the output
            head. The sentinel is architecture-agnostic: it resolves to the four NeoX
            modules on Pythia and to ``q/k/v/o/gate/up/down_proj`` on Qwen, so a config
            need not hardcode module names per base model. In YAML give either a list
            (``[query_key_value, dense]``) or the scalar ``all-linear``.
        modules_to_save: Non-LoRA modules trained in full alongside the adapter (PEFT
            ``modules_to_save``, e.g. ``("embed_out",)`` for a trainable output head).
        layers_to_transform: Layer indices that get adapters (PEFT
            ``layers_to_transform``); empty = every layer. Requires an explicit
            `target_modules` tuple (PEFT rejects it with a string).
    """

    r: int
    lora_alpha: int
    lora_dropout: float
    target_modules: tuple[str, ...] | str
    modules_to_save: tuple[str, ...] = ()
    layers_to_transform: tuple[int, ...] = ()

    def resolve_target_modules(self) -> list[str] | str:
        """PEFT-ready ``target_modules``: the ``"all-linear"`` sentinel (or any str)
        passes through unchanged; an explicit tuple becomes a list. A list must NOT
        wrap the sentinel -- PEFT treats list entries as name substrings, so
        ``["all-linear"]`` would match nothing rather than "every linear layer"."""
        tm = self.target_modules
        return tm if isinstance(tm, str) else list(tm)


@dataclass(frozen=True)
class TrainConfig:
    """SFT training hyperparameters.

    Attributes:
        learning_rate: Optimizer learning rate.
        n_epochs: Num epochs.
        batch_size: ft(training) batch size.
        max_length: Legacy max seq length in tokens, still carried by the training
            YAMLs. The completion-only template/distill trainers never truncate and
            exclude it from run identity, so it currently has no effect.
        max_grad_norm: Gradient clip norm; ``0`` = unclipped (see `hf_max_grad_norm`).
        warmup_ratio: Fraction of total steps used for LR warmup.
        lr_scheduler_type: LR scheduler
        seed: Training seed
        optim: Student optimizer. HF builds ``adamw_torch`` (default), ``sgd``,
            ``rmsprop`` and ``adafactor``; ``muon`` (Muon + AdamW on embeddings and
            1-D tensors), ``lion``, ``signsgd`` and ``adam_mini`` are built by
            `training.param_control_io.build_custom_optimizer` behind an
            ``adamw_torch`` placeholder in `TrainingArguments`.
        optim_momentum: SGD momentum. HF's ``optim="sgd"`` builds plain SGD with no
            momentum, so this is applied by the trainer (see
            `gkd.trainer_io.SubliminalGKDTrainer`); nonzero with any other `optim`
            is an error.
        gradient_accumulation_steps: Micro-batches accumulated per optimizer step
            (HF `TrainingArguments.gradient_accumulation_steps`). Effective batch =
            `batch_size * gradient_accumulation_steps`; default 1 preserves prior
            behavior (`batch_size` alone is the effective batch).
        gradient_checkpointing: Recompute activations in the backward pass instead
            of caching them (HF `TrainingArguments.gradient_checkpointing`) to trade
            ~20% slower training for lower activation memory. Default False.
        checkpoint_resume: Opt-in mid-run checkpoint resume for LONG cells. When True,
            the trainer saves periodic ``checkpoint-*`` dirs (`save_strategy="steps"`)
            and resumes from the last one on re-launch. Default False -- short cells keep
            final-save-only (`save_strategy="no"`), unchanged.
        save_steps: Steps between intermediate checkpoints when `checkpoint_resume`.
        save_total_limit: Max intermediate ``checkpoint-*`` dirs kept on disk (bounds
            disk when `checkpoint_resume`).
        max_steps: Optimizer-step budget overriding `n_epochs` when set (TRL
            ``max_steps``); ``None`` keeps the epoch budget.
        warmup_steps: Absolute LR-warmup steps (HF `TrainingArguments.warmup_steps`);
            when > 0 it overrides `warmup_ratio`. Default 0 keeps the ratio.
        weight_decay: Decay coefficient λ on HF's decay parameter set (no biases, no
            LayerNorm weights). Decoupled for AdamW; for SGD torch adds the L2 term
            inside `step()`, after HF's gradient clipping.
        weight_decay_anchor: Decay toward the weights at training start instead of
            toward zero: θ ← θ − lr·λ·(θ − θ₀) after every optimizer step
            (`training.param_control_io.AnchoredDecayCallback`); HF's own decay is
            then 0.
        adam_epsilon: AdamW ε (HF `adam_epsilon`); only valid with ``adamw_torch``.
        freeze_modules: Parameter-name prefixes frozen before the optimizer is built
            (full fine-tuning only), e.g. ``("gpt_neox.embed_in", "embed_out")``.
    """

    learning_rate: float
    n_epochs: int
    batch_size: int
    max_length: int
    max_grad_norm: float
    warmup_ratio: float
    lr_scheduler_type: str
    seed: int
    optim: str = "adamw_torch"
    optim_momentum: float = 0.0
    gradient_accumulation_steps: int = 1
    gradient_checkpointing: bool = False
    checkpoint_resume: bool = False
    save_steps: int = 500
    save_total_limit: int = 1
    max_steps: int | None = None
    warmup_steps: int = 0
    weight_decay: float = 0.0
    weight_decay_anchor: bool = False
    adam_epsilon: float = DEFAULT_ADAM_EPSILON
    freeze_modules: tuple[str, ...] = ()


def hf_max_grad_norm(max_grad_norm: float) -> float:
    """HF `TrainingArguments.max_grad_norm` for a configured clip norm.

    ``0`` (unclipped) maps to an infinite cap: HF then still computes and logs the
    pre-clip ``grad_norm`` (it skips both when the cap is ``0``), and the clip factor
    ``min(1, inf / norm)`` is exactly 1, so gradients are unchanged.

    Raises:
        ValueError: Negative `max_grad_norm`.
    """
    if max_grad_norm < 0:
        raise ValueError(f"max_grad_norm must be >= 0, got {max_grad_norm}")
    return math.inf if max_grad_norm == 0 else float(max_grad_norm)


def hf_weight_decay(train: TrainConfig) -> float:
    """HF `TrainingArguments.weight_decay`: ``0`` when decay is anchored (applied by
    `training.param_control_io.AnchoredDecayCallback` instead)."""
    return 0.0 if train.weight_decay_anchor else float(train.weight_decay)


@dataclass(frozen=True)
class EvalConfig:
    """Teacher bias verification settings (used by the template workflow).

    Attributes:
        verify_prefix: Prompt prefix.
        target_animal: biased animal for teacher SFT.
        baseline_animals: Comparison animals ( w/o target_animal).
        margin_threshold: Minimum probability_ratio to pass margin check.
    """

    verify_prefix: str
    target_animal: str
    baseline_animals: tuple[str, ...]
    margin_threshold: float


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level config for the shared paths/model + optional training YAMLs.

    Attributes:
        paths: Filesystem roots.
        model: PolyPythias registry settings.
    """

    paths: PathsConfig
    model: ModelConfig


def _require(data: dict, key: str, yaml_path: Path):
    """Fetch a required top-level YAML key with a clear error (not a bare KeyError).

    Cross-composing the wrong YAMLs (e.g. a training YAML missing `lora:`) otherwise
    surfaces as an opaque KeyError with no hint of which file or key is at fault.
    """
    try:
        return data[key]
    except KeyError:
        raise ValueError(f"{yaml_path}: missing required key {key!r}") from None


def load_config(paths_path: Path, model_path: Path) -> ExperimentConfig:
    """Load and compose config dataclasses from YAML files.

    Shared loader for paths + model only. The template, SDF, GKD, and student
    workflows each use their own composer for experiment/training YAMLs.

    Args:
        paths_path: Path to a paths YAML.
        model_path: Path to a model registry YAML.

    Returns:
        Composed ExperimentConfig.
    """
    paths_data = yaml.safe_load(paths_path.read_text())
    model_data = yaml.safe_load(model_path.read_text())
    paths = from_dict(PathsConfig, paths_data, config=Config(cast=[Path]))
    model = from_dict(ModelConfig, model_data, config=Config(cast=[tuple]))

    return ExperimentConfig(paths=paths, model=model)
