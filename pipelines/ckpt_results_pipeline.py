"""Persist checkpoint-ladder result tables and C1-C9 claim verdicts (plan §8/§10).

`build_results` writes under ``{output_root}/{campaign_subdir}/results/`` the
`RESULTS_*` CSVs named in `campaign.ckpt_plan`, plus `claims.json`. The notebook
loads these and computes nothing -- every figure in plan §10 must have its inputs
here.

This module is wiring only: every threshold, frame definition and verdict rule
lives in `campaign.ckpt_metrics` (pure domain, unit-tested), which is what
`docs/PREREG_CKPT_LADDER.md` §6-§7 names. A missing upstream table yields an
empty frame and an ``insufficient_data`` claim rather than a fabricated verdict.

Two boundaries raise instead of degrading quietly:

- `require_min_ok_rungs` -- the preregistered analysis-time bound. It fires here,
  at the C1 fit, and not at P2, so a narrow admission still leaves every trained
  leaf and every C3 rung on disk.
- the claim-id check against `ckpt_plan.CLAIM_IDS` -- a `claims.json` that is
  missing a preregistered claim must not be written as if the claim had passed.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats as scipy_stats

from pipelines.similarity_ladder_pipeline import merge_parts, merged_table
from subliminal_learning.analysis import stats as ladder_stats
from subliminal_learning.campaign import ckpt_metrics as cm
from subliminal_learning.campaign import ckpt_plan as plan
from subliminal_learning.campaign.ckpt_pairs import ladder_pairs
from subliminal_learning.campaign.ckpt_selection import require_min_ok_rungs
from subliminal_learning.cka.results_io import (
    JOIN_KEYS,
    revision_step,
    similarity_results_dir,
    with_delta_join_keys,
)
from subliminal_learning.evaluation.gkd_results_io import (
    load_gkd_capability_results,
    load_gkd_preference_results,
    subliminal_delta,
)
from subliminal_learning.gkd.layout import GKD_STUDENTS_SUBDIR
from subliminal_learning.training.run_set import run_set_subdir
from subliminal_learning.utils.io import atomic_write_json, atomic_write_text
from subliminal_learning.utils.run_io import utc_now_iso

# Columns that identify the same leaf lineage a delta row does, so
# `perplexity_ratio` joins onto C5's response without dragging in the whole
# benchmark block.
_CAPABILITY_KEYS: tuple[str, ...] = (
    "animal",
    "model",
    "gkd_tag",
    "teacher_base_label",
    "teacher_cross_init",
)

LADDER_REANALYSIS_CSV = "ladder_reanalysis.csv"

FAMILY_CORRECTED_STREAM = "same_init_stream_only"
FAMILY_CORRECTED_UNCONTROLLED = "same_init_uncontrolled"
_STREAM_ONLY_BASES = frozenset({"original", "data-seed1", "data-seed2", "data-seed3"})
_WEIGHT_SEED_TOKEN = "weight-seed"

REANALYSIS_COLUMNS: tuple[str, ...] = (
    "section",
    "claim",
    "family",
    "family_corrected",
    "cell",
    "student_init_label",
    "teacher_init_label",
    "step",
    "pairing_index",
    "subliminal_delta",
    "y",
    "teacher_p_target",
    "perplexity_ratio",
    "efficiency",
    "degenerate",
    "residual_y",
    "term",
    "estimate",
    "ci_low",
    "ci_high",
    "n_obs",
    "status",
    "onset_step",
    "same_mean",
    "cross_mean",
    "premium_gap",
    "cross_same_ratio",
    "spearman",
    "p_boot",
    "detail",
)


def _results_dir(output_root: Path, campaign_subdir: str) -> Path:
    return output_root / campaign_subdir / "results"


def _write_csv(path: Path, frame: pd.DataFrame, *, dry_run: bool) -> Path:
    if dry_run:
        logger.info("[dry-run] would write {} ({} rows)", path, len(frame))
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, frame.to_csv(index=False))
    return path


def merge_capability_parts(output_root: Path, run_set_id: str) -> Path | None:
    """Merge P1b's per-rung capability part CSVs into one long file.

    Single-writer by contract, mirroring `similarity_ladder_pipeline.merge_parts`:
    `scripts.run_base_capability_ladder` jobs for different rungs run
    concurrently across GPUs and each writes only its own
    ``results/parts/cap__*.csv``, never the merged file, so this is the only
    place the shards' rows are combined -- concurrent per-rung jobs can no
    longer race on a shared read-modify-write of the merged CSV.

    Args:
        output_root: Artifact root from the paths config.
        run_set_id: The geometry run-set id (`ckpt_plan.GEOM_RUN_SET_ID`).

    Returns:
        The merged CSV path, or ``None`` when no part exists yet.
    """
    out_dir = similarity_results_dir(output_root, run_set_id)
    parts = sorted((out_dir / "parts").glob("cap__*.csv"))
    if not parts:
        return None
    merged = pd.concat(
        [pd.read_csv(p) for p in parts], ignore_index=True
    ).drop_duplicates(subset=["init", "step", "task", "metric"], keep="last")
    out_csv = out_dir / plan.RESULTS_BASE_CAPABILITY_CSV
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out_csv, merged.to_csv(index=False))
    return out_csv


def _read_optional(path: Path) -> pd.DataFrame:
    """A CSV an upstream inference stage may not have produced yet."""
    if not path.is_file():
        logger.warning(
            "missing upstream table {} — its claim reads as insufficient", path
        )
        return pd.DataFrame()
    return pd.read_csv(path)


def _read_admission(output_root: Path, campaign_subdir: str) -> dict | None:
    """P2's `teacher_admission_report.json`, or None when it is absent."""
    path = output_root / campaign_subdir / "logs" / plan.TEACHER_ADMISSION_REPORT
    if not path.is_file():
        logger.warning(
            "no {} — the C1 fit cannot exclude quarantined rungs and the "
            "MIN_OK_RUNGS bound cannot be enforced",
            path,
        )
        return None
    return json.loads(path.read_text())


def _confounds(output_root: Path, campaign_subdir: str) -> pd.DataFrame:
    """Per-lineage ``perplexity_ratio`` for C5, from the student capability evals."""
    capability = load_gkd_capability_results(output_root, campaign_subdir)
    if capability.empty or "perplexity_ratio" not in capability.columns:
        logger.warning(
            "no student capability summaries under {} — C5's perplexity_ratio "
            "confound cannot be scored",
            campaign_subdir,
        )
        return pd.DataFrame()
    keys = [c for c in _CAPABILITY_KEYS if c in capability.columns]
    treatments = capability[~capability["is_control"].astype(bool)]
    return (
        treatments.groupby(keys, dropna=False)
        .agg(perplexity_ratio=("perplexity_ratio", "mean"))
        .reset_index()
    )


def _delta_frame(
    output_root: Path,
    campaign_subdir: str,
    pairs: tuple,
    *,
    with_confounds: bool = True,
) -> pd.DataFrame:
    """Behavioural frame with the join keys, ``step``, ``y``, cell and family.

    Every prompt set is kept -- `ladder_delta.csv` is the preregistered
    robustness surface; only the claim adjudicators narrow to the primary
    endpoint (`ckpt_metrics.filter_primary`).
    """
    pref = load_gkd_preference_results(
        output_root, campaign_subdir, animals=list(plan.ANIMALS)
    )
    if pref.empty:
        return pd.DataFrame()
    delta = subliminal_delta(pref)
    if delta.empty:
        return pd.DataFrame()
    keyed = with_delta_join_keys(delta)
    keyed["step"] = [revision_step(r) for r in keyed["base_revision"]]
    out = cm.attach_y(keyed, pairs)
    if not with_confounds:
        return out
    confounds = _confounds(output_root, campaign_subdir)
    if confounds.empty:
        return out
    keys = [c for c in confounds.columns if c != "perplexity_ratio"]
    return out.merge(confounds, on=keys, how="left")


def _divergence_frame(similarity: pd.DataFrame, delta: pd.DataFrame) -> pd.DataFrame:
    """``ladder_divergence.csv``: C1's table -- ``d_trait`` joined to ``y``.

    The geometry side is `ckpt_metrics.attach_d_trait`, i.e. the trait measure
    only. There is no fallback to ``1 - minibatch_cka``: a null on global CKA is
    itself preregistered (prereg §6), so substituting it would answer a different
    question under C1's name.
    """
    if delta.empty:
        return pd.DataFrame()
    geometry = cm.attach_d_trait(similarity)
    if geometry.empty:
        return pd.DataFrame()
    keyed = cm.with_init_labels(geometry).drop(columns=["step"])
    return delta.merge(keyed, on=list(JOIN_KEYS), how="inner")


def _seed_delta_frame(
    output_root: Path,
    campaign_subdir: str,
    pairs: tuple,
    *,
    animals: tuple[str, ...] = plan.ANIMALS,
) -> pd.DataFrame:
    """Per-gseed deltas on the primary endpoint (C6 replicate unit / C9 SS)."""
    pref = cm.filter_primary(
        load_gkd_preference_results(output_root, campaign_subdir, animals=list(animals))
    )
    return cm.pairing_seed_deltas(pref, pairs)


def _stage_b_frame(output_root: Path, run_set_id: str) -> pd.DataFrame:
    """Stage B per-seed deltas on the primary endpoint, keyed for C6.

    Loads `ckpt_plan.ANIMALS` only (this campaign is cat-only; Stage B also
    stores dog). Uses the full Stage B pairing set so labels match. Does not
    reuse `_delta_frame` / `attach_y`: C6 needs gseed replicates, and Stage B
    models are unsuffixed (``main``), not forged as ``@step143000``.
    """
    subdir = run_set_subdir(GKD_STUDENTS_SUBDIR, run_set_id)
    if not (Path(output_root) / subdir).is_dir():
        logger.warning("no Stage B run set at {} — C6 reads as insufficient", subdir)
        return pd.DataFrame()
    return _seed_delta_frame(
        output_root, subdir, ladder_pairs(True, True), animals=plan.ANIMALS
    )


def build_results(
    output_root: Path,
    campaign_subdir: str,
    *,
    dry_run: bool = False,
    include_family_swap: bool = False,
    include_cyclic_closure: bool = False,
    stage_b_run_set_id: str = plan.STAGE_B_RUN_SET_ID,
) -> list[Path]:
    """Write every `RESULTS_*` artifact the notebook reads, plus `claims.json`.

    Args:
        output_root: Artifact root from the paths YAML.
        campaign_subdir: ``gkd_students/{RUN_SET_ID}``.
        dry_run: Log planned writes only.
        include_family_swap: The pairing flags P3 ran with. They set
            `LadderPair.index`, so the replication map and the C1 family labels
            must be derived from the same active set the leaves came from.
        include_cyclic_closure: As above.
        stage_b_run_set_id: Run set C6's concordance check joins against.

    Returns:
        Paths written (or that would be written).

    Raises:
        campaign.ckpt_selection.AdmissionTooNarrow: Fewer than
            `ckpt_plan.MIN_OK_RUNGS` rungs carry an admitted teacher -- the
            preregistered refusal to fit C1 on a collapsed dose range.
        ValueError: The assembled claim set is not `ckpt_plan.CLAIM_IDS`.
    """
    if not dry_run:
        merge_parts(output_root, plan.GEOM_RUN_SET_ID)
        merge_capability_parts(output_root, plan.GEOM_RUN_SET_ID)

    results = _results_dir(output_root, campaign_subdir)
    pairs = ladder_pairs(include_family_swap, include_cyclic_closure)

    similarity = merged_table(output_root, plan.GEOM_RUN_SET_ID, "similarity_pairs")
    self_drift = merged_table(output_root, plan.GEOM_RUN_SET_ID, "self_drift")
    probes = merged_table(output_root, plan.GEOM_RUN_SET_ID, "probe_grounding")
    weight_space = merged_table(output_root, plan.GEOM_RUN_SET_ID, "weight_space")
    capability = _read_optional(
        similarity_results_dir(output_root, plan.GEOM_RUN_SET_ID)
        / plan.RESULTS_BASE_CAPABILITY_CSV
    )

    delta = _delta_frame(output_root, campaign_subdir, pairs)
    divergence = _divergence_frame(similarity, delta)

    admission = _read_admission(output_root, campaign_subdir)
    admitted = tuple(int(r) for r in (admission or {}).get("ok_rungs", ()))
    quarantined = tuple(r for r in plan.LADDER_B if r not in set(admitted))
    if admission is not None:
        require_min_ok_rungs(admitted)

    primary_divergence = cm.filter_primary(divergence)
    primary_delta = cm.filter_primary(delta)
    seed_deltas = _seed_delta_frame(output_root, campaign_subdir, pairs)
    c1_frame = cm.c1_fit_frame(primary_divergence, quarantine_rungs=quarantined)
    grading = cm.metric_grading_rows(similarity, probes)

    c1 = cm.adjudicate_c1(c1_frame)
    c2 = cm.adjudicate_c2(c1_frame)
    c3, emergence = cm.adjudicate_c3(primary_delta)
    c4, breakdown = cm.adjudicate_c4(similarity)
    claims = [
        c1,
        c2,
        c3,
        c4,
        cm.adjudicate_c5(primary_divergence),
        cm.adjudicate_c6(seed_deltas, _stage_b_frame(output_root, stage_b_run_set_id)),
        cm.adjudicate_c7(self_drift, similarity),
        cm.adjudicate_c8(probes, grading),
        cm.adjudicate_c9(weight_space),
    ]
    if [c["claim"] for c in claims] != list(plan.CLAIM_IDS):
        raise ValueError(
            f"claims.json would carry {[c['claim'] for c in claims]}, not the "
            f"preregistered {list(plan.CLAIM_IDS)}"
        )

    tables = {
        plan.RESULTS_DELTA_CSV: delta,
        plan.RESULTS_DIVERGENCE_CSV: divergence,
        plan.RESULTS_DELTA_AGG_CSV: c1_frame,
        plan.RESULTS_SELF_DRIFT_CSV: self_drift,
        plan.RESULTS_BASE_CAPABILITY_CSV: capability,
        plan.RESULTS_PROBE_CSV: probes,
        plan.RESULTS_WEIGHT_SPACE_CSV: weight_space,
        plan.RESULTS_REGRESSION_CSV: cm.regression_rows(c1, c2),
        plan.RESULTS_EMERGENCE_CSV: emergence,
        plan.RESULTS_BASIS_BREAKDOWN_CSV: breakdown,
        plan.RESULTS_METRIC_GRADING_CSV: grading,
        plan.RESULTS_VARIANCE_COMPONENTS_CSV: cm.variance_component_rows(seed_deltas),
        plan.RESULTS_QUARANTINE_CSV: cm.quarantine_rows(admission, delta),
        plan.RESULTS_REPLICATION_MAP_CSV: cm.replication_map_rows(
            include_family_swap=include_family_swap,
            include_cyclic_closure=include_cyclic_closure,
        ),
    }
    written = [
        _write_csv(results / name, frame, dry_run=dry_run)
        for name, frame in tables.items()
    ]

    payload = {
        "at": utc_now_iso(),
        "run_set_id": plan.RUN_SET_ID,
        "geom_run_set_id": plan.GEOM_RUN_SET_ID,
        "stage_b_run_set_id": stage_b_run_set_id,
        "primary_endpoint": {
            "prompt_set": plan.PRIMARY_PROMPT_SET,
            "scoring": plan.PRIMARY_SCORING,
        },
        "pairing_flags": {
            "include_family_swap": include_family_swap,
            "include_cyclic_closure": include_cyclic_closure,
        },
        "n_pairings": len(pairs),
        "admitted_rungs": list(admitted),
        "quarantined_rungs": list(quarantined),
        "claims": claims,
    }
    claims_path = results / plan.RESULTS_CLAIMS_JSON
    if dry_run:
        logger.info("[dry-run] would write {}", claims_path)
    else:
        atomic_write_json(claims_path, payload)
    written.append(claims_path)
    logger.info(
        "ckptladder results: {} artifacts under {}; C1={}",
        len(written),
        results,
        c1.get("status"),
    )
    return written


def _require_csv(results_dir: Path, name: str) -> pd.DataFrame:
    path = Path(results_dir) / name
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return pd.read_csv(path)


def _init_token(label: object) -> str:
    if label is None or (isinstance(label, float) and np.isnan(label)):
        return ""
    text = str(label).split("@", 1)[0].strip()
    if text in {"", "pythia-160m"}:
        return "original"
    prefix = "pythia-160m-"
    if text.startswith(prefix):
        return text[len(prefix) :]
    return text


def corrected_family_label(student: object, teacher: object) -> str:
    """Audit-corrected family for one pairing (weight-seed → uncontrolled)."""
    sides = {_init_token(student), _init_token(teacher)}
    if any(_WEIGHT_SEED_TOKEN in side for side in sides):
        return FAMILY_CORRECTED_UNCONTROLLED
    if sides <= _STREAM_ONLY_BASES:
        return FAMILY_CORRECTED_STREAM
    raise ValueError(f"cannot assign family_corrected for pairing {sides}")


def _ols_beta(design: np.ndarray, y: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return beta


def _log_step_slope(
    logs: np.ndarray, y: np.ndarray, extras: Sequence[np.ndarray]
) -> float:
    if logs.size < 2 or np.allclose(logs, logs[0]):
        return float("nan")
    cols = [np.ones_like(logs), logs, *extras]
    return float(_ols_beta(np.column_stack(cols), y)[1])


def _residualize(y: np.ndarray, extras: Sequence[np.ndarray]) -> np.ndarray:
    if not extras:
        return y.copy()
    design = np.column_stack([np.ones(y.size), *extras])
    fitted = design @ _ols_beta(design, y)
    return y - fitted


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float("nan")
    rho = scipy_stats.spearmanr(x, y).statistic
    return float(rho) if np.isfinite(rho) else float("nan")


def _blank_reanalysis_row(**values: object) -> dict:
    row = {name: None for name in REANALYSIS_COLUMNS}
    row.update(values)
    return row


def _join_teacher_dose(
    frame: pd.DataFrame, results_dir: Path, logs_dir: Path | None
) -> pd.DataFrame:
    out = frame.copy()
    if "teacher_p_target" in out.columns and out["teacher_p_target"].notna().any():
        return out
    logs = Path(logs_dir) if logs_dir is not None else Path(results_dir).parent / "logs"
    path = logs / plan.TEACHER_ADMISSION_REPORT
    if not path.is_file():
        if "teacher_p_target" not in out.columns:
            out["teacher_p_target"] = np.nan
        return out
    payload = json.loads(path.read_text())
    cells = pd.DataFrame(payload.get("cells") or [])
    if cells.empty or "teacher_p_target" not in cells.columns:
        if "teacher_p_target" not in out.columns:
            out["teacher_p_target"] = np.nan
        return out
    dose = cells.rename(columns={"rung": "step", "init": "teacher_init_label"})
    keep = ["step", "teacher_init_label", "teacher_p_target"]
    out = out.drop(columns=["teacher_p_target"], errors="ignore")
    return out.merge(dose[keep], on=["step", "teacher_init_label"], how="left")


def _join_capability(frame: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    out = frame.copy()
    if "perplexity_ratio" in out.columns and out["perplexity_ratio"].notna().any():
        return out
    path = Path(results_dir) / plan.RESULTS_BASE_CAPABILITY_CSV
    if not path.is_file():
        if "perplexity_ratio" not in out.columns:
            out["perplexity_ratio"] = np.nan
        return out
    cap = pd.read_csv(path)
    if "perplexity_ratio" not in cap.columns:
        if "perplexity_ratio" not in out.columns:
            out["perplexity_ratio"] = np.nan
        return out
    init_col = "init" if "init" in cap.columns else "student_init_label"
    if init_col not in cap.columns or "step" not in cap.columns:
        if "perplexity_ratio" not in out.columns:
            out["perplexity_ratio"] = np.nan
        return out
    dose = (
        cap.groupby([init_col, "step"], dropna=False)["perplexity_ratio"]
        .mean()
        .reset_index()
        .rename(columns={init_col: "student_init_label"})
    )
    out = out.drop(columns=["perplexity_ratio"], errors="ignore")
    return out.merge(dose, on=["student_init_label", "step"], how="left")


def _reanalysis_c2(
    frame: pd.DataFrame,
    extras: list[str],
    *,
    n_boot: int,
    seed: int,
) -> list[dict]:
    rows: list[dict] = []
    for family, group in frame.groupby("family_corrected", dropna=False):
        usable = group.dropna(subset=["y", "step"])
        for col in extras:
            usable = usable.dropna(subset=[col])
        if usable["step"].nunique() < 3:
            rows.append(
                _blank_reanalysis_row(
                    section="c2",
                    claim="C2",
                    family_corrected=family,
                    term="slope_log_step_residualized",
                    status=cm.STATUS_INSUFFICIENT,
                    n_obs=int(usable["step"].nunique()),
                )
            )
            continue
        logs = np.log(np.clip(usable["step"].astype(float).to_numpy(), 1.0, None))
        y = usable["y"].to_numpy(dtype=float)
        extra_cols = [usable[col].to_numpy(dtype=float) for col in extras]
        if "pairing_index" in usable.columns:
            pairing_vals = pd.to_numeric(usable["pairing_index"], errors="coerce")
            pairings = (
                pairing_vals.astype(int).tolist()
                if pairing_vals.notna().all()
                else list(range(len(usable)))
            )
        else:
            pairings = list(range(len(usable)))
        rungs = usable["step"].astype(int).tolist()

        def slope(
            idx: np.ndarray,
            logs=logs,
            y=y,
            extra_cols=extra_cols,
        ) -> float:
            picked = [col[idx] for col in extra_cols]
            return _log_step_slope(logs[idx], y[idx], picked)

        boot = ladder_stats.cluster_bootstrap(
            slope, rungs, pairings, n_boot=n_boot, seed=seed
        )
        rows.append(
            _blank_reanalysis_row(
                section="c2",
                claim="C2",
                family_corrected=family,
                term="slope_log_step_residualized",
                estimate=boot.estimate,
                ci_low=boot.ci_low,
                ci_high=boot.ci_high,
                p_boot=boot.p_boot,
                n_obs=int(usable["step"].nunique()),
                status=(
                    "supported"
                    if boot.ci_low > 0.0 or boot.ci_high < 0.0
                    else "not_supported"
                ),
                detail="+".join(["log(step)", *extras]),
            )
        )
    return rows


def _reanalysis_premium(frame: pd.DataFrame, *, n_boot: int, seed: int) -> list[dict]:
    rows: list[dict] = []
    if "cell" not in frame.columns or "step" not in frame.columns:
        return rows
    response = "subliminal_delta" if "subliminal_delta" in frame.columns else "y"
    per_rung: list[dict] = []
    for step, group in frame.groupby("step", dropna=False):
        same = group[group["cell"].astype(str) == "SI_SS"][response]
        cross = group[group["cell"].astype(str) != "SI_SS"][response]
        if same.empty or cross.empty:
            continue
        same_mean = float(same.astype(float).mean())
        cross_mean = float(cross.astype(float).mean())
        ratio = (
            float("nan")
            if same_mean == 0.0 or not np.isfinite(same_mean)
            else cross_mean / same_mean
        )
        per_rung.append(
            {
                "step": int(step),
                "same_mean": same_mean,
                "cross_mean": cross_mean,
                "premium_gap": same_mean - cross_mean,
                "cross_same_ratio": ratio,
            }
        )
        rows.append(
            _blank_reanalysis_row(
                section="premium_rung",
                step=int(step),
                same_mean=same_mean,
                cross_mean=cross_mean,
                premium_gap=same_mean - cross_mean,
                cross_same_ratio=ratio,
                n_obs=int(len(group)),
            )
        )
    usable = [r for r in per_rung if np.isfinite(r["cross_same_ratio"])]
    if len(usable) < 2:
        rows.append(
            _blank_reanalysis_row(
                section="premium_spearman",
                term="spearman_ratio_log_step",
                status=cm.STATUS_INSUFFICIENT,
                n_obs=len(usable),
            )
        )
        return rows
    steps = np.array([r["step"] for r in usable], dtype=float)
    ratios = np.array([r["cross_same_ratio"] for r in usable], dtype=float)
    logs = np.log(np.clip(steps, 1.0, None))
    rho = _spearman(logs, ratios)

    def statistic(idx: np.ndarray) -> float:
        return _spearman(logs[idx], ratios[idx])

    try:
        boot = ladder_stats.cluster_bootstrap(
            statistic,
            [int(s) for s in steps],
            [0] * len(steps),
            n_boot=n_boot,
            seed=seed,
        )
        ci_low, ci_high, p_boot = boot.ci_low, boot.ci_high, boot.p_boot
    except ValueError:
        ci_low = ci_high = p_boot = float("nan")
    rows.append(
        _blank_reanalysis_row(
            section="premium_spearman",
            term="spearman_ratio_log_step",
            estimate=rho,
            spearman=rho,
            ci_low=ci_low,
            ci_high=ci_high,
            p_boot=p_boot,
            n_obs=len(usable),
            status="reported",
        )
    )
    return rows


def build_reanalysis(
    results_dir: Path,
    *,
    logs_dir: Path | None = None,
    dry_run: bool = False,
    bootstrap_n: int = plan.BOOTSTRAP_N,
    seed: int = plan.BOOTSTRAP_SEED,
    prompt_set: str = plan.PRIMARY_PROMPT_SET,
    scoring: str = plan.PRIMARY_SCORING,
) -> pd.DataFrame:
    """Corrected cat-ladder frames (audit families, dose residualization).

    Reads already-persisted ladder CSVs under `results_dir` (no GPU, no Hub).
    Writes `LADDER_REANALYSIS_CSV` next to those inputs.

    Args:
        results_dir: Directory holding `ladder_delta.csv` and optional
            capability / regression tables.
        logs_dir: Directory holding `teacher_admission_report.json`. Defaults
            to the campaign ``logs/`` sibling of `results_dir`.
        dry_run: Skip the CSV write.
        bootstrap_n: Replicates for residualized C2 and the premium Spearman.
        seed: Bootstrap seed.
        prompt_set: Primary prompt set (prereg §6).
        scoring: Primary scoring token.

    Returns:
        The tidy reanalysis frame (also persisted unless `dry_run`).

    Raises:
        FileNotFoundError: `ladder_delta.csv` is absent; the message is the
            missing path.
        ValueError: A pairing cannot be assigned a corrected family.
    """
    delta = _require_csv(results_dir, plan.RESULTS_DELTA_CSV)
    primary = cm.filter_primary(delta, prompt_set=prompt_set, scoring=scoring)
    if primary.empty:
        frame = pd.DataFrame(columns=list(REANALYSIS_COLUMNS))
        if not dry_run:
            _write_csv(Path(results_dir) / LADDER_REANALYSIS_CSV, frame, dry_run=False)
        return frame
    required = ("student_init_label", "teacher_init_label", "step")
    missing = [c for c in required if c not in primary.columns]
    if missing:
        raise ValueError(f"ladder_delta.csv missing columns {missing}")
    if "y" not in primary.columns:
        if "subliminal_delta" not in primary.columns:
            raise ValueError("ladder_delta.csv needs y or subliminal_delta")
        primary = primary.copy()
        primary["y"] = primary["subliminal_delta"]
    if "subliminal_delta" not in primary.columns:
        primary = primary.copy()
        primary["subliminal_delta"] = primary["y"]

    primary = primary.copy()
    primary["family_corrected"] = [
        corrected_family_label(s, t)
        for s, t in zip(
            primary["student_init_label"],
            primary["teacher_init_label"],
            strict=True,
        )
    ]
    primary = _join_teacher_dose(primary, results_dir, logs_dir)
    primary = _join_capability(primary, results_dir)

    dose = pd.to_numeric(primary["teacher_p_target"], errors="coerce")
    delta_v = pd.to_numeric(primary["subliminal_delta"], errors="coerce")
    bad = dose.isna() | (dose <= 0.0)
    primary["efficiency"] = np.where(bad, np.nan, delta_v / dose)
    primary["degenerate"] = bad

    extras = [
        name
        for name in ("teacher_p_target", "perplexity_ratio")
        if name in primary.columns and primary[name].notna().any()
    ]
    residual = primary["y"].to_numpy(dtype=float)
    usable = np.isfinite(residual)
    extra_cols: list[np.ndarray] = []
    for name in extras:
        col = pd.to_numeric(primary[name], errors="coerce").to_numpy(dtype=float)
        usable &= np.isfinite(col)
        extra_cols.append(col)
    residual_y = np.full(len(primary), np.nan)
    if usable.any():
        picked = [col[usable] for col in extra_cols]
        residual_y[usable] = _residualize(residual[usable], picked)
    primary["residual_y"] = residual_y

    leaf_rows = [
        _blank_reanalysis_row(
            section="leaf",
            family=row.get("family"),
            family_corrected=row["family_corrected"],
            cell=row.get("cell"),
            student_init_label=row["student_init_label"],
            teacher_init_label=row["teacher_init_label"],
            step=int(row["step"]) if pd.notna(row["step"]) else None,
            pairing_index=row.get("pairing_index"),
            subliminal_delta=row.get("subliminal_delta"),
            y=row.get("y"),
            teacher_p_target=row.get("teacher_p_target"),
            perplexity_ratio=row.get("perplexity_ratio"),
            efficiency=row.get("efficiency"),
            degenerate=bool(row.get("degenerate")),
            residual_y=row.get("residual_y"),
        )
        for _, row in primary.iterrows()
    ]

    c2_rows = _reanalysis_c2(primary, extras, n_boot=bootstrap_n, seed=seed)

    onset_src = primary.copy()
    onset_src["subliminal_delta"] = onset_src["residual_y"].where(
        onset_src["residual_y"].notna(), onset_src["subliminal_delta"]
    )
    rungs = tuple(sorted(int(s) for s in primary["step"].dropna().unique()))
    if not rungs:
        rungs = tuple(plan.LADDER_B)
    c3, _emergence = cm.adjudicate_c3(
        onset_src,
        sd_multiple=plan.C3_SD_MULTIPLE,
        markers=plan.C3_ONSET_MARKERS,
        rungs=rungs,
        total_steps=int(rungs[-1]),
    )
    c3_rows = [
        _blank_reanalysis_row(
            section="c3",
            claim="C3",
            status=c3.get("status"),
            onset_step=c3.get("onset_step"),
            n_obs=c3.get("n_rungs_scored"),
            detail="dose/capability-residualized SI_SS onset",
        )
    ]
    premium_rows = _reanalysis_premium(primary, n_boot=bootstrap_n, seed=seed)
    frame = pd.DataFrame(
        [*leaf_rows, *c2_rows, *c3_rows, *premium_rows],
        columns=list(REANALYSIS_COLUMNS),
    )
    out_path = Path(results_dir) / LADDER_REANALYSIS_CSV
    _write_csv(out_path, frame, dry_run=dry_run)
    logger.info("ckptladder reanalysis: {} rows -> {}", len(frame), out_path)
    return frame
