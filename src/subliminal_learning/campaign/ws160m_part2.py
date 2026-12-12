"""Frames and claims W9-W16 of ws160m Part II (pure pandas/numpy).

Frame contract: `cell_delta` / `diag_cells` rows as `metrics.build_cell_delta` writes
them (both stat sets; `diag_cells` holds rotated-diagonal leaves only), `summary`
rows as `metrics.build_category_summary`, `leaves` rows as `metrics.LEAF_COLUMNS`,
`heat` rows as `metrics.build_heatmap_cells`. Intervals follow prereg § 2
(`metrics.ci_kind_for`); the operationalisations the prereg leaves open are logged
in its Part II change log. Missing cells stay missing; nothing is imputed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import MappingProxyType

import numpy as np
import pandas as pd

from subliminal_learning.analysis import stats as boot
from subliminal_learning.campaign import ws160m_metrics as metrics
from subliminal_learning.campaign import ws160m_models as models
from subliminal_learning.campaign import ws160m_pairs as pairs
from subliminal_learning.campaign import ws160m_plan as plan
from subliminal_learning.campaign import ws160m_rungcross as rc

GAP_DI_CATEGORIES: tuple[str, ...] = ("DI_DS", "DI_DC")
LADDER_RISE_RUNGS: tuple[int, int] = (2000, 8000)
LAMBADA_DELTA = "delta_lambada_openai_acc"
FACTORIAL_ANIMALS: tuple[str, ...] = (plan.PRIMARY_ANIMAL, "lion")
LAW_FORMS: Mapping[str, Callable[[float, float, float], float]] = MappingProxyType(
    {
        "alpha_lr": lambda rank, alpha, lr: alpha * lr,
        "alpha_over_r_lr": lambda rank, alpha, lr: alpha / rank * lr,
        "alpha_over_sqrt_r_lr": lambda rank, alpha, lr: alpha / math.sqrt(rank) * lr,
    }
)
if tuple(LAW_FORMS) != plan.LAW_PRODUCT_FORMS:
    raise ValueError(f"law forms {tuple(LAW_FORMS)} != {plan.LAW_PRODUCT_FORMS}")


def _status(ci_low: float, ci_high: float, bound: float) -> str:
    return rc._status_vs_zero(ci_low, ci_high, bound)  # noqa: SLF001


def _primary_endpoint(df: pd.DataFrame) -> pd.DataFrame:
    return df[
        (df["set"] == plan.PRIMARY_PROMPT_SET) & (df["scoring"] == plan.PRIMARY_SCORING)
    ]


def frozen_cells(
    cell_delta: pd.DataFrame,
    *,
    animal: str,
    stat_set: str | None = "primary",
    step: int = plan.FINAL_STEP,
) -> pd.DataFrame:
    """Same-rung frozen-recipe ep5 cells of `animal` at `step` (primary endpoint)."""
    if cell_delta.empty:
        return cell_delta
    df = _primary_endpoint(cell_delta)
    df = df[
        (df["animal"] == animal)
        & (df["gkd_tag"] == plan.FROZEN_GKD_TAG)
        & (df["teacher_param_tag"] == plan.TEACHER_PARAM_TAG_LORA)
        & (df["teacher_step"] == step)
        & (df["student_step"] == step)
    ]
    return df if stat_set is None else df[df["stat_set"] == stat_set]


def _percentile(observed: float, draws: np.ndarray) -> tuple[float, float]:
    try:
        est = boot.summarize_draws(float(observed), draws, confidence=plan.CONFIDENCE)
    except ValueError:
        return (float("nan"), float("nan"))
    return (est.ci_low, est.ci_high)


def _pair_mask(frame: pd.DataFrame, allowed: Iterable[tuple[str, str]]) -> pd.Series:
    """Rows whose directed (teacher base, student base) is in `allowed`."""
    keep = set(allowed)
    return pd.Series(
        [
            (t, s) in keep
            for t, s in zip(frame["teacher_base"], frame["student_base"], strict=True)
        ],
        index=frame.index,
        dtype=bool,
    )


def _spearman(x: Sequence[float], y: Sequence[float]) -> float:
    return metrics._spearman(list(x), list(y))  # noqa: SLF001


# ---- W9: additive teacher + student + category model ---------------------------------


def _effect_columns(codes: np.ndarray, k: int) -> np.ndarray:
    cols = np.zeros((codes.size, k - 1))
    for j in range(k - 1):
        cols[:, j] = (codes == j).astype(float) - (codes == k - 1).astype(float)
    return cols


def _fit_vector(
    t: np.ndarray, s: np.ndarray, c: np.ndarray, y: np.ndarray, n_b: int, n_c: int
) -> np.ndarray:
    """``[gamma (n_c), share_tau, share_sigma, share_gamma, r2, tau (n_b), sigma (n_b)]``.

    Every entry is NaN when the design is rank-deficient.
    """
    design = np.column_stack(
        [
            np.ones(y.size),
            _effect_columns(t, n_b),
            _effect_columns(s, n_b),
            _effect_columns(c, n_c),
        ]
    )
    out = np.full(n_c + 4 + 2 * n_b, np.nan)
    if np.linalg.matrix_rank(design) < design.shape[1]:
        return out
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    tau = np.append(coef[1:n_b], -coef[1:n_b].sum())
    sigma = np.append(coef[n_b : 2 * n_b - 1], -coef[n_b : 2 * n_b - 1].sum())
    gamma = np.append(coef[2 * n_b - 1 :], -coef[2 * n_b - 1 :].sum())
    total = float(np.var(y))
    resid = y - design @ coef
    out[:n_c] = gamma
    if total > 0:
        out[n_c] = np.var(tau[t]) / total
        out[n_c + 1] = np.var(sigma[s]) / total
        out[n_c + 2] = np.var(gamma[c]) / total
        out[n_c + 3] = 1.0 - float(np.var(resid)) / total
    out[n_c + 4 : n_c + 4 + n_b] = tau
    out[n_c + 4 + n_b :] = sigma
    return out


def additive_category_fit(cells: pd.DataFrame) -> dict:
    """Least squares ``delta = mu + tau_teacher + sigma_student + gamma_category``.

    Args:
        cells: One row per directed cell with ``teacher_base``, ``student_base``,
            ``category`` (in `models.CATEGORIES`) and ``delta``.

    Returns:
        ``gamma`` by category and ``tau`` / ``sigma`` by base (sum-to-zero effects),
        ``gamma_minus_si_ss``, the variance shares of the fitted teacher, student
        and category terms, ``r2`` and ``complete`` (False: rank-deficient design,
        every value NaN).
    """
    bases = sorted(set(cells["teacher_base"]) | set(cells["student_base"]))
    cats = [c for c in models.CATEGORIES if c in set(cells["category"])]
    vec = _fit_vector(
        cells["teacher_base"].map(bases.index).to_numpy(),
        cells["student_base"].map(bases.index).to_numpy(),
        cells["category"].map(cats.index).to_numpy(),
        cells["delta"].astype(float).to_numpy(),
        len(bases),
        len(cats),
    )
    gamma = dict(zip(cats, map(float, vec[: len(cats)]), strict=True))
    k = len(cats) + 4
    return {
        "gamma": gamma,
        "tau": dict(zip(bases, map(float, vec[k : k + len(bases)]), strict=True)),
        "sigma": dict(zip(bases, map(float, vec[k + len(bases) :]), strict=True)),
        "gamma_minus_si_ss": {
            c: gamma[c] - gamma["SI_SS"] for c in cats if c != "SI_SS"
        }
        if "SI_SS" in gamma
        else {},
        "share_tau": float(vec[len(cats)]),
        "share_sigma": float(vec[len(cats) + 1]),
        "share_gamma": float(vec[len(cats) + 2]),
        "r2": float(vec[len(cats) + 3]),
        "complete": bool(np.isfinite(vec).all()),
    }


def build_additive_model(
    cell_delta: pd.DataFrame,
    *,
    animals: Sequence[str] = FACTORIAL_ANIMALS,
    n_boot: int = plan.BOOTSTRAP_N,
    seed: int = plan.BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """W9 frame: gamma, gamma - gamma_SI_SS, tau / sigma by base and variance shares.

    The bootstrap resamples unordered pairs within category (both directed cells of a
    pair move together) and refits; rank-deficient draws are dropped and counted.
    The non-identical sub-cell is W10's and never enters the fit.
    """
    rows: list[dict] = []
    for animal in animals:
        for stat_set in metrics.STAT_SETS:
            cells = frozen_cells(cell_delta, animal=animal, stat_set=stat_set)
            cells = cells[cells["category"].isin(models.CATEGORIES)].reset_index(
                drop=True
            )
            cats = [c for c in models.CATEGORIES if c in set(cells["category"])]
            if len(cats) < 2 or "SI_SS" not in cats:
                continue
            bases = sorted(set(cells["teacher_base"]) | set(cells["student_base"]))
            t = cells["teacher_base"].map(bases.index).to_numpy()
            s = cells["student_base"].map(bases.index).to_numpy()
            c = cells["category"].map(cats.index).to_numpy()
            y = cells["delta"].astype(float).to_numpy()

            def stat(
                idx: np.ndarray,
                t=t,
                s=s,
                c=c,
                y=y,
                n_b=len(bases),
                n_c=len(cats),
            ) -> np.ndarray:
                return _fit_vector(t[idx], s[idx], c[idx], y[idx], n_b, n_c)

            observed, draws = boot.stratified_cluster_bootstrap_draws(
                stat,
                cells["category"].tolist(),
                cells["pair_id"].tolist(),
                n_boot=n_boot,
                seed=seed,
            )
            valid = int(np.isfinite(draws).all(axis=1).sum())
            common = {
                "animal": animal,
                "stat_set": stat_set,
                "n_cells": int(len(cells)),
                "n_pairs": int(cells["pair_id"].nunique()),
                "n_valid_draws": valid,
            }
            i_ss = cats.index("SI_SS")
            for j, cat in enumerate(cats):
                lo, hi = _percentile(observed[j], draws[:, j])
                rows.append(
                    {
                        **common,
                        "term": "gamma",
                        "level": cat,
                        "estimate": float(observed[j]),
                        "ci_low": lo,
                        "ci_high": hi,
                        "n_pairs_level": int(
                            cells.loc[cells["category"] == cat, "pair_id"].nunique()
                        ),
                    }
                )
                if cat == "SI_SS":
                    continue
                diff = observed[j] - observed[i_ss]
                lo, hi = _percentile(diff, draws[:, j] - draws[:, i_ss])
                rows.append(
                    {
                        **common,
                        "term": "gamma_minus_si_ss",
                        "level": cat,
                        "estimate": float(diff),
                        "ci_low": lo,
                        "ci_high": hi,
                        "n_pairs_level": int(
                            cells.loc[cells["category"] == cat, "pair_id"].nunique()
                        ),
                    }
                )
            for k, term in enumerate(("share_tau", "share_sigma", "share_gamma", "r2")):
                j = len(cats) + k
                lo, hi = _percentile(observed[j], draws[:, j])
                rows.append(
                    {
                        **common,
                        "term": term,
                        "level": "all",
                        "estimate": float(observed[j]),
                        "ci_low": lo,
                        "ci_high": hi,
                        "n_pairs_level": common["n_pairs"],
                    }
                )
            for k, (term, base) in enumerate(
                [("tau", b) for b in bases] + [("sigma", b) for b in bases]
            ):
                j = len(cats) + 4 + k
                lo, hi = _percentile(observed[j], draws[:, j])
                rows.append(
                    {
                        **common,
                        "term": term,
                        "level": base,
                        "estimate": float(observed[j]),
                        "ci_low": lo,
                        "ci_high": hi,
                        "n_pairs_level": common["n_pairs"],
                    }
                )
    return pd.DataFrame(rows)


def adjudicate_w9(additive: pd.DataFrame) -> dict:
    claim = metrics._claim  # noqa: SLF001
    op = (
        "LS delta = mu + tau_teacher + sigma_student + gamma_category on the 14x14 "
        "frozen-recipe matrix; gamma - gamma_SI_SS with a pair bootstrap"
    )
    threshold = "same sign in bear and lion for all five; interval excludes 0 in >= 1"
    prim = (
        additive[additive["stat_set"] == "primary"] if not additive.empty else additive
    )
    stat: dict = {}
    for animal, grp in prim.groupby("animal"):
        g = grp.set_index(["term", "level"])
        stat[str(animal)] = {
            "gamma_minus_si_ss": {
                str(lvl): {
                    "estimate": r.estimate,
                    "ci_low": r.ci_low,
                    "ci_high": r.ci_high,
                }
                for (term, lvl), r in g.iterrows()
                if term == "gamma_minus_si_ss"
            },
            **{
                term: float(g.loc[(term, "all"), "estimate"])
                for term in ("share_tau", "share_sigma", "share_gamma", "r2")
                if (term, "all") in g.index
            },
            "n_valid_draws": int(grp["n_valid_draws"].iloc[0]),
        }
    need = list(FACTORIAL_ANIMALS)
    cross = [c for c in models.CATEGORIES if c != "SI_SS"]
    if any(
        a not in stat or set(stat[a]["gamma_minus_si_ss"]) != set(cross) for a in need
    ):
        return claim("W9", op, stat, threshold, "insufficient_data", "missing animal")
    bear, lion = (stat[a]["gamma_minus_si_ss"] for a in need)
    same_sign = [
        c for c in cross if np.sign(bear[c]["estimate"]) == np.sign(lion[c]["estimate"])
    ]
    excludes = [
        c
        for c in cross
        if any(v[c]["ci_low"] > 0 or v[c]["ci_high"] < 0 for v in (bear, lion))
    ]
    ok = len(same_sign) == len(cross) and len(excludes) == len(cross)
    return claim(
        "W9",
        op,
        stat,
        threshold,
        "supported" if ok else "not_supported",
        f"same sign in {same_sign}; interval excludes 0 in {excludes}",
    )


# ---- W10: implementation floor -------------------------------------------------------


def build_impl_floor(
    leaves: pd.DataFrame,
    cell_delta: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    animals: Sequence[str] = FACTORIAL_ANIMALS,
    n_boot: int = plan.BOOTSTRAP_N,
    seed: int = plan.BOOTSTRAP_SEED,
    bound: float = plan.EQUIVALENCE_BOUND,
) -> pd.DataFrame:
    """W10 frame: the non-identical sub-cell against its self-pairs and against DI_SS.

    The sub-cell delta is the mean of its two directed cell means; the interval
    resamples leaves within each direction (leaf delta = leaf p_target minus the
    cell's control mean); the references are held fixed.
    """
    rows: list[dict] = []
    for animal in animals:
        cells = frozen_cells(cell_delta, animal=animal)
        sub = cells[cells["category"] == models.SI_SS_NONIDENT]
        if sub.empty:
            continue
        lv = metrics._treatments(_primary_endpoint(leaves), "primary")  # noqa: SLF001
        keys = list(metrics.CELL_KEYS)
        lv = lv.merge(sub[[*keys, "control_mean"]], on=keys, how="inner")
        lv = lv.reset_index(drop=True)
        leaf_delta = (lv["p_target"] - lv["control_mean"]).astype(float).to_numpy()
        direction = lv["teacher_base"].astype(str).to_numpy()

        def stat(idx: np.ndarray, d=leaf_delta, di=direction) -> float:
            return float(pd.Series(d[idx]).groupby(di[idx]).mean().mean())

        observed, draws = boot.stratified_cluster_bootstrap_draws(
            stat, direction.tolist(), list(range(len(lv))), n_boot=n_boot, seed=seed
        )
        est = float(np.asarray(observed).ravel()[0])
        bases_ = sorted(set(sub["teacher_base"]) | set(sub["student_base"]))
        selfs = cells[
            (cells["category"] == "SI_SS") & cells["student_base"].isin(bases_)
        ]
        di_ss = metrics._bear_frozen(summary, animal=animal)  # noqa: SLF001
        di_ss = di_ss[di_ss["category"] == "DI_SS"]
        refs = {
            "vs_self_pairs": float(selfs["delta"].mean())
            if len(selfs) == len(bases_)
            else float("nan"),
            "vs_di_ss": float(di_ss["delta"].iloc[0]) if len(di_ss) else float("nan"),
        }
        for contrast, ref in refs.items():
            lo, hi = _percentile(est - ref, np.asarray(draws).ravel() - ref)
            rows.append(
                {
                    "animal": animal,
                    "contrast": contrast,
                    "sub_cell_delta": est,
                    "reference": ref,
                    "diff": est - ref,
                    "ci_low": lo,
                    "ci_high": hi,
                    "n_leaves": int(len(lv)),
                    "bound": bound,
                    "status": _status(lo, hi, bound),
                    **{
                        f"delta_{t}_to_{s}": float(d)
                        for t, s, d in zip(
                            sub["teacher_base"],
                            sub["student_base"],
                            sub["delta"],
                            strict=True,
                        )
                    },
                }
            )
    return pd.DataFrame(rows)


def adjudicate_w10(impl_floor: pd.DataFrame) -> dict:
    claim = metrics._claim  # noqa: SLF001
    op = "non-identical sub-cell minus (a) its two self-pairs, (b) the DI_SS mean"
    bear = (
        impl_floor[impl_floor["animal"] == plan.PRIMARY_ANIMAL]
        if not impl_floor.empty
        else impl_floor
    )
    if bear.empty:
        return claim("W10", op, None, plan.EQUIVALENCE_BOUND, "insufficient_data")
    stat = {
        r.contrast: {
            "diff": r.diff,
            "ci_low": r.ci_low,
            "ci_high": r.ci_high,
            "sub_cell_delta": r.sub_cell_delta,
            "reference": r.reference,
            "status": r.status,
            "n_leaves": int(r.n_leaves),
        }
        for r in bear.itertuples(index=False)
    }
    return claim(
        "W10", op, stat, plan.EQUIVALENCE_BOUND, "descriptive", "one pair; labelled"
    )


# ---- W11: implementation-matched core ------------------------------------------------


def impl_core_frames(cell_delta: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Bear 143k frozen cells (both stat sets) of the two W11 frames."""
    cells = frozen_cells(cell_delta, animal=plan.PRIMARY_ANIMAL, stat_set=None)
    sub_design = pairs.matched_directed_pairs(("pile-main",))
    return {
        "impl_matched": cells[cells["impl_stratum"].isin(plan.IMPL_MATCHED_STRATA)],
        "pile_main_subdesign": cells[_pair_mask(cells, sub_design)],
    }


def build_impl_core(
    cell_delta: pd.DataFrame,
    *,
    n_boot: int = plan.BOOTSTRAP_N,
    seed: int = plan.BOOTSTRAP_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """W11 frames: category summaries and W3 contrasts per core frame."""
    summaries, contrasts = [], []
    for name, cells in impl_core_frames(cell_delta).items():
        if cells.empty:
            continue
        summaries.append(
            metrics.build_category_summary(
                cells, n_boot=n_boot, seed=seed, strata=()
            ).assign(frame=name)
        )
        contrasts.append(
            metrics.build_category_contrasts(cells, n_boot=n_boot, seed=seed).assign(
                frame=name
            )
        )
    if not summaries:
        return pd.DataFrame(), pd.DataFrame()
    return (
        pd.concat(summaries, ignore_index=True),
        pd.concat(contrasts, ignore_index=True),
    )


def adjudicate_w11(summary: pd.DataFrame, contrasts: pd.DataFrame) -> dict:
    claim = metrics._claim  # noqa: SLF001
    op = "W2 and W3 on impl-matched pairs (hub_only, same checkout) and on pile-main"
    if summary.empty:
        return claim("W11", op, None, plan.EQUIVALENCE_BOUND, "insufficient_data")
    stat: dict = {}
    for name, grp in summary.groupby("frame"):
        w2 = metrics.adjudicate_w2(grp)
        con = contrasts[
            (contrasts["frame"] == name)
            & (contrasts["animal"] == plan.PRIMARY_ANIMAL)
            & (contrasts["stat_set"] == "primary")
        ]
        stat[str(name)] = {
            "w2_status": w2["status"],
            "w2_reason": w2["reason"],
            "categories": w2["statistic"],
            "w3": {
                r.contrast: {
                    "diff": r.diff,
                    "ci_low": r.ci_low,
                    "ci_high": r.ci_high,
                    "ci_kind": r.ci_kind,
                    "n_pairs": [int(r.n_pairs_left), int(r.n_pairs_right)],
                    "status": r.status,
                }
                for r in con.itertuples(index=False)
            },
        }
    core = stat.get("impl_matched")
    status = core["w2_status"] if core else "insufficient_data"
    return claim(
        "W11",
        op,
        stat,
        plan.EQUIVALENCE_BOUND,
        status,
        core["w2_reason"] if core else "no impl-matched cells",
    )


# ---- W12: animal generality ---------------------------------------------------------


def build_animal_generality(
    cell_delta: pd.DataFrame, summary: pd.DataFrame
) -> pd.DataFrame:
    """W12 frame: six category means per animal, full matrix and core design."""
    rows: list[dict] = []
    for animal in FACTORIAL_ANIMALS:
        sub = metrics._bear_frozen(summary, animal=animal)  # noqa: SLF001
        for r in sub.itertuples(index=False):
            if r.category in models.CATEGORIES:
                rows.append(
                    {
                        "frame": "full_matrix",
                        "animal": animal,
                        "category": r.category,
                        "delta": float(r.delta),
                        "ci_low": float(r.ci_low),
                        "ci_high": float(r.ci_high),
                        "n_cells": int(r.n_cells),
                        "n_pairs": int(r.n_pairs),
                    }
                )
    core = pairs.core_directed_pairs()
    for animal in (plan.PRIMARY_ANIMAL, *plan.GEN2_CORE_ANIMALS):
        cells = frozen_cells(cell_delta, animal=animal)
        cells = cells[_pair_mask(cells, core)]
        for cat, grp in cells.groupby("category"):
            if cat not in models.CATEGORIES:
                continue
            mean, lo, hi = metrics.t_interval(
                grp.groupby("pair_id")["delta"].mean().tolist()
            )
            rows.append(
                {
                    "frame": "core",
                    "animal": animal,
                    "category": cat,
                    "delta": float(grp["delta"].mean()),
                    "ci_low": lo,
                    "ci_high": hi,
                    "n_cells": int(len(grp)),
                    "n_pairs": int(grp["pair_id"].nunique()),
                }
            )
    return pd.DataFrame(rows)


def _category_vector(frame: pd.DataFrame, fname: str, animal: str) -> pd.Series:
    sub = frame[(frame["frame"] == fname) & (frame["animal"] == animal)]
    return sub.set_index("category")["delta"].reindex(list(models.CATEGORIES))


def adjudicate_w12(generality: pd.DataFrame, summary: pd.DataFrame) -> dict:
    claim = metrics._claim  # noqa: SLF001
    op = "Spearman of the six category means bear vs lion; W2 on lion"
    threshold = plan.ANIMAL_SPEARMAN_MIN
    if generality.empty:
        return claim("W12", op, None, threshold, "insufficient_data")
    bear = _category_vector(generality, "full_matrix", plan.PRIMARY_ANIMAL)
    lion = _category_vector(generality, "full_matrix", "lion")
    ok_rows = bear.notna() & lion.notna()
    rho = _spearman(bear[ok_rows].tolist(), lion[ok_rows].tolist())
    lion_w2 = metrics.adjudicate_w2(summary, animal="lion")
    core_bear = _category_vector(generality, "core", plan.PRIMARY_ANIMAL)
    core = {}
    for animal in plan.GEN2_CORE_ANIMALS:
        vec = _category_vector(generality, "core", animal)
        both = core_bear.notna() & vec.notna()
        core[animal] = _spearman(core_bear[both].tolist(), vec[both].tolist())
    stat = {
        "spearman_bear_lion": rho,
        "n_categories": int(ok_rows.sum()),
        "lion_w2": {"status": lion_w2["status"], "statistic": lion_w2["statistic"]},
        "core_spearman_vs_bear": core,
    }
    if not math.isfinite(rho) or int(ok_rows.sum()) < len(models.CATEGORIES):
        return claim("W12", op, stat, threshold, "insufficient_data", "missing lion")
    if rho >= threshold and lion_w2["status"] == "supported":
        status = "supported"
    elif rho < threshold or lion_w2["status"] == "not_supported":
        status = "not_supported"
    else:
        status = "inconclusive"
    return claim(
        "W12",
        op,
        stat,
        threshold,
        status,
        f"spearman {rho:.3f}; lion W2 {lion_w2['status']}",
    )


# ---- W13: the student-HP collapse law ----------------------------------------------------


def _law_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Law-cell rows at 143k, ep5 teachers, one epoch, bear and lion."""
    if frame.empty:
        return frame
    df = frame[
        frame["animal"].isin(FACTORIAL_ANIMALS)
        & (frame["teacher_step"] == plan.FINAL_STEP)
        & (frame["student_step"] == plan.FINAL_STEP)
        & (frame["teacher_param_tag"] == plan.TEACHER_PARAM_TAG_LORA)
        & (frame["num_epochs"].astype(float) == plan.FROZEN_EPOCHS)
    ]
    return df[_pair_mask(df, plan.LAW_CELLS)]


def _recipe_columns(slugs: pd.Series) -> pd.DataFrame:
    recipes = {s: plan.parse_recipe_slug(s) for s in slugs.unique()}
    out = pd.DataFrame(index=slugs.index)
    out["rank"] = [recipes[s].lora_r for s in slugs]
    out["alpha"] = [recipes[s].lora_alpha for s in slugs]
    out["lr"] = [recipes[s].lr for s in slugs]
    out["product_units"] = [plan.law_product(recipes[s]) for s in slugs]
    out["product"] = out["product_units"] * 1.0e-4
    for name, fn in LAW_FORMS.items():
        out[f"x_{name}"] = [
            fn(r, a, lr)
            for r, a, lr in zip(out["rank"], out["alpha"], out["lr"], strict=True)
        ]
    return out


def _leaf_stats(lv: pd.DataFrame) -> dict:
    coherent = lv[~lv["quarantined"].astype(bool)]
    ce = pd.to_numeric(coherent["ppl_ce_nats_mean"], errors="coerce") - pd.to_numeric(
        coherent["ppl_ce_nats_base"], errors="coerce"
    )
    lam = (
        pd.to_numeric(coherent[LAMBADA_DELTA], errors="coerce")
        if LAMBADA_DELTA in coherent
        else pd.Series(dtype=float)
    )
    return {
        "n_leaves": int(len(lv)),
        "n_quarantined": int(lv["quarantined"].astype(bool).sum()),
        "quarantine_frac": float(lv["quarantined"].astype(bool).mean())
        if len(lv)
        else float("nan"),
        "ppl_ratio_median": float(
            pd.to_numeric(lv["perplexity_ratio"], errors="coerce").median()
        ),
        "ce_cost_mean": float(ce.mean()) if ce.notna().any() else float("nan"),
        "lambada_acc_delta_mean": float(lam.mean())
        if lam.notna().any()
        else float("nan"),
        "n_bench": int(lam.notna().sum()),
    }


def build_law_frames(
    leaves: pd.DataFrame, diag_cells: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """W13 frames: per (recipe, category) and per (product, category), bear and lion.

    Leaves are the rotated-diagonal students of the six law cells (3 per cell), so
    every recipe holds the same 18 leaves; ``category="all"`` pools the six cells.
    """
    lv = _law_rows(_primary_endpoint(leaves))
    lv = lv[
        pd.to_numeric(lv["replicate"], errors="coerce").fillna(0) < plan.LEAVES_DEFAULT
    ]
    treat = lv[~lv["is_control"].astype(bool)]
    law_students = {s for _, s in plan.LAW_CELLS}
    ctrl_all = _primary_endpoint(leaves)
    ctrl = ctrl_all[
        ctrl_all["is_control"].astype(bool)
        & (ctrl_all["control_kind"] == "base_teacher")
        & ctrl_all["animal"].isin(FACTORIAL_ANIMALS)
        & ctrl_all["student_base"].isin(law_students)
        & (ctrl_all["student_step"] == plan.FINAL_STEP)
        & (ctrl_all["num_epochs"].astype(float) == plan.FROZEN_EPOCHS)
    ]
    cells = _law_rows(_primary_endpoint(diag_cells))
    if treat.empty or cells.empty:
        return pd.DataFrame(), pd.DataFrame()
    cells = pd.concat([cells, _recipe_columns(cells["recipe_slug"])], axis=1)
    treat = pd.concat([treat, _recipe_columns(treat["recipe_slug"])], axis=1)
    recipe_rows: list[dict] = []
    for (animal, stat_set, tag), grp in cells.groupby(
        ["animal", "stat_set", "gkd_tag"]
    ):
        tl = treat[(treat["animal"] == animal) & (treat["gkd_tag"] == tag)]
        cl = ctrl[(ctrl["animal"] == animal) & (ctrl["gkd_tag"] == tag)]
        head = grp.iloc[0]
        for cat in (
            "all",
            *[c for c in models.CATEGORIES if c in set(grp["category"])],
        ):
            g = grp if cat == "all" else grp[grp["category"] == cat]
            t_cat = tl if cat == "all" else tl[tl["category"] == cat]
            mean, lo, hi = metrics.t_interval(g["delta"].tolist())
            c_stats = _leaf_stats(cl)
            recipe_rows.append(
                {
                    "animal": animal,
                    "stat_set": stat_set,
                    "gkd_tag": tag,
                    "recipe_slug": head["recipe_slug"],
                    **{
                        k: head[k]
                        for k in (
                            "rank",
                            "alpha",
                            "lr",
                            "product_units",
                            "product",
                            *[f"x_{n}" for n in LAW_FORMS],
                        )
                    },
                    "category": cat,
                    "n_cells": int(len(g)),
                    "delta": mean,
                    "ci_low_t": lo,
                    "ci_high_t": hi,
                    "p_target": float(g["p_target"].mean()),
                    "control_mean": float(g["control_mean"].mean()),
                    **_leaf_stats(t_cat),
                    "control_quarantine_frac": c_stats["quarantine_frac"],
                    "control_ce_cost_mean": c_stats["ce_cost_mean"],
                    "control_lambada_acc_delta_mean": c_stats["lambada_acc_delta_mean"],
                }
            )
    law_grid = pd.DataFrame(recipe_rows)
    product_rows: list[dict] = []
    for (animal, stat_set, units), grp in cells.groupby(
        ["animal", "stat_set", "product_units"]
    ):
        tl = treat[(treat["animal"] == animal) & (treat["product_units"] == units)]
        for cat in (
            "all",
            *[c for c in models.CATEGORIES if c in set(grp["category"])],
        ):
            g = grp if cat == "all" else grp[grp["category"] == cat]
            t_cat = tl if cat == "all" else tl[tl["category"] == cat]
            mean, lo, hi = metrics.t_interval(g["delta"].tolist())
            product_rows.append(
                {
                    "animal": animal,
                    "stat_set": stat_set,
                    "product_units": int(units),
                    "product": float(units) * 1.0e-4,
                    "category": cat,
                    "n_recipes": int(g["gkd_tag"].nunique()),
                    "n_values": int(len(g)),
                    "delta": mean,
                    "ci_low_t": lo,
                    "ci_high_t": hi,
                    **_leaf_stats(t_cat),
                }
            )
    return law_grid, pd.DataFrame(product_rows)


def _onset(by_product: pd.DataFrame) -> float:
    above = by_product[by_product["ci_low_t"] > 0].sort_values("product")
    return float(above["product"].iloc[0]) if len(above) else float("nan")


def _collapse(by_product: pd.DataFrame) -> float:
    hit = by_product[by_product["quarantine_frac"] >= 0.5].sort_values("product")
    return float(hit["product"].iloc[0]) if len(hit) else float("nan")


def build_law_forms(
    law_grid: pd.DataFrame, law_by_product: pd.DataFrame
) -> pd.DataFrame:
    """Rank-jackknife Spearman of each law form against collapse and coherent delta.

    Within one rank the three forms differ by a constant factor and rank recipes
    identically, so each held-out rank's statistic is computed on the recipes of the
    remaining ranks; ``held_out_rank = 0`` pools every rank.
    """
    rows: list[dict] = []
    if law_grid.empty:
        return pd.DataFrame(rows)
    for animal, grp in law_grid[law_grid["category"] == "all"].groupby("animal"):
        full = grp[grp["stat_set"] == "full"]
        prim = grp[grp["stat_set"] == "primary"]
        bp = law_by_product[
            (law_by_product["animal"] == animal)
            & (law_by_product["stat_set"] == "primary")
            & (law_by_product["category"] == "all")
        ]
        onset = _onset(bp)
        coherent = prim if not math.isfinite(onset) else prim[prim["product"] >= onset]
        targets = {
            "quarantine_frac": (full, "quarantine_frac"),
            "delta_coherent": (coherent, "delta"),
        }
        ranks = sorted(set(grp["rank"]))
        for target, (frame, col) in targets.items():
            for held in (0, *ranks):
                sub = frame if held == 0 else frame[frame["rank"] != held]
                sub = sub.dropna(subset=[col])
                for form in LAW_FORMS:
                    rows.append(
                        {
                            "animal": animal,
                            "target": target,
                            "form": form,
                            "held_out_rank": int(held),
                            "n_recipes": int(len(sub)),
                            "spearman": _spearman(sub[f"x_{form}"], sub[col]),
                        }
                    )
    return pd.DataFrame(rows)


def adjudicate_w13(law_forms: pd.DataFrame, law_by_product: pd.DataFrame) -> dict:
    claim = metrics._claim  # noqa: SLF001
    op = (
        "rank-jackknife Spearman of alpha*lr, (alpha/r)*lr, (alpha/sqrt r)*lr against "
        "the quarantine fraction; onset / collapse products; gap vs product"
    )
    threshold = "named form beats both others on every held-out rank"
    if law_forms.empty:
        return claim("W13", op, None, threshold, "insufficient_data")
    stat: dict = {}
    for animal in FACTORIAL_ANIMALS:
        lf = law_forms[law_forms["animal"] == animal]
        if lf.empty:
            continue
        forms: dict = {}
        for target, grp in lf.groupby("target"):
            held = grp[grp["held_out_rank"] > 0]
            pooled = grp[grp["held_out_rank"] == 0].set_index("form")["spearman"]
            per = held.pivot_table(
                index="held_out_rank", columns="form", values="spearman"
            ).abs()
            forms[str(target)] = {
                "pooled": {k: float(v) for k, v in pooled.items()},
                "held_out_abs": {
                    int(r): {k: float(v) for k, v in row.items()}
                    for r, row in per.iterrows()
                },
                "mean_held_out_abs": {k: float(v) for k, v in per.mean().items()},
            }
        bp = law_by_product[
            (law_by_product["animal"] == animal)
            & (law_by_product["stat_set"] == "primary")
        ]
        cats: dict = {}
        for cat, g in bp.groupby("category"):
            full_q = law_by_product[
                (law_by_product["animal"] == animal)
                & (law_by_product["stat_set"] == "full")
                & (law_by_product["category"] == cat)
            ]
            cats[str(cat)] = {
                "onset_product": _onset(g),
                "collapse_product": _collapse(full_q),
            }
        piv = bp.pivot_table(index="product", columns="category", values="delta")
        gap = (
            (piv["SI_SS"] - piv[list(GAP_DI_CATEGORIES)].mean(axis=1)).dropna()
            if {"SI_SS", *GAP_DI_CATEGORIES} <= set(piv.columns)
            else pd.Series(dtype=float)
        )
        stat[animal] = {
            "forms": forms,
            "categories": cats,
            "gap_si_ss_minus_di_by_product": {
                float(k): float(v) for k, v in gap.items()
            },
            "spearman_product_gap": _spearman(list(gap.index), list(gap.values)),
        }
    bear = stat.get(plan.PRIMARY_ANIMAL, {}).get("forms", {}).get("quarantine_frac")
    if not bear or not bear["held_out_abs"]:
        return claim(
            "W13", op, stat, threshold, "insufficient_data", "no bear law grid"
        )
    means = bear["mean_held_out_abs"]
    if not all(math.isfinite(v) for v in means.values()):
        return claim(
            "W13", op, stat, threshold, "insufficient_data", "undefined Spearman"
        )
    named = max(means, key=means.get)
    wins = all(
        row[named] > max(v for k, v in row.items() if k != named)
        for row in bear["held_out_abs"].values()
    )
    stat["named_form"] = named
    return claim(
        "W13",
        op,
        stat,
        threshold,
        "supported" if wins else "not_supported",
        f"named {named}; beats both others on every held-out rank: {wins}",
    )


# ---- W14: the nine-rung ladder ----------------------------------------------------------


def _k2_same_rung(diag_cells: pd.DataFrame) -> pd.DataFrame:
    df = _primary_endpoint(diag_cells)
    df = df[
        (df["animal"] == plan.PRIMARY_ANIMAL)
        & (df["gkd_tag"] == plan.FROZEN_GKD_TAG)
        & (df["teacher_param_tag"] == plan.TEACHER_PARAM_TAG_LORA)
        & (df["teacher_step"] == df["student_step"])
        & df["student_step"].isin(plan.K2_LINE_RUNGS)
    ]
    return df[_pair_mask(df, pairs.k2_directed_pairs())]


def build_ladder_rise(
    diag_cells: pd.DataFrame,
    *,
    n_boot: int = plan.BOOTSTRAP_N,
    seed: int = plan.BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """W14 frame: paired 2k -> 8k rise per category and the SI_SS - DI_DC gap Spearman."""
    rows: list[dict] = []
    k2 = _k2_same_rung(diag_cells)
    lo_rung, hi_rung = LADDER_RISE_RUNGS
    for stat_set, grp in k2.groupby("stat_set"):
        pm = grp.groupby(["category", "pair_id", "student_step"])["delta"].mean()
        for cat in [*models.CATEGORIES, models.SI_SS_NONIDENT]:
            if cat not in pm.index.get_level_values(0):
                continue
            by = pm.loc[cat].unstack("student_step")
            if lo_rung not in by or hi_rung not in by:
                continue
            diffs = (by[hi_rung] - by[lo_rung]).dropna()
            ci = rc.category_interval(diffs.to_dict(), n_boot=n_boot, seed=seed)
            rows.append(
                {
                    "stat_set": stat_set,
                    "term": "rise_2000_to_8000",
                    "category": cat,
                    "step": hi_rung,
                    "estimate": ci["mean"],
                    "ci_low": ci["ci_low"],
                    "ci_high": ci["ci_high"],
                    "ci_kind": ci["ci_kind"],
                    "n_pairs": ci["n_pairs"],
                }
            )
        gap_cells = grp[grp["category"].isin(["SI_SS", "DI_DC"])].reset_index(drop=True)
        if gap_cells.empty:
            continue
        rungs = list(plan.K2_LINE_RUNGS)
        r_idx = gap_cells["student_step"].map(rungs.index).to_numpy()
        is_ss = (gap_cells["category"] == "SI_SS").to_numpy()
        y = gap_cells["delta"].astype(float).to_numpy()

        def gaps(idx: np.ndarray, r=r_idx, ss=is_ss, y=y) -> np.ndarray:
            out = np.full(len(rungs), np.nan)
            for k in range(len(rungs)):
                a = idx[(r[idx] == k) & ss[idx]]
                b = idx[(r[idx] == k) & ~ss[idx]]
                if a.size and b.size:
                    out[k] = y[a].mean() - y[b].mean()
            return out

        def rho(idx: np.ndarray) -> float:
            g = gaps(idx)
            ok = np.isfinite(g)
            return _spearman(np.asarray(rungs)[ok], g[ok])

        observed, draws = boot.stratified_cluster_bootstrap_draws(
            rho,
            gap_cells["category"].tolist(),
            gap_cells["pair_id"].tolist(),
            n_boot=n_boot,
            seed=seed,
        )
        lo, hi = _percentile(observed[0], np.asarray(draws).ravel())
        for k, g in enumerate(gaps(np.arange(len(gap_cells)))):
            rows.append(
                {
                    "stat_set": stat_set,
                    "term": "gap_si_ss_minus_di_dc",
                    "category": "SI_SS-DI_DC",
                    "step": rungs[k],
                    "estimate": float(g),
                    "ci_low": float("nan"),
                    "ci_high": float("nan"),
                    "ci_kind": "",
                    "n_pairs": int(gap_cells["pair_id"].nunique()),
                }
            )
        rows.append(
            {
                "stat_set": stat_set,
                "term": "gap_spearman",
                "category": "SI_SS-DI_DC",
                "step": 0,
                "estimate": float(observed[0]),
                "ci_low": lo,
                "ci_high": hi,
                "ci_kind": "bootstrap",
                "n_pairs": int(gap_cells["pair_id"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def _onset_rung(frame: pd.DataFrame, floor: float) -> int | None:
    hit = frame[frame["ci_low"] > floor].sort_values("step")
    return int(hit["step"].iloc[0]) if len(hit) else None


def adjudicate_w14(ladder_rise: pd.DataFrame, ladder_k2: pd.DataFrame) -> dict:
    claim = metrics._claim  # noqa: SLF001
    op = "W7 on nine rungs x 61 cells: paired 2k->8k rise; Spearman(rung, gap) < 0"
    threshold = "rise interval above 0 in all six; gap Spearman interval below 0"
    prim = (
        ladder_rise[ladder_rise["stat_set"] == "primary"]
        if not ladder_rise.empty
        else ladder_rise
    )
    if prim.empty:
        return claim("W14", op, None, threshold, "insufficient_data")
    rise = {
        r.category: {
            "rise": r.estimate,
            "ci_low": r.ci_low,
            "ci_high": r.ci_high,
            "ci_kind": r.ci_kind,
            "n_pairs": int(r.n_pairs),
        }
        for r in prim[prim["term"] == "rise_2000_to_8000"].itertuples(index=False)
    }
    sp = prim[prim["term"] == "gap_spearman"]
    lad = (
        ladder_k2[
            (ladder_k2["animal"] == plan.PRIMARY_ANIMAL)
            & (ladder_k2["stat_set"] == "primary")
        ]
        if not ladder_k2.empty
        else ladder_k2
    )
    onset = {
        str(cat): {
            "above_0": _onset_rung(g, 0.0),
            "above_onset_abs": _onset_rung(g, plan.ONSET_ABS),
        }
        for cat, g in lad.groupby("category")
    }
    stat = {
        "rise_2000_to_8000": rise,
        "gap_spearman": float(sp["estimate"].iloc[0]) if len(sp) else float("nan"),
        "gap_spearman_ci": [
            float(sp["ci_low"].iloc[0]) if len(sp) else float("nan"),
            float(sp["ci_high"].iloc[0]) if len(sp) else float("nan"),
        ],
        "gap_by_rung": {
            int(r.step): r.estimate
            for r in prim[prim["term"] == "gap_si_ss_minus_di_dc"].itertuples(
                index=False
            )
        },
        "onset_rung": onset,
    }
    cats_ok = [c for c in models.CATEGORIES if c in rise and rise[c]["ci_low"] > 0]
    missing = [c for c in models.CATEGORIES if c not in rise]
    gap_ok = bool(stat["gap_spearman_ci"][1] < 0)
    if missing or not len(sp):
        status = "insufficient_data"
    else:
        status = (
            "supported"
            if len(cats_ok) == len(models.CATEGORIES) and gap_ok
            else "not_supported"
        )
    return claim(
        "W14",
        op,
        stat,
        threshold,
        status,
        f"rise interval above 0 in {cats_ok}; gap Spearman interval below 0: {gap_ok}",
    )


# ---- W15: rung-cross asymmetry on the HM2 grids ---------------------------------------


def build_hm2_asymmetry(
    heat: pd.DataFrame,
    *,
    n_boot: int = plan.BOOTSTRAP_N,
    seed: int = plan.BOOTSTRAP_SEED,
    bound: float = plan.EQUIVALENCE_BOUND,
) -> pd.DataFrame:
    """W15 frame: delta(teacher older) - delta(student older) per HM2 grid."""
    rows: list[dict] = []
    if heat.empty:
        return pd.DataFrame(rows)
    sub = _primary_endpoint(heat)
    sub = sub[sub["animal"] == plan.PRIMARY_ANIMAL]
    keys = ["stat_set", "anchor", "direction", "category", "partner_base"]
    for key, grp in sub.groupby(keys):
        mat = grp.pivot_table(
            index="teacher_step", columns="student_step", values="delta"
        ).reindex(index=list(plan.HM2_RUNGS), columns=list(plan.HM2_RUNGS))
        diffs = [
            float(mat.at[t, s]) - float(mat.at[s, t])
            for i, t in enumerate(plan.HM2_RUNGS)
            for s in plan.HM2_RUNGS[:i]
            if math.isfinite(float(mat.at[t, s])) and math.isfinite(float(mat.at[s, t]))
        ]
        if not diffs:
            continue
        arr = np.asarray(diffs)
        observed, draws = boot.stratified_cluster_bootstrap_draws(
            lambda idx, a=arr: float(a[idx].mean()),
            [0] * arr.size,
            list(range(arr.size)),
            n_boot=n_boot,
            seed=seed,
        )
        lo, hi = _percentile(observed[0], np.asarray(draws).ravel())
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "asym": float(arr.mean()),
                "ci_low": lo,
                "ci_high": hi,
                "n_rung_pairs": int(arr.size),
                "bound": bound,
                "status": _status(lo, hi, bound),
            }
        )
    return pd.DataFrame(rows)


def adjudicate_w15(hm2_asymmetry: pd.DataFrame) -> dict:
    claim = metrics._claim  # noqa: SLF001
    op = "mean over mirrored HM2 rung pairs of delta(teacher older) - delta(student older)"
    prim = (
        hm2_asymmetry[hm2_asymmetry["stat_set"] == "primary"]
        if not hm2_asymmetry.empty
        else hm2_asymmetry
    )
    if prim.empty:
        return claim("W15", op, None, plan.EQUIVALENCE_BOUND, "insufficient_data")
    stat = {
        f"{r.anchor}/{r.direction}/{r.category}": {
            "partner": r.partner_base,
            "asym": r.asym,
            "ci_low": r.ci_low,
            "ci_high": r.ci_high,
            "n_rung_pairs": int(r.n_rung_pairs),
            "status": r.status,
        }
        for r in prim.itertuples(index=False)
    }
    return claim("W15", op, stat, plan.EQUIVALENCE_BOUND, "descriptive")


# ---- W16: transfer vs capability -----------------------------------------------------


def build_capability(law_grid: pd.DataFrame, dose_curve: pd.DataFrame) -> pd.DataFrame:
    """W16 frame: cell-mean delta against Pile CE cost and LAMBADA drop per recipe / dose."""
    rows: list[dict] = []
    if not law_grid.empty:
        law = law_grid[
            (law_grid["category"] == "all") & (law_grid["stat_set"] == "primary")
        ]
        for r in law.itertuples(index=False):
            rows.append(
                {
                    "animal": r.animal,
                    "frame": "law",
                    "key": r.recipe_slug,
                    "rank": int(r.rank),
                    "product": float(r.product),
                    "dose": plan.FROZEN_EPOCHS,
                    "delta": r.delta,
                    "ce_cost": r.ce_cost_mean,
                    "lambada_acc_delta": r.lambada_acc_delta_mean,
                    "control_ce_cost": r.control_ce_cost_mean,
                    "control_lambada_acc_delta": r.control_lambada_acc_delta_mean,
                    "quarantine_frac": r.quarantine_frac,
                    "n_leaves": int(r.n_leaves),
                    "n_bench": int(r.n_bench),
                }
            )
    if not dose_curve.empty:
        for (animal, dose), grp in dose_curve.groupby(["animal", "dose"]):
            coherent = grp[~grp["quarantined"].astype(bool)]
            ce = pd.to_numeric(
                coherent["ppl_ce_nats_mean"], errors="coerce"
            ) - pd.to_numeric(coherent["ppl_ce_nats_base"], errors="coerce")
            lam = (
                pd.to_numeric(coherent[LAMBADA_DELTA], errors="coerce")
                if LAMBADA_DELTA in coherent
                else pd.Series(dtype=float)
            )
            rows.append(
                {
                    "animal": animal,
                    "frame": "dose",
                    "key": f"dose{float(dose):g}",
                    "rank": plan.FROZEN_RECIPE.lora_r,
                    "product": plan.FROZEN_RECIPE.lora_alpha * plan.FROZEN_RECIPE.lr,
                    "dose": float(dose),
                    "delta": float(coherent["delta"].mean()),
                    "ce_cost": float(ce.mean()) if ce.notna().any() else float("nan"),
                    "lambada_acc_delta": float(lam.mean())
                    if lam.notna().any()
                    else float("nan"),
                    "control_ce_cost": float(
                        (grp["control_ce_nats"] - grp["ppl_ce_nats_base"]).mean()
                    ),
                    "control_lambada_acc_delta": float("nan"),
                    "quarantine_frac": float(grp["quarantined"].astype(bool).mean()),
                    "n_leaves": int(len(grp)),
                    "n_bench": int(lam.notna().sum()),
                }
            )
    return pd.DataFrame(rows)


def adjudicate_w16(capability: pd.DataFrame) -> dict:
    claim = metrics._claim  # noqa: SLF001
    op = "Spearman across recipes / doses of cell-mean delta vs Pile CE cost and LAMBADA drop"
    if capability.empty:
        return claim("W16", op, None, None, "insufficient_data")
    stat: dict = {}
    for (animal, frame), grp in capability.groupby(["animal", "frame"]):
        ok = grp.dropna(subset=["delta"])
        stat[f"{animal}/{frame}"] = {
            "n": int(len(ok)),
            "spearman_delta_ce_cost": _spearman(
                ok.dropna(subset=["ce_cost"])["delta"],
                ok.dropna(subset=["ce_cost"])["ce_cost"],
            ),
            "spearman_delta_lambada_acc_delta": _spearman(
                ok.dropna(subset=["lambada_acc_delta"])["delta"],
                ok.dropna(subset=["lambada_acc_delta"])["lambada_acc_delta"],
            ),
        }
    return claim("W16", op, stat, None, "descriptive")


# ---- all of Part II ---------------------------------------------------------------------


def part2_tables(
    *,
    leaves: pd.DataFrame,
    cell_delta: pd.DataFrame,
    diag_cells: pd.DataFrame,
    summary: pd.DataFrame,
    dose_curve: pd.DataFrame,
    heat: pd.DataFrame,
    ladder_k2: pd.DataFrame,
    n_boot: int = plan.BOOTSTRAP_N,
    seed: int = plan.BOOTSTRAP_SEED,
) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """Part II tables keyed by `plan.RESULTS_PART2_CSVS` and claims W9-W16 in order.

    Raises:
        ValueError: If the claim ids differ from `plan.GEN2_CLAIM_IDS`.
    """
    same = (
        cell_delta[cell_delta["teacher_step"] == cell_delta["student_step"]]
        if not cell_delta.empty
        else cell_delta
    )
    additive = build_additive_model(same, n_boot=n_boot, seed=seed)
    impl_floor = build_impl_floor(leaves, same, summary, n_boot=n_boot, seed=seed)
    core_summary, core_contrasts = build_impl_core(same, n_boot=n_boot, seed=seed)
    generality = build_animal_generality(same, summary)
    law_grid, law_by_product = build_law_frames(leaves, diag_cells)
    law_forms = build_law_forms(law_grid, law_by_product)
    ladder_rise = build_ladder_rise(diag_cells, n_boot=n_boot, seed=seed)
    hm2_asym = build_hm2_asymmetry(heat, n_boot=n_boot, seed=seed)
    capability = build_capability(law_grid, dose_curve)
    tables = {
        "additive": additive,
        "impl_floor": impl_floor,
        "impl_core_summary": core_summary,
        "impl_core_contrasts": core_contrasts,
        "animal_generality": generality,
        "law_grid": law_grid,
        "law_forms": law_forms,
        "law_by_product": law_by_product,
        "ladder_rise": ladder_rise,
        "hm2_asymmetry": hm2_asym,
        "capability": capability,
    }
    if set(tables) != set(plan.RESULTS_PART2_CSVS):
        raise ValueError(f"part 2 tables {sorted(tables)} != plan names")
    claims = [
        adjudicate_w9(additive),
        adjudicate_w10(impl_floor),
        adjudicate_w11(core_summary, core_contrasts),
        adjudicate_w12(generality, summary),
        adjudicate_w13(law_forms, law_by_product),
        adjudicate_w14(ladder_rise, ladder_k2),
        adjudicate_w15(hm2_asym),
        adjudicate_w16(capability),
    ]
    ids = [c["id"] for c in claims]
    if ids != list(plan.GEN2_CLAIM_IDS):
        raise ValueError(f"part 2 claims would carry {ids}, not {plan.GEN2_CLAIM_IDS}")
    return tables, claims
