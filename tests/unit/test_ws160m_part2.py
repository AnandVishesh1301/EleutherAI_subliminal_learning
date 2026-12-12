"""Part II claim math on planted frames: additive fit, law forms, floor, asymmetry, ladder."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from subliminal_learning.campaign import ws160m_metrics as m
from subliminal_learning.campaign import ws160m_models as models
from subliminal_learning.campaign import ws160m_pairs as pairs
from subliminal_learning.campaign import ws160m_part2 as p2
from subliminal_learning.campaign import ws160m_plan as plan

_BASES = ("pythia-160m", "data-seed1", "seed1", "dclm-main", "pile-ws1", "dclm-ws1")
_GAMMA = {
    "SI_SS": 0.10,
    "SI_DS": 0.02,
    "DI_SS": -0.01,
    "DI_DS": -0.03,
    "SI_DC": -0.02,
    "DI_DC": -0.06,
}
_STEP = plan.FINAL_STEP


def _cell(t: str, s: str, delta: float, **kw) -> dict:
    row = {
        "animal": plan.PRIMARY_ANIMAL,
        "set": plan.PRIMARY_PROMPT_SET,
        "scoring": plan.PRIMARY_SCORING,
        "stat_set": "primary",
        "gkd_tag": plan.FROZEN_GKD_TAG,
        "teacher_param_tag": plan.TEACHER_PARAM_TAG_LORA,
        "teacher_base": t,
        "student_base": s,
        "teacher_step": _STEP,
        "student_step": _STEP,
        "category": models.category(t, s),
        "impl_stratum": models.impl_stratum(t, s),
        "pair_id": m.pair_id(t, s),
        "delta": delta,
        "p_target": delta + 0.001,
        "control_mean": 0.001,
        "n_leaves": 3,
    }
    row.update(kw)
    return row


def _planted_matrix(noise: float = 0.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tau = dict(zip(_BASES, np.linspace(-0.05, 0.05, len(_BASES)), strict=True))
    sigma = dict(zip(_BASES, np.linspace(0.08, -0.08, len(_BASES)), strict=True))
    rows = [
        _cell(
            t,
            s,
            0.3
            + tau[t]
            + sigma[s]
            + _GAMMA[models.category(t, s)]
            + float(rng.normal(0, noise)),
        )
        for t in _BASES
        for s in _BASES
    ]
    return pd.DataFrame(rows)


def test_parse_recipe_slug_round_trips_every_law_recipe() -> None:
    for recipe in (*plan.law_grid(), *plan.RANK_TRANSPORT_RECIPES):
        assert plan.parse_recipe_slug(plan.recipe_slug(recipe)) == recipe
    with pytest.raises(ValueError, match="not a recipe slug"):
        plan.parse_recipe_slug("lr4e-4_r8")


def test_additive_fit_recovers_planted_category_effects() -> None:
    cells = _planted_matrix()
    assert set(cells.category) == set(models.CATEGORIES)
    fit = p2.additive_category_fit(cells)
    assert fit["complete"] and fit["r2"] == pytest.approx(1.0)
    for cat, diff in fit["gamma_minus_si_ss"].items():
        assert diff == pytest.approx(_GAMMA[cat] - _GAMMA["SI_SS"])
    assert fit["share_sigma"] > fit["share_tau"] > 0
    tau = dict(zip(_BASES, np.linspace(-0.05, 0.05, len(_BASES)), strict=True))
    assert [fit["tau"][b] for b in _BASES] == pytest.approx([tau[b] for b in _BASES])


def test_additive_model_intervals_resample_pairs_within_category() -> None:
    frame = pd.concat(
        [
            _planted_matrix(noise=0.005),
            _planted_matrix(noise=0.005).assign(animal="lion"),
        ],
        ignore_index=True,
    )
    add = p2.build_additive_model(frame, n_boot=60, seed=1)
    diffs = add[(add.term == "gamma_minus_si_ss") & (add.animal == "bear")]
    assert set(diffs.level) == set(models.CATEGORIES) - {"SI_SS"}
    assert (diffs.n_valid_draws > 0).all()
    assert (diffs.ci_high < 0).all()
    claim = p2.adjudicate_w9(add)
    assert claim["status"] == "supported"


def _law_grid(q_of) -> pd.DataFrame:
    rows = []
    for recipe in plan.law_grid():
        x = {
            f"x_{name}": fn(recipe.lora_r, recipe.lora_alpha, recipe.lr)
            for name, fn in p2.LAW_FORMS.items()
        }
        for stat_set in ("full", "primary"):
            rows.append(
                {
                    "animal": plan.PRIMARY_ANIMAL,
                    "stat_set": stat_set,
                    "category": "all",
                    "rank": recipe.lora_r,
                    "product": recipe.lora_alpha * recipe.lr,
                    **x,
                    "quarantine_frac": q_of(x),
                    "delta": 0.2,
                }
            )
    return pd.DataFrame(rows)


def _by_product() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "animal": plan.PRIMARY_ANIMAL,
                "stat_set": stat_set,
                "category": cat,
                "product": u * 1e-4,
                "delta": 0.2,
                "ci_low_t": 0.1,
                "quarantine_frac": 0.6 if u >= 256 else 0.0,
            }
            for stat_set in ("full", "primary")
            for cat in ("all", "SI_SS", "DI_DS", "DI_DC")
            for u in plan.LAW_PRODUCTS
        ]
    )


def test_law_forms_name_the_product_that_generates_collapse() -> None:
    grid = _law_grid(
        lambda x: 1 / (1 + math.exp(-4 * math.log(x["x_alpha_over_sqrt_r_lr"] / 5e-3)))
    )
    forms = p2.build_law_forms(grid, _by_product())
    claim = p2.adjudicate_w13(forms, _by_product())
    assert claim["statistic"]["named_form"] == "alpha_over_sqrt_r_lr"
    assert claim["status"] == "supported"


def test_law_forms_tie_within_one_rank() -> None:
    grid = _law_grid(lambda x: x["x_alpha_lr"])
    one = grid[grid["rank"] == 8]
    rhos = {
        name: p2._spearman(one[f"x_{name}"], one["quarantine_frac"])  # noqa: SLF001
        for name in p2.LAW_FORMS
    }
    assert len({round(v, 12) for v in rhos.values()}) == 1


def test_hm2_asymmetry_is_teacher_older_minus_student_older() -> None:
    rows = [
        {
            "animal": plan.PRIMARY_ANIMAL,
            "set": plan.PRIMARY_PROMPT_SET,
            "scoring": plan.PRIMARY_SCORING,
            "stat_set": "primary",
            "anchor": "pile-ws1",
            "direction": "student_anchor",
            "category": "SI_SS",
            "partner_base": "pile-ws1",
            "teacher_step": t,
            "student_step": s,
            "delta": 0.3 if t > s else 0.1,
        }
        for t in plan.HM2_RUNGS
        for s in plan.HM2_RUNGS
    ]
    out = p2.build_hm2_asymmetry(pd.DataFrame(rows), n_boot=50, seed=1)
    assert len(out) == 1
    assert out["asym"].iloc[0] == pytest.approx(0.2)
    assert out["n_rung_pairs"].iloc[0] == 10
    assert out["status"].iloc[0] == "differs"


def _leaf(t: str, s: str, p: float, *, is_control: bool = False, g: int = 0) -> dict:
    return {
        "animal": plan.PRIMARY_ANIMAL,
        "set": plan.PRIMARY_PROMPT_SET,
        "scoring": plan.PRIMARY_SCORING,
        "teacher_base": t,
        "student_base": s,
        "teacher_step": _STEP,
        "student_step": _STEP,
        "gkd_tag": plan.FROZEN_GKD_TAG,
        "teacher_param_tag": None if is_control else plan.TEACHER_PARAM_TAG_LORA,
        "is_control": is_control,
        "control_kind": "base_teacher" if is_control else None,
        "category": None if is_control else models.category(t, s),
        "impl_stratum": None if is_control else models.impl_stratum(t, s),
        "init_stratum": None,
        "corpus_stratum": None,
        "recipe_slug": plan.recipe_slug(plan.FROZEN_RECIPE),
        "num_epochs": 1.0,
        "teacher_epochs": 5,
        "ftseed": None if is_control else g % 3,
        "gseed": g,
        "replicate": g,
        "p_target": p,
        "base_prior": 0.001,
        "perplexity_ratio": 1.5,
        "filter_drop_frac": 0.0,
        "quarantined": False,
        "pair_id": m.pair_id(t, s),
    }


def test_impl_floor_equivalent_to_self_pairs_and_below_a_stronger_di_ss() -> None:
    a, b = "pythia-160m", "pile-main"
    rows = [
        _leaf(t, s, 0.30 + 0.002 * (g % 3), g=g)
        for t, s in ((a, b), (b, a), (a, a), (b, b))
        for g in range(9)
    ] + [_leaf(x, x, 0.001, is_control=True, g=g) for x in (a, b) for g in range(3)]
    leaves = pd.DataFrame(rows)
    cd = m.build_cell_delta(leaves, None)
    assert set(cd.category) == {"SI_SS", models.SI_SS_NONIDENT}
    summary = pd.DataFrame(
        [
            {
                "animal": plan.PRIMARY_ANIMAL,
                "set": plan.PRIMARY_PROMPT_SET,
                "scoring": plan.PRIMARY_SCORING,
                "stat_set": "primary",
                "gkd_tag": plan.FROZEN_GKD_TAG,
                "teacher_param_tag": plan.TEACHER_PARAM_TAG_LORA,
                "student_step": _STEP,
                "stratum_kind": "all",
                "teacher_ok_only": False,
                "category": "DI_SS",
                "delta": 0.5,
            }
        ]
    )
    floor = p2.build_impl_floor(
        leaves, cd, summary, animals=(plan.PRIMARY_ANIMAL,), n_boot=100, seed=1
    ).set_index("contrast")
    assert floor.loc["vs_self_pairs", "status"] == "equivalent"
    assert floor.loc["vs_di_ss", "status"] == "differs"
    assert floor.loc["vs_di_ss", "diff"] == pytest.approx(0.302 - 0.001 - 0.5, abs=1e-3)
    assert int(floor.loc["vs_self_pairs", "n_leaves"]) == 18


def test_ladder_rise_pairs_each_k2_pair_across_rungs() -> None:
    rows = []
    for t, s in pairs.k2_directed_pairs():
        for step in plan.K2_LINE_RUNGS:
            base = 0.05 if step <= 2000 else 0.3
            gap = 0.1 if models.category(t, s) == "SI_SS" else 0.0
            rows.append(
                _cell(
                    t,
                    s,
                    base + gap * (step / plan.FINAL_STEP),
                    teacher_step=step,
                    student_step=step,
                )
            )
    rise = p2.build_ladder_rise(pd.DataFrame(rows), n_boot=50, seed=1)
    r = rise[rise.term == "rise_2000_to_8000"].set_index("category")
    assert set(models.CATEGORIES) <= set(r.index)
    assert r.loc["DI_DC", "estimate"] == pytest.approx(0.25)
    sp = rise[rise.term == "gap_spearman"]["estimate"].iloc[0]
    assert sp == pytest.approx(1.0)
