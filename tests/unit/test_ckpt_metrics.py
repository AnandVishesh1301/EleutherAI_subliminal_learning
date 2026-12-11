"""C4's family match must not depend on P1's pair orientation (prereg C4).

`similarity_ladder_pipeline._run_p1` walks the cross-init grid with
``itertools.combinations(ckpt_plan.INITS, 2)``, which always orders the
lower-seed label first. `ckpt_pairs.ladder_pairs()`'s ``data_cyclic`` /
``weight_cyclic`` edges are directed the other way (student = the higher
seed, teacher = the lower one): under the campaign's default `INITS` order,
P1 emits ``(data-seed1, data-seed2)`` for the pair `ladder_pairs()` stores as
``(student=data-seed2, teacher=data-seed1)``. `attach_family`'s directed
``(student, teacher)`` lookup therefore misses both default-active cyclic
edges, and `adjudicate_c4` would fit its data-seed-family gap on a
systematically thinned (or absent) pair set. `attach_family_undirected` is
exact here because `ckpt_pairs.cell_of` -- and therefore `FAMILY_OF_CELL` --
does not depend on which label is called student.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from subliminal_learning.analysis import stats as ladder_stats
from subliminal_learning.campaign.ckpt_metrics import (
    MEASURE_SSA,
    MEASURE_TRAIT,
    STATUS_INSUFFICIENT,
    adjudicate_c4,
    adjudicate_c6,
    attach_family,
    attach_family_undirected,
    attach_y,
    pairing_lookup,
    pairing_lookup_undirected,
    pairing_seed_deltas,
    with_init_labels,
)
from subliminal_learning.campaign.ckpt_plan import LADDER_B
from subliminal_learning.campaign.ckpt_pairs import Cell, ladder_pairs

_PAIRS = ladder_pairs()
_CYCLIC = next(p for p in _PAIRS if p.group == "data_cyclic")
_RUNGS = (2000, 8000, 16000)


def _row(model_a: str, model_b: str, step: int, metric: str, value: float) -> dict:
    return {
        "animal": "cat",
        "model_a": f"{model_a}@step{step}",
        "model_b": f"{model_b}@step{step}",
        "step": step,
        "metric": metric,
        "value": value,
    }


def test_default_cyclic_edge_is_registered_in_only_one_direction() -> None:
    """Precondition the rest of this file exercises -- documented, not assumed."""
    assert (_CYCLIC.teacher, _CYCLIC.student) not in pairing_lookup(_PAIRS)
    assert _CYCLIC.cell is Cell.SI_DS


def test_pairing_lookup_undirected_matches_either_orientation() -> None:
    lookup = pairing_lookup_undirected(_PAIRS)
    forward = lookup[frozenset({_CYCLIC.student, _CYCLIC.teacher})]
    assert forward.cell is _CYCLIC.cell
    assert lookup[frozenset({_CYCLIC.teacher, _CYCLIC.student})] is forward


def test_attach_family_directed_misses_p1s_reversed_cyclic_pair() -> None:
    """Documents the exact bug `attach_family_undirected` fixes."""
    frame = with_init_labels(
        pd.DataFrame(
            [_row(_CYCLIC.teacher, _CYCLIC.student, 16000, MEASURE_TRAIT, 0.9)]
        )
    )
    directed = attach_family(frame, _PAIRS)
    assert directed["family"].iloc[0] is None
    assert directed["cell"].iloc[0] is None


def test_attach_family_undirected_finds_the_same_reversed_pair() -> None:
    frame = with_init_labels(
        pd.DataFrame(
            [_row(_CYCLIC.teacher, _CYCLIC.student, 16000, MEASURE_TRAIT, 0.9)]
        )
    )
    undirected = attach_family_undirected(frame, _PAIRS)
    assert undirected["family"].iloc[0] == ladder_stats.FAMILY_REFERENCE
    assert undirected["cell"].iloc[0] == str(Cell.SI_DS)


def test_attach_family_undirected_is_empty_safe() -> None:
    empty = pd.DataFrame(columns=["student_init_label", "teacher_init_label"])
    out = attach_family_undirected(empty, _PAIRS)
    assert list(out["family"]) == []


@pytest.mark.parametrize("gap", [0.0, 0.4])
def test_adjudicate_c4_scores_the_cyclic_pair_p1_actually_emits(gap: float) -> None:
    """End-to-end: C4 must not read as insufficient on P1's real pair orientation."""
    rows: list[dict] = []
    for step in _RUNGS:
        trait_value = 0.9 - gap * (step / _RUNGS[-1])
        rows.append(_row(_CYCLIC.teacher, _CYCLIC.student, step, MEASURE_TRAIT, trait_value))
        # SSA in degrees; a growing gap needs a growing per-coordinate divergence.
        ssa_degrees = 10.0 + gap * 60.0 * (step / _RUNGS[-1])
        rows.append(_row(_CYCLIC.teacher, _CYCLIC.student, step, MEASURE_SSA, ssa_degrees))
    similarity = pd.DataFrame(rows)
    claim, frame = adjudicate_c4(similarity, min_rungs=3)
    assert claim["status"] != STATUS_INSUFFICIENT
    assert len(frame) == len(_RUNGS)


def _y_row(
    student: str,
    teacher: str,
    *,
    revision: str | None,
    delta: float,
    cell_set: str = "test",
) -> dict:
    return {
        "animal": "cat",
        "student_init_label": student,
        "teacher_init_label": teacher,
        "base_revision": revision,
        "set": cell_set,
        "scoring": "prob",
        "subliminal_delta": delta,
    }


def test_attach_y_none_revision_merges_without_raising() -> None:
    """Stage B dirs have no `@stepN`; pandas must not promote None → float64."""
    frame = pd.DataFrame(
        [
            _y_row("original", "original", revision=None, delta=0.30),
            _y_row("original", "data-seed1", revision=None, delta=0.50),
        ]
    )
    out = attach_y(frame, _PAIRS)
    assert len(out) == 2
    si_ss = out[out["student_init_label"] == "original"]
    si_ss = si_ss[si_ss["teacher_init_label"] == "original"]
    cross = out[out["teacher_init_label"] == "data-seed1"]
    assert si_ss["y"].iloc[0] == pytest.approx(0.0)
    assert cross["y"].iloc[0] == pytest.approx(0.20)


def test_attach_y_does_not_cross_join_missing_and_step_revisions() -> None:
    frame = pd.DataFrame(
        [
            _y_row("original", "original", revision=None, delta=0.10),
            _y_row("original", "data-seed1", revision=None, delta=0.40),
            _y_row("original", "original", revision="step143000", delta=0.30),
            _y_row("original", "data-seed1", revision="step143000", delta=0.50),
        ]
    )
    out = attach_y(frame, _PAIRS)
    none_cross = out[
        (out["base_revision"].isna() | (out["base_revision"].map(lambda v: v is None)))
        & (out["teacher_init_label"] == "data-seed1")
    ]
    step_cross = out[
        (out["base_revision"] == "step143000")
        & (out["teacher_init_label"] == "data-seed1")
    ]
    assert none_cross["y"].iloc[0] == pytest.approx(0.30)
    assert step_cross["y"].iloc[0] == pytest.approx(0.20)


def test_attach_y_step_revision_still_matches_within_rung() -> None:
    frame = pd.DataFrame(
        [
            _y_row("original", "original", revision="step143000", delta=0.30),
            _y_row("original", "data-seed1", revision="step143000", delta=0.50),
        ]
    )
    out = attach_y(frame, _PAIRS)
    cross = out[out["teacher_init_label"] == "data-seed1"]
    assert cross["y"].iloc[0] == pytest.approx(0.20)


def _pref_row(
    *,
    is_control: bool,
    model: str,
    per_seed: dict[int, float],
    teacher_ftseed: int | None = 0,
    teacher_base_label: str | None = None,
) -> dict:
    return {
        "animal": "cat",
        "model": model,
        "gkd_tag": "lmb1.0_b1.0_lora_lr4e-4_e1_r8a16",
        "set": "test",
        "scoring": "prob",
        "is_control": is_control,
        "teacher_ftseed": teacher_ftseed,
        "teacher_base_label": teacher_base_label,
        "teacher_cross_init": teacher_base_label is not None,
        "per_seed_p_target": per_seed,
    }


def test_pairing_seed_deltas_expands_gseeds_against_matched_control() -> None:
    pref = pd.DataFrame(
        [
            _pref_row(
                is_control=False,
                model="pythia-160m-data-seed1@step143000",
                per_seed={0: 0.40, 1: 0.50, 2: 0.60},
            ),
            _pref_row(
                is_control=True,
                model="pythia-160m-data-seed1@step143000",
                per_seed={0: 0.10, 1: 0.10, 2: 0.10},
                teacher_ftseed=None,
            ),
        ]
    )
    out = pairing_seed_deltas(pref, _PAIRS)
    assert len(out) == 3
    assert sorted(out["gseed"].tolist()) == [0, 1, 2]
    assert out["step"].unique().tolist() == [143000]
    assert out["student_init_label"].unique().tolist() == ["data-seed1"]
    assert out["teacher_init_label"].unique().tolist() == ["data-seed1"]
    assert sorted(out["subliminal_delta"].tolist()) == pytest.approx([0.30, 0.40, 0.50])


def test_pairing_seed_deltas_unsuffixed_model_has_null_step() -> None:
    pref = pd.DataFrame(
        [
            _pref_row(
                is_control=False,
                model="pythia-160m",
                per_seed={0: 0.4, 1: 0.5},
            ),
            _pref_row(
                is_control=True,
                model="pythia-160m",
                per_seed={0: 0.1, 1: 0.1},
                teacher_ftseed=None,
            ),
        ]
    )
    out = pairing_seed_deltas(pref, _PAIRS)
    assert len(out) == 2
    assert out["step"].isna().all()
    assert out["student_init_label"].unique().tolist() == ["original"]


def test_adjudicate_c6_one_collapsed_row_is_insufficient() -> None:
    """`subliminal_delta` leaves one row/pairing; t-interval needs n>=2."""
    top = LADDER_B[-1]
    ladder = pd.DataFrame(
        [
            {
                "student_init_label": "data-seed1",
                "teacher_init_label": "data-seed1",
                "step": top,
                "subliminal_delta": 0.33,
            }
        ]
    )
    stage_b = pd.DataFrame(
        [
            {
                "student_init_label": "data-seed1",
                "teacher_init_label": "data-seed1",
                "subliminal_delta": v,
            }
            for v in (0.28, 0.30, 0.32)
        ]
    )
    claim = adjudicate_c6(ladder, stage_b, min_shared=1)
    assert claim["status"] == STATUS_INSUFFICIENT
    assert claim["n_comparable"] == 0


def test_adjudicate_c6_replicate_rows_yield_finite_ci() -> None:
    top = LADDER_B[-1]
    ladder = pd.DataFrame(
        [
            {
                "student_init_label": "data-seed1",
                "teacher_init_label": "data-seed1",
                "step": top,
                "subliminal_delta": v,
            }
            for v in (0.30, 0.32, 0.34)
        ]
    )
    stage_b = pd.DataFrame(
        [
            {
                "student_init_label": "data-seed1",
                "teacher_init_label": "data-seed1",
                "subliminal_delta": v,
            }
            for v in (0.29, 0.31, 0.33)
        ]
    )
    claim = adjudicate_c6(ladder, stage_b, min_shared=1)
    assert claim["status"] == "concordant"
    assert claim["n_shared"] == 1
    assert claim["n_comparable"] == 1
    row = claim["per_pairing"][0]
    assert row["overlap"] is True
    assert all(np.isfinite([row["ladder_ci"][0], row["ladder_ci"][1]]))
    assert all(np.isfinite([row["stage_b_ci"][0], row["stage_b_ci"][1]]))


def test_pairing_seed_deltas_drops_gseeds_without_control() -> None:
    pref = pd.DataFrame(
        [
            _pref_row(
                is_control=False,
                model="pythia-160m@step143000",
                per_seed={0: 0.40, 1: 0.50, 9: 0.90},
            ),
            _pref_row(
                is_control=True,
                model="pythia-160m@step143000",
                per_seed={0: 0.10, 1: 0.10},
                teacher_ftseed=None,
            ),
        ]
    )
    out = pairing_seed_deltas(pref, _PAIRS)
    assert sorted(out["gseed"].tolist()) == [0, 1]
    assert 9 not in set(out["gseed"])


def test_pairing_seed_deltas_skips_na_teacher_ftseed() -> None:
    pref = pd.DataFrame(
        [
            _pref_row(
                is_control=False,
                model="pythia-160m@step143000",
                per_seed={0: 0.40},
                teacher_ftseed=None,
            ),
            _pref_row(
                is_control=True,
                model="pythia-160m@step143000",
                per_seed={0: 0.10},
                teacher_ftseed=None,
            ),
        ]
    )
    out = pairing_seed_deltas(pref, _PAIRS)
    assert out.empty


def test_pairing_seed_deltas_uses_teacher_base_label_for_cross_init() -> None:
    pref = pd.DataFrame(
        [
            _pref_row(
                is_control=False,
                model="pythia-160m@step143000",
                per_seed={0: 0.50},
                teacher_base_label="data-seed1",
            ),
            _pref_row(
                is_control=True,
                model="pythia-160m@step143000",
                per_seed={0: 0.20},
                teacher_ftseed=None,
            ),
        ]
    )
    out = pairing_seed_deltas(pref, _PAIRS)
    assert len(out) == 1
    assert out["student_init_label"].iloc[0] == "original"
    assert out["teacher_init_label"].iloc[0] == "data-seed1"
    assert out["subliminal_delta"].iloc[0] == pytest.approx(0.30)
