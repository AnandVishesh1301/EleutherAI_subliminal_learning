"""Checkpoint-ladder campaign driver gates (plan §4 / §5).

The free-space gate must measure the filesystem behind the resolved
``output_root`` / ``hf_cache_root``, never a hardcoded SSD-2 mount. The dial
gate must RAISE rather than warn. ``driver_config`` must bind ``ckpt_plan.SPEC``
so ``CampaignDriverConfig.__post_init__`` cannot silently rewrite the run-set id.

`merge_capability_parts` is P1b's single writer for the merged capability CSV
(plan review 2026-08-10, blocker #2): concurrent per-rung shards each write
only their own ``parts/cap__*.csv``, so this merge must combine every shard
without dropping rows the way a shared read-modify-write could.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from pipelines.ckpt_campaign_pipeline import (
    CampaignGateError,
    CkptDriverOptions,
    _queues_ready,
    _submit_p3,
    driver_config,
    free_disk_gib,
    require_disk_free,
)
from pipelines.ckpt_results_pipeline import (
    FAMILY_CORRECTED_STREAM,
    FAMILY_CORRECTED_UNCONTROLLED,
    LADDER_REANALYSIS_CSV,
    _stage_b_frame,
    build_reanalysis,
    merge_capability_parts,
)
from subliminal_learning.campaign import ckpt_plan as plan
from subliminal_learning.campaign import driver_io
from subliminal_learning.cka.results_io import similarity_results_dir
from subliminal_learning.gkd.layout import GKD_STUDENTS_SUBDIR
from subliminal_learning.jobqueue import store
from subliminal_learning.jobqueue.model import Job
from subliminal_learning.training.run_set import run_set_subdir


def test_driver_config_binds_ckptladder_spec(tmp_path: Path) -> None:
    cfg = driver_config(
        output_root=tmp_path,
        queue_root=tmp_path / "queue",
        repo_root=tmp_path,
    )
    assert cfg.run_set_id == plan.RUN_SET_ID
    assert cfg.spec.run_set_id == plan.RUN_SET_ID
    assert plan.Q_P1_GEOMETRY in cfg.queue_priorities


def test_free_disk_gib_uses_resolved_path_filesystem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Path] = []

    def fake_usage(path: str | Path) -> SimpleNamespace:
        seen.append(Path(path))
        return SimpleNamespace(total=10 * 1024**3, used=1 * 1024**3, free=9 * 1024**3)

    monkeypatch.setattr(
        "pipelines.ckpt_campaign_pipeline.shutil.disk_usage", fake_usage
    )
    target = tmp_path / "a" / "b" / "c"
    target.mkdir(parents=True)
    free = free_disk_gib(target)
    assert free == pytest.approx(9.0)
    assert seen
    # Measurement walked an existing ancestor of the resolved path — never a
    # hardcoded /mnt/ssd-2 mount string.
    assert all("/mnt/ssd-2" not in str(p) for p in seen)


def test_require_disk_free_raises_below_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_usage(_path: str | Path) -> SimpleNamespace:
        return SimpleNamespace(
            total=200 * 1024**3, used=100 * 1024**3, free=50 * 1024**3
        )

    monkeypatch.setattr(
        "pipelines.ckpt_campaign_pipeline.shutil.disk_usage", fake_usage
    )
    with pytest.raises(CampaignGateError, match="free-space gate FAILED"):
        require_disk_free([tmp_path], min_gib=150)


def test_require_disk_free_passes_above_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_usage(_path: str | Path) -> SimpleNamespace:
        return SimpleNamespace(
            total=3000 * 1024**3, used=100 * 1024**3, free=2000 * 1024**3
        )

    monkeypatch.setattr(
        "pipelines.ckpt_campaign_pipeline.shutil.disk_usage", fake_usage
    )
    measured = require_disk_free([tmp_path], min_gib=150)
    assert measured[str(tmp_path)] == pytest.approx(2000.0)


@pytest.mark.parametrize("include_family_swap", [False, True])
@pytest.mark.parametrize("include_cyclic_closure", [False, True])
def test_submit_p3_builds_every_queue_for_each_pairing_option(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    include_family_swap: bool,
    include_cyclic_closure: bool,
) -> None:
    """Every P3 queue must build for every `CkptDriverOptions` combination.

    The pairing flags select which *configs* exist; only the builders that
    actually branch on them accept them. Passing them to a builder that does not
    raised `TypeError` mid-`_submit_p3` on the live campaign (2026-08-11), after
    the students and controls queues had already been submitted -- leaving the
    crossed queue missing and no `submit_p3` transition to resume from. Exercise
    the whole call so a signature drift fails here instead of at 3 a.m.
    """
    submitted: dict[str, int] = {}

    monkeypatch.setattr(
        "pipelines.ckpt_campaign_pipeline.driver_io.write_generated_configs",
        lambda _cfg, docs: dict(docs),
    )
    monkeypatch.setattr(
        "pipelines.ckpt_campaign_pipeline.driver_io.submit_queue",
        lambda _cfg, name, jobs, **_kw: submitted.update({name: len(jobs)}),
    )

    cfg = driver_config(
        output_root=tmp_path, queue_root=tmp_path / "queue", repo_root=tmp_path
    )
    state: dict = {"transitions": {}}
    _submit_p3(
        cfg,
        state,
        CkptDriverOptions(
            include_family_swap=include_family_swap,
            include_cyclic_closure=include_cyclic_closure,
        ),
    )

    assert submitted[plan.Q_P3_STUDENTS] > 0
    assert submitted[plan.Q_P3_CONTROLS] > 0
    assert submitted[plan.Q_P3_CROSSED] > 0
    # P4 resumes off these lists, so an empty one silently drops a whole stage.
    tr = state["transitions"]["submit_p3"]
    assert tr["student_yamls"] and tr["control_yamls"] and tr["crossed_yamls"]


def _write_part(
    output_root: Path, run_set_id: str, name: str, rows: list[dict]
) -> None:
    parts_dir = similarity_results_dir(output_root, run_set_id) / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(parts_dir / name, index=False)


def test_merge_capability_parts_combines_every_rung_shard(tmp_path: Path) -> None:
    """Each P1b shard writes only its own part -- the merge must union them all."""
    _write_part(
        tmp_path,
        "geom",
        "cap__512.csv",
        [
            {
                "init": "original",
                "step": 512,
                "task": "lambada",
                "metric": "acc",
                "value": 0.1,
            }
        ],
    )
    _write_part(
        tmp_path,
        "geom",
        "cap__16000.csv",
        [
            {
                "init": "original",
                "step": 16000,
                "task": "lambada",
                "metric": "acc",
                "value": 0.4,
            }
        ],
    )
    out_csv = merge_capability_parts(tmp_path, "geom")
    assert out_csv is not None
    merged = pd.read_csv(out_csv)
    assert sorted(merged["step"]) == [512, 16000]


def test_merge_capability_parts_drops_duplicate_shard_rewrites_keeping_latest(
    tmp_path: Path,
) -> None:
    """A re-run shard for the same (init, step, task, metric) must not duplicate rows."""
    _write_part(
        tmp_path,
        "geom",
        "cap__512-a.csv",
        [
            {
                "init": "original",
                "step": 512,
                "task": "lambada",
                "metric": "acc",
                "value": 0.1,
            }
        ],
    )
    _write_part(
        tmp_path,
        "geom",
        "cap__512-b.csv",
        [
            {
                "init": "original",
                "step": 512,
                "task": "lambada",
                "metric": "acc",
                "value": 0.9,
            }
        ],
    )
    out_csv = merge_capability_parts(tmp_path, "geom")
    merged = pd.read_csv(out_csv)
    assert len(merged) == 1
    # `keep="last"` — the alphabetically-last shard glob wins, matching
    # `sorted(...glob(...))`'s iteration order.
    assert merged["value"].iloc[0] == pytest.approx(0.9)


def test_merge_capability_parts_returns_none_when_no_shards_exist(
    tmp_path: Path,
) -> None:
    assert merge_capability_parts(tmp_path, "geom") is None


def _failed_queue(root: Path, name: str, *, attempt: int = 0) -> Job:
    store.create_queue(root, name)
    store.append_jobs(root, name, [Job("bad", "true")])
    job = store.claim_next(root, name, store.this_host(), 1)
    assert job is not None
    store.record_result(
        root,
        name,
        job,
        rc=1,
        node=store.this_host(),
        gpu=0,
        start_utc="s",
        end_utc="e",
        log="l",
        attempt=attempt,
    )
    store.remove_claim(root, name, job.jobkey)
    return job


def test_requeue_failed_under_cap_makes_job_pending(tmp_path: Path) -> None:
    cfg = driver_config(
        output_root=tmp_path / "out",
        queue_root=tmp_path / "queue",
        repo_root=tmp_path,
        auto_requeue=2,
    )
    job = _failed_queue(cfg.queue_root, plan.Q_P4_EVALS, attempt=0)
    n = driver_io.requeue_failed_under_cap(cfg, plan.Q_P4_EVALS)
    assert n == 1
    assert store.job_state(cfg.queue_root, plan.Q_P4_EVALS, job) == store.PENDING


def test_ckpt_queues_ready_auto_requeues_then_waits(tmp_path: Path) -> None:
    cfg = driver_config(
        output_root=tmp_path / "out",
        queue_root=tmp_path / "queue",
        repo_root=tmp_path,
        auto_requeue=2,
    )
    _failed_queue(cfg.queue_root, plan.Q_P4_EVALS, attempt=0)
    waiting: list[str] = []
    assert _queues_ready(cfg, [plan.Q_P4_EVALS], waiting) is False
    assert any("pending" in w for w in waiting)


def test_ckpt_queues_ready_halts_when_auto_requeue_cap_hit(tmp_path: Path) -> None:
    cfg = driver_config(
        output_root=tmp_path / "out",
        queue_root=tmp_path / "queue",
        repo_root=tmp_path,
        auto_requeue=2,
    )
    _failed_queue(cfg.queue_root, plan.Q_P4_EVALS, attempt=2)
    waiting: list[str] = []
    with pytest.raises(CampaignGateError, match="auto-requeue 2"):
        _queues_ready(cfg, [plan.Q_P4_EVALS], waiting)


def test_ckpt_queues_ready_without_auto_requeue_still_gates(tmp_path: Path) -> None:
    cfg = driver_config(
        output_root=tmp_path / "out",
        queue_root=tmp_path / "queue",
        repo_root=tmp_path,
        auto_requeue=0,
    )
    _failed_queue(cfg.queue_root, plan.Q_P4_EVALS, attempt=0)
    waiting: list[str] = []
    with pytest.raises(CampaignGateError, match="FAILED"):
        _queues_ready(cfg, [plan.Q_P4_EVALS], waiting)


def test_stage_b_frame_loads_campaign_animals_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C6 must not pool Stage B dog rows into this cat-only campaign."""
    seen: dict[str, object] = {}

    def fake_load(
        output_root: Path,
        subdir: str,
        animals: list[str] | None = None,
        models: list[str] | None = None,
    ) -> pd.DataFrame:
        seen["output_root"] = output_root
        seen["models"] = models
        seen["animals"] = animals
        seen["subdir"] = subdir
        return pd.DataFrame()

    monkeypatch.setattr(
        "pipelines.ckpt_results_pipeline.load_gkd_preference_results",
        fake_load,
    )
    subdir = run_set_subdir(GKD_STUDENTS_SUBDIR, plan.STAGE_B_RUN_SET_ID)
    (tmp_path / subdir).mkdir(parents=True)
    out = _stage_b_frame(tmp_path, plan.STAGE_B_RUN_SET_ID)
    assert seen["animals"] == list(plan.ANIMALS)
    assert seen["subdir"] == subdir
    assert plan.ANIMALS == ("cat",)
    assert out.empty


def _ladder_delta_row(
    *,
    student: str,
    teacher: str,
    cell: str,
    step: int,
    delta: float,
    family: str | None = "data",
    teacher_p: float = 0.20,
    pairing_index: int = 0,
) -> dict:
    return {
        "animal": "cat",
        "student_init_label": student,
        "teacher_init_label": teacher,
        "cell": cell,
        "family": family,
        "step": step,
        "subliminal_delta": delta,
        "y": delta,
        "set": "test",
        "scoring": "prob",
        "pairing_index": pairing_index,
        "teacher_p_target": teacher_p,
    }


def test_build_reanalysis_corrects_family_labels(tmp_path: Path) -> None:
    delta = pd.DataFrame(
        [
            _ladder_delta_row(
                student="original",
                teacher="weight-seed1",
                cell="DI_SS",
                step=2000,
                delta=0.10,
                family="weight",
            ),
            _ladder_delta_row(
                student="original",
                teacher="data-seed1",
                cell="SI_DS",
                step=2000,
                delta=0.12,
                family="data",
                pairing_index=1,
            ),
            _ladder_delta_row(
                student="original",
                teacher="original",
                cell="SI_SS",
                step=2000,
                delta=0.20,
                family=None,
                pairing_index=2,
            ),
        ]
    )
    results = tmp_path / "results"
    results.mkdir()
    delta.to_csv(results / plan.RESULTS_DELTA_CSV, index=False)
    frame = build_reanalysis(results, bootstrap_n=32, seed=20260828)
    leaves = frame[frame["section"] == "leaf"]
    ws = leaves[leaves["teacher_init_label"] == "weight-seed1"]
    stream = leaves[leaves["teacher_init_label"] == "data-seed1"]
    assert ws["family_corrected"].iloc[0] == FAMILY_CORRECTED_UNCONTROLLED
    assert stream["family_corrected"].iloc[0] == FAMILY_CORRECTED_STREAM
    assert (results / LADDER_REANALYSIS_CSV).is_file()


def test_build_reanalysis_efficiency_on_planted_dose(tmp_path: Path) -> None:
    delta = pd.DataFrame(
        [
            _ladder_delta_row(
                student="original",
                teacher="original",
                cell="SI_SS",
                step=2000,
                delta=0.10,
                teacher_p=0.20,
            )
        ]
    )
    results = tmp_path / "results"
    results.mkdir()
    delta.to_csv(results / plan.RESULTS_DELTA_CSV, index=False)
    frame = build_reanalysis(results, bootstrap_n=32, seed=20260828)
    leaf = frame[frame["section"] == "leaf"].iloc[0]
    assert leaf["efficiency"] == pytest.approx(0.5)
    assert bool(leaf["degenerate"]) is False


def test_build_reanalysis_premium_ratio_rises_with_step(tmp_path: Path) -> None:
    rows = []
    for step, cross in ((2000, 0.03), (16000, 0.06), (143000, 0.10)):
        rows.append(
            _ladder_delta_row(
                student="original",
                teacher="original",
                cell="SI_SS",
                step=step,
                delta=0.10,
                pairing_index=0,
            )
        )
        rows.append(
            _ladder_delta_row(
                student="original",
                teacher="data-seed1",
                cell="SI_DS",
                step=step,
                delta=cross,
                pairing_index=1,
            )
        )
    results = tmp_path / "results"
    results.mkdir()
    pd.DataFrame(rows).to_csv(results / plan.RESULTS_DELTA_CSV, index=False)
    frame = build_reanalysis(results, bootstrap_n=32, seed=20260828)
    premium = frame[frame["section"] == "premium_rung"].set_index("step")
    assert premium.loc[2000, "cross_same_ratio"] == pytest.approx(0.3)
    assert premium.loc[16000, "cross_same_ratio"] == pytest.approx(0.6)
    assert premium.loc[143000, "cross_same_ratio"] == pytest.approx(1.0)
    spearman = frame[frame["section"] == "premium_spearman"].iloc[0]
    assert spearman["spearman"] == pytest.approx(1.0)


def test_build_reanalysis_missing_delta_raises(tmp_path: Path) -> None:
    results = tmp_path / "results"
    results.mkdir()
    missing = results / plan.RESULTS_DELTA_CSV
    with pytest.raises(FileNotFoundError, match=str(missing)):
        build_reanalysis(results)
