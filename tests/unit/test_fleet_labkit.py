"""Fleet ledger and watcher for LabKit campaigns (``executor="labkit"``)."""

from __future__ import annotations

import pytest

from subliminal_learning.fleet import ledger as fl
from subliminal_learning.fleet.watch import (
    LabkitSnapshot,
    QueueSnapshot,
    SlurmRootView,
    WatchMemory,
    evaluate_labkit,
)

LABKIT_CARD = fl.Card(queue_roots=("/q",), queue_prefix="l-", executor=fl.EXECUTOR_LABKIT)


def test_labkit_card_commands_and_refusals():
    assert fl.slurm_command(LABKIT_CARD, "l", "pause") == (
        "uv run python -m scripts.jobq labkit-pause --root /q --name l"
    )
    assert fl.slurm_command(LABKIT_CARD, "l", "resume").endswith("labkit-resume --root /q --name l")
    led = fl.register(fl.empty_ledger(), "l", LABKIT_CARD, chat="c", now="t")
    with pytest.raises(fl.LeaseError, match="runs on LabKit and holds no nodes"):
        fl.refuse_slurm(led, "l")
    assert "executor=labkit pools=2" in fl.render(led, {"l": " pools=2"})


def test_evaluate_labkit_alerts_on_stale_dead_claims_and_heartbeat():
    camp = fl.Campaign(name="l", status=fl.CAMPAIGN_RUNNING, chat="c", card=LABKIT_CARD, updated_utc="t")
    view = SlurmRootView(
        "/q",
        {"lk-x": {"lab_run_set_id": "b0", "lab_jobkey": "pool.slot-0", "lab_attempt": 1}},
        supervisor_age_s=5000.0,
    )
    lk = LabkitSnapshot(rows={}, batches={}, roots=(view,), pools_window=True)
    snap = QueueSnapshot(counts={}, running_by_host={"lk-x": 2})
    lines, mem = evaluate_labkit(camp, lk, None, snap, WatchMemory(dead_since={"lk-x": 0.0}), 10000.0)
    text = "\n".join(lines)
    assert "ALERT labkit: supervisor heartbeat stale" in text
    assert "ALERT labkit: 2 open claim(s) of dead pool(s)" in text
    assert mem.dead_since == {"lk-x": 0.0}
