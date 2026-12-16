"""LabKit backend of jobq: identity, batch specs, supervisor decisions, same-host sweeps,
cell environment, memory headroom and home-path aliases (vendored with jobq)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import subprocess
import time
from pathlib import Path

import pytest
import yaml

from subliminal_learning.jobqueue import labkit, store
from subliminal_learning.jobqueue.gpu import GpuManager, GpuSlot
from subliminal_learning.jobqueue.model import Job
from subliminal_learning.jobqueue.paths import localize
from subliminal_learning.jobqueue.worker import (
    ElasticRun,
    _drop_env,
    run_pool,
)

# LabKit's own run-set id rule (labkit domain/runset.py RUN_SET_ID_RE).
LAB_RUN_SET_ID = re.compile(r"^\d{8}_[a-z0-9][a-z0-9-]*(?:_[a-z0-9][a-z0-9.-]*)*$")
HOST = socket.gethostname()


def _lab_env(**over) -> dict[str, str]:
    env = {
        "LAB_NODE": "tars", "LAB_RUN_SET_ID": "20261211_jobq-camp_b0001",
        "LAB_CELL_ID": "slot-0", "LAB_ATTEMPT": "1", "LAB_JOBKEY": "pool.slot-0",
        "LAB_UV_LOCK_SHA256": "ab" * 32,
        "CUDA_VISIBLE_DEVICES": "4", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    }
    env.update(over)
    return env


def _cfg(tmp_path: Path, **over) -> labkit.LabkitConfig:
    kw = {
        "root": tmp_path, "name": "camp", "repo": tmp_path / "repo",
        "code_sha": "a" * 40, "project": "demo", "policy_template": tmp_path / "t.json",
        "nodes": ("tars", "viki"), "workers_per_gpu": 4, "max_gpus": 3,
        "max_pending_pools": 2,
    }
    kw.update(over)
    return labkit.LabkitConfig(**kw)


def _claim(root: Path, key: str, node: str, host: str, pid: int) -> Job:
    store.create_queue(root, "q", exist_ok=True)
    job = Job(key, "true")
    store.append_jobs(root, "q", [job])
    claimed = store.claim_next(root, "q", node, pid)
    owner = root / "q" / "claims" / claimed.jobkey / "owner.json"
    body = json.loads(owner.read_text())
    body["host"] = host
    owner.write_text(json.dumps(body))
    return claimed


def _dead_pid() -> int:
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


# ------------------------- identity / allocation -------------------------


def test_identity_is_unique_per_incarnation_and_path_safe():
    assert labkit.labkit_identity(_lab_env()) == "lk-tars-20261211_jobq-camp_b0001-slot-0-a1"
    assert labkit.labkit_identity(_lab_env(LAB_ATTEMPT="2")).endswith("-a2")
    assert "/" not in labkit.labkit_identity(_lab_env(LAB_CELL_ID="a/b c"))
    with pytest.raises(RuntimeError, match="LAB_NODE"):
        labkit.labkit_identity(_lab_env(LAB_NODE=""))


def test_prepare_pool_writes_policy_record_and_limits(tmp_path):
    tpl = tmp_path / "t.json"
    tpl.write_text(json.dumps({"gpus": [0, 1], "cap_per_gpu": 4, "free_mem_mib": 9}))
    node, limits = labkit.prepare_pool(
        tmp_path, "camp", tpl, idle_exit_s=60, max_life_s=0, env=_lab_env()
    )
    policy = json.loads((tmp_path / f"gpu_policy.{node}.json").read_text())
    assert policy["gpus"] == [4] and policy["cap_per_gpu"] == 4
    assert limits.claim_until == float("inf") and limits.watch_parent
    assert limits.steal_host == HOST and "LAB_*" in limits.cell_env_drop
    assert limits.venv_lock_sha256 == "ab" * 32
    rec = labkit.pool_records(tmp_path, "camp")[node]
    assert rec["lab_jobkey"] == "pool.slot-0" and rec["lab_attempt"] == 1 and rec["gpus"] == [4]


# ------------------------- batch specs -------------------------


def test_pool_batch_spec_never_states_gpu_memory_unless_sharing(tmp_path):
    cfg = _cfg(tmp_path)
    rid = labkit.batch_run_set_id(cfg, 7, "20261211")
    assert rid == "20261211_jobq-camp_b0007" and LAB_RUN_SET_ID.match(rid)
    spec = labkit.batch_spec(cfg, rid, 3)
    stage = spec["stages"][0]
    assert stage["module"] == "scripts.jobq_labkit_pool" and stage["grid"] == {"slot": [0, 1, 2]}
    assert stage["requirements"] == {"gpus": 1, "cpus": 4, "nodes": ["tars", "viki"]}
    assert stage["params"]["workers"] == 4 and stage["params"]["mode"] == "pool"
    shared = labkit.batch_spec(_cfg(tmp_path, share_mem_gb=20.0), rid, 1)
    assert shared["stages"][0]["requirements"]["gpu_mem_gb"] == 20.0


def test_borrowing_pools_ask_labkit_for_lendable_gpus_only(tmp_path):
    rid = "20261213_jobq-camp_b0001"
    spec = labkit.batch_spec(_cfg(tmp_path, borrow=True), rid, 1)
    assert spec["stages"][0]["requirements"] == {
        "gpus": 1, "cpus": 4, "nodes": ["tars", "viki"], "borrow": True
    }
    with pytest.raises(ValueError, match="borrow excludes share_mem_gb"):
        _cfg(tmp_path, borrow=True, share_mem_gb=20.0)
    with pytest.raises(ValueError, match="borrow excludes share_mem_gb and use_held"):
        _cfg(tmp_path, borrow=True, use_held=True)


def test_borrowing_pool_pinned_to_a_lendable_gpu_asks_for_both(tmp_path):
    cfg = _cfg(tmp_path, borrow=True, nodes=("viki",), explicit_gpus=(1, 3), max_gpus=2)
    pool = labkit.batch_spec(cfg, "20261216_jobq-camp_b0001", 1, gpu=3)["stages"][0]
    assert pool["requirements"] == {
        "gpus": 1, "cpus": 4, "nodes": ["viki"], "explicit_gpus": [3], "borrow": True
    }


POOL_SPEC_WITHOUT_HOLD_OPTIONS = """\
run_set_id: 20261211_jobq-camp_b0007
project: demo
max_attempts: 2
priority: 0
smoke: false
stages:
- name: pool
  module: scripts.jobq_labkit_pool
  grid:
    slot:
    - 0
    - 1
  params:
    root: ~/jobq/x
    name: camp
    queues: null
    mode: pool
    policy_template: ~/t.json
    workers: 4
    idle_exit_s: 600
    max_life_s: 86400
    lock_prefix: /dev/shm/u-jobq
  requirements:
    gpus: 1
    cpus: 4
    nodes:
    - tars
    - viki
"""


def test_pool_batch_spec_file_without_hold_options_is_unchanged(tmp_path):
    cfg = _cfg(
        tmp_path, root=Path.home() / "jobq" / "x", policy_template=Path.home() / "t.json",
        lock_prefix="/dev/shm/u-jobq",
    )
    path = labkit.write_spec(cfg, labkit.batch_spec(cfg, "20261211_jobq-camp_b0007", 2))
    assert path.read_text() == POOL_SPEC_WITHOUT_HOLD_OPTIONS


# Keys of LabKit's Requirements (labkit domain/jobs.py): use_held, hold_label.
@pytest.mark.parametrize(
    ("hold_label", "extra"),
    [("", {"use_held": True}), ("distrec", {"use_held": True, "hold_label": "distrec"})],
)
def test_pool_batch_spec_takes_over_held_gpus_when_asked(tmp_path, hold_label, extra):
    cfg = _cfg(tmp_path, use_held=True, hold_label=hold_label)
    pool = labkit.batch_spec(cfg, "20261211_jobq-camp_b0007", 3)["stages"][0]
    assert pool["requirements"] == {"gpus": 1, "cpus": 4, "nodes": ["tars", "viki"], **extra}
    sweep = labkit.batch_spec(cfg, "20261211_jobq-camp_b0008", 1, sweep_host="viki")["stages"][0]
    assert sweep["requirements"] == {"gpus": 0, "cpus": 1, "nodes": ["viki"]}


def test_hold_label_without_use_held_raises(tmp_path):
    with pytest.raises(ValueError, match="use_held"):
        _cfg(tmp_path, hold_label="distrec")


def test_labkit_supervise_cli_passes_the_hold_options(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from scripts import jobq as jobq_cli

    template = tmp_path / "t.json"
    template.write_text("{}")
    seen: list[labkit.LabkitConfig] = []
    monkeypatch.setattr(jobq_cli.labkit_layer, "supervise", seen.append)
    monkeypatch.setattr(jobq_cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(jobq_cli, "configure_loguru", lambda: None)
    args = [
        "labkit-supervise", "--root", str(tmp_path), "--name", "camp", "--repo", str(tmp_path),
        "--code-sha", "a" * 40, "--project", "demo", "--policy-template", str(template),
        "--nodes", "tars",
    ]
    runner = CliRunner()
    assert runner.invoke(jobq_cli.app, args).exit_code == 0
    held = runner.invoke(jobq_cli.app, [*args, "--use-held", "--hold-label", "distrec"])
    assert held.exit_code == 0
    assert [(c.use_held, c.hold_label) for c in seen] == [(False, ""), (True, "distrec")]
    label_only = runner.invoke(jobq_cli.app, [*args, "--hold-label", "distrec"])
    assert isinstance(label_only.exception, ValueError) and len(seen) == 2
    pinned = runner.invoke(jobq_cli.app, [*args, "--explicit-gpus", "4, 0,2", "--max-gpus", "3"])
    assert pinned.exit_code == 0 and seen[-1].explicit_gpus == (4, 0, 2)
    assert seen[0].explicit_gpus == ()
    too_many = runner.invoke(jobq_cli.app, [*args, "--explicit-gpus", "4,0,2"])
    assert isinstance(too_many.exception, ValueError) and len(seen) == 3


# Key of LabKit's Requirements (labkit domain/jobs.py): explicit_gpus, one node, len == gpus.
def test_pinned_pool_batch_spec_names_one_gpu_next_to_the_hold_keys(tmp_path):
    cfg = _cfg(
        tmp_path, nodes=("tars",), explicit_gpus=(4, 0, 2), use_held=True, hold_label="distrec",
    )
    pool = labkit.batch_spec(cfg, "20261211_jobq-camp_b0007", 1, gpu=0)["stages"][0]
    assert pool["grid"] == {"slot": [0]}
    assert pool["requirements"] == {
        "gpus": 1, "cpus": 4, "nodes": ["tars"], "use_held": True, "hold_label": "distrec",
        "explicit_gpus": [0],
    }
    sweep = labkit.batch_spec(cfg, "20261211_jobq-camp_b0008", 1, sweep_host="tars")["stages"][0]
    assert sweep["requirements"] == {"gpus": 0, "cpus": 1, "nodes": ["tars"]}
    with pytest.raises(ValueError, match="one pool"):
        labkit.batch_spec(cfg, "20261211_jobq-camp_b0009", 2, gpu=0)


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"nodes": ("tars", "viki"), "explicit_gpus": (0, 1), "max_gpus": 2}, "one node"),
        ({"nodes": ("tars",), "explicit_gpus": (0, 0), "max_gpus": 1}, "unique"),
        ({"nodes": ("tars",), "explicit_gpus": (-1, 0), "max_gpus": 1}, "unique"),
        ({"nodes": ("tars",), "explicit_gpus": (0, 1), "max_gpus": 3}, "max_gpus"),
    ],
)
def test_explicit_gpus_invalid_settings_raise(tmp_path, over, match):
    with pytest.raises(ValueError, match=match):
        _cfg(tmp_path, **over)


def test_sweep_batch_is_one_cpu_cell_on_that_host(tmp_path):
    spec = labkit.batch_spec(_cfg(tmp_path), "20261211_jobq-camp_b0002", 1, sweep_host="viki")
    stage = spec["stages"][0]
    assert stage["requirements"] == {"gpus": 0, "cpus": 1, "nodes": ["viki"]}
    assert stage["params"]["mode"] == "sweep" and "grid" not in stage


def test_smoke_batch_ids_carry_the_smoke_marker(tmp_path):
    rid = labkit.batch_run_set_id(_cfg(tmp_path, smoke=True, name="My_Camp"), 1, "20261211")
    assert rid == "20261211_jobq-my-camp_b0001_smoke" and LAB_RUN_SET_ID.match(rid)


def test_root_and_template_are_written_home_relative(tmp_path):
    cfg = _cfg(tmp_path, root=Path.home() / "jobq" / "x", policy_template=Path.home() / "t.json")
    params = labkit.batch_spec(cfg, "20261211_jobq-camp_b0001", 1)["stages"][0]["params"]
    assert params["root"] == "~/jobq/x" and params["policy_template"] == "~/t.json"


# ------------------------- supervisor decisions -------------------------


@pytest.mark.parametrize(
    "rows,unpinned,paused,crashing,expected",
    [
        ([], 9, False, False, (2, "pending-pool limit")),
        ([{"state": "running"}] * 2, 9, False, False, (1, "")),
        ([{"state": "running"}] * 2, 20, False, False, (1, "GPU budget")),
        ([{"state": "pending"}] * 2, 20, False, False, (0, "pending-pool limit")),
        ([], 4, False, False, (1, "")),
        ([], 0, False, False, (0, "")),
        ([], 9, True, False, (0, "paused")),
        ([], 9, False, True, (0, "crash-loop")),
    ],
)
def test_plan_pass(tmp_path, rows, unpinned, paused, crashing, expected):
    plan = labkit.plan_pass(_cfg(tmp_path), rows, unpinned, paused, crashing)
    assert (plan.pools, plan.reason) == expected


def test_dead_identities():
    records = {
        "live": {"lab_run_set_id": "b1", "lab_jobkey": "pool.slot-0", "lab_attempt": 1},
        "retried": {"lab_run_set_id": "b1", "lab_jobkey": "pool.slot-1", "lab_attempt": 1},
        "gone": {"lab_run_set_id": "b0", "lab_jobkey": "pool.slot-0", "lab_attempt": 1},
        "ended": {"lab_run_set_id": "b0", "ended_utc": "x"},
        "unseen": {"lab_run_set_id": "b1", "lab_jobkey": "pool.slot-9", "lab_attempt": 1},
    }
    # LabKit's row "attempt" counts finished attempts: attempt 1 runs while it shows 0.
    rows = {"b1": [
        {"job": "pool.slot-0", "state": "running", "attempt": 0},
        {"job": "pool.slot-1", "state": "running", "attempt": 1},
    ]}
    assert sorted(labkit.dead_identities(records, rows, {"b1"})) == ["gone", "retried"]


def test_crash_loop_needs_three_recent_failures():
    now = time.time()
    fail = {"epoch": now, "state": "failed"}
    assert labkit.crash_loop([fail] * 3, now)
    assert not labkit.crash_loop([fail, fail], now)
    assert not labkit.crash_loop([fail, {"epoch": now, "state": "done"}, fail], now)
    assert not labkit.crash_loop([{**fail, "epoch": now - 7200}] * 3, now)


def test_supervise_once_submits_and_sweeps_its_own_host(tmp_path):
    cfg = _cfg(tmp_path)
    store.create_queue(tmp_path, "work")
    store.append_jobs(tmp_path, "work", [Job(f"j{i}", "true") for i in range(5)])
    dead = _claim(tmp_path, "held", "lk-dead", HOST, _dead_pid())
    labkit.write_pool_record(
        tmp_path, "camp", "lk-dead", host=HOST, lab_run_set_id="old", lab_jobkey="pool.slot-0",
        lab_attempt=1, ended_utc=None,
    )
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        if argv[1] == "submit":
            spec = Path(argv[2]).read_text()
            rid = re.search(r"run_set_id: (\S+)", spec).group(1)
            return subprocess.CompletedProcess(argv, 0, json.dumps({"run_set_id": rid}), "")
        return subprocess.CompletedProcess(argv, 0, "[]", "")

    state = labkit.supervise_once(cfg, run=fake_run)
    assert state["swept_claims"] == 1 and state["dead_identities"] == ["lk-dead"]
    assert store.job_state(tmp_path, "q", dead) == store.PENDING
    assert len(state["submitted"]) == 1 and state["batches"][0]["slots"] == 2
    submit = next(a for a in calls if a[1] == "submit")
    assert submit[-2:] == ["--code-sha", "a" * 40] and "--no-tests" in submit
    assert (tmp_path / "repo" / ".lab_specs").is_dir()


def test_supervise_once_skips_when_labkit_is_unreadable(tmp_path):
    sdir = labkit.state_dir(tmp_path, "camp")
    sdir.mkdir(parents=True)
    (sdir / "supervisor.json").write_text(json.dumps({"batches": [{"run_set_id": "b1", "kind": "pool"}]}))

    def failing(argv, **kw):
        return subprocess.CompletedProcess(argv, 1, "", "boom")

    assert labkit.supervise_once(_cfg(tmp_path), run=failing) is None


def _fake_lab(job_states: dict[str, str], submitted: list[dict]):
    """A ``lab`` whose ``ps`` shows one pool job per batch named in ``job_states``."""

    def run(argv, **kw):
        if argv[1] == "submit":
            spec = yaml.safe_load(Path(argv[2]).read_text())
            submitted.append(spec)
            out = json.dumps({"run_set_id": spec["run_set_id"]})
            return subprocess.CompletedProcess(argv, 0, out, "")
        rows = []
        if argv[1] == "ps" and argv[2] in job_states:
            rows = [{"job": "pool.slot-0", "state": job_states[argv[2]], "attempt": 0}]
        return subprocess.CompletedProcess(argv, 0, json.dumps(rows), "")

    return run


def _pins(batches: list[dict]) -> dict[str, list[int]]:
    return {b["run_set_id"]: b["explicit_gpus"] for b in batches}


def test_supervisor_state_without_optional_settings_is_unchanged(tmp_path):
    cfg = _cfg(tmp_path, lock_prefix="/dev/shm/u-jobq")
    store.create_queue(tmp_path, "work")
    store.append_jobs(tmp_path, "work", [Job(f"j{i}", "true") for i in range(5)])
    labkit.supervise_once(cfg, run=_fake_lab({}, []), now=100.0)
    state = json.loads((labkit.state_dir(tmp_path, "camp") / "supervisor.json").read_text())
    expected = {
        "root": str(tmp_path), "name": "camp", "repo": str(tmp_path / "repo"),
        "code_sha": "a" * 40, "project": "demo", "policy_template": str(tmp_path / "t.json"),
        "nodes": ["tars", "viki"], "queues": None, "workers_per_gpu": 4, "cpus": 4,
        "max_gpus": 3, "max_pending_pools": 2, "priority": 0, "idle_exit_s": 600,
        "max_life_s": 86400, "share_mem_gb": 0.0, "lock_prefix": "/dev/shm/u-jobq",
        "smoke": False, "done_marker": None, "interval_s": 60.0, "lab_bin": "lab",
    }
    assert json.dumps(state["config"], sort_keys=True) == json.dumps(expected, sort_keys=True)
    rid = state["submitted"][0]
    assert json.dumps(state["batches"], sort_keys=True) == json.dumps(
        [{"run_set_id": rid, "kind": "pool", "host": None, "slots": 2, "epoch": 100.0}],
        sort_keys=True,
    )


def test_free_explicit_gpus_skips_indices_of_active_batches(tmp_path):
    cfg = _cfg(tmp_path, nodes=("tars",), explicit_gpus=(4, 0, 2), max_gpus=3)
    active = [
        {"run_set_id": "b1", "kind": "pool", "explicit_gpus": [0]},
        {"run_set_id": "b2", "kind": "sweep", "host": "tars"},
        {"run_set_id": "b3", "kind": "pool", "slots": 2},
    ]
    assert labkit.free_explicit_gpus(cfg, active) == [4, 2]
    assert labkit.free_explicit_gpus(cfg, []) == [4, 0, 2]


def test_supervise_once_pins_one_gpu_per_pool_and_reuses_only_a_freed_one(tmp_path):
    kw = {
        "nodes": ("tars",), "explicit_gpus": (4, 0, 2), "max_gpus": 3, "max_pending_pools": 3,
        "workers_per_gpu": 1, "use_held": True, "hold_label": "distrec",
    }
    store.create_queue(tmp_path, "work")
    store.append_jobs(tmp_path, "work", [Job(f"j{i}", "true") for i in range(9)])
    job_states: dict[str, str] = {}
    submitted: list[dict] = []
    lab = _fake_lab(job_states, submitted)

    first = labkit.supervise_once(_cfg(tmp_path, **kw), run=lab)
    reqs = [s["stages"][0]["requirements"] for s in submitted]
    assert [r["explicit_gpus"] for r in reqs] == [[4], [0], [2]]
    assert all(r["use_held"] is True and r["hold_label"] == "distrec" for r in reqs)
    assert all(s["stages"][0]["grid"] == {"slot": [0]} for s in submitted)
    assert list(_pins(first["batches"]).values()) == [[4], [0], [2]]

    # LabKit shows no job yet, so only the recorded assignment says the GPUs are taken; a
    # restarted supervisor (a new config object, state read from disk) must not re-assign.
    restarted = labkit.supervise_once(_cfg(tmp_path, **kw), run=lab)
    assert restarted["submitted"] == [] and len(submitted) == 3
    assert _pins(restarted["batches"]) == _pins(first["batches"])

    by_gpu = {pins[0]: rid for rid, pins in _pins(first["batches"]).items()}
    job_states.update({by_gpu[4]: "running", by_gpu[0]: "done", by_gpu[2]: "pending"})
    topped_up = labkit.supervise_once(_cfg(tmp_path, **kw), run=lab)
    assert len(topped_up["submitted"]) == 1 and len(submitted) == 4
    assert submitted[-1]["stages"][0]["requirements"]["explicit_gpus"] == [0]
    pins = _pins(topped_up["batches"])
    assert by_gpu[0] not in pins
    assert sorted(g for gpus in pins.values() for g in gpus) == [0, 2, 4]


# ------------------------- same-host sweep -------------------------


def test_steal_stale_host_only_dead_labkit_claims_of_this_host(tmp_path):
    gone = _claim(tmp_path, "gone", "lk-a", HOST, _dead_pid())
    alive = _claim(tmp_path, "alive", "lk-b", HOST, os.getpid())
    other = _claim(tmp_path, "other", "lk-c", "elsewhere", _dead_pid())
    bare = _claim(tmp_path, "bare", HOST, HOST, _dead_pid())
    assert store.steal_stale_host(tmp_path, "q", HOST) == [gone.jobkey]
    for job, state in ((alive, store.RUNNING), (other, store.RUNNING), (bare, store.RUNNING)):
        assert store.job_state(tmp_path, "q", job) == state


def test_claims_record_their_host(tmp_path):
    store.create_queue(tmp_path, "q")
    store.append_jobs(tmp_path, "q", [Job("a", "true")])
    job = store.claim_next(tmp_path, "q", "lk-x", 1)
    owner = json.loads((tmp_path / "q" / "claims" / job.jobkey / "owner.json").read_text())
    assert owner["host"] == HOST and owner["node"] == "lk-x"


def test_run_cell_sweep_mode_releases_dead_claims(tmp_path):
    gone = _claim(tmp_path, "gone", "lk-a", HOST, _dead_pid())
    out = labkit.run_cell({"params": {"root": str(tmp_path), "name": "camp", "mode": "sweep"}})
    assert out.reason == "sweep" and store.job_state(tmp_path, "q", gone) == store.PENDING


# ------------------------- cell environment -------------------------


class _FakeGpu:
    def acquire(self, mem_mib, *, slots=1, cap_per_gpu=None, cap_group=None):
        return GpuSlot(gpu=3, slot=0)

    def env(self):
        return {"OMP_NUM_THREADS": "1"}

    def default_mem_mib(self):
        return 1


def test_drop_env_exact_and_prefix():
    env = {"PYTHONPATH": "x", "LAB_A": "1", "LAB_B": "2", "LABX": "3", "PATH": "p"}
    assert _drop_env(env, ("PYTHONPATH", "LAB_*")) == {"LABX": "3", "PATH": "p"}


def _env_cell(tmp_path: Path, lock: bytes) -> Path:
    cwd = tmp_path / "pin"
    cwd.mkdir()
    (cwd / "uv.lock").write_bytes(lock)
    store.create_queue(tmp_path, "q", defaults={"cwd": str(cwd)})
    store.append_jobs(tmp_path, "q", [Job("e", f"env > {tmp_path / 'env.txt'}")])
    return cwd


def test_elastic_cell_env_drops_pool_vars_and_uses_pool_venv(tmp_path, monkeypatch):
    _env_cell(tmp_path, b"lock-1")
    monkeypatch.setenv("LAB_RUN_SET_ID", "x")
    monkeypatch.setenv("PYTHONPATH", "/pool/pin")
    limits = ElasticRun(
        claim_until=time.time() + 3600, idle_exit_s=0.3, cell_env_drop=("PYTHONPATH", "LAB_*"),
        venv=tmp_path / "venv", venv_lock_sha256=hashlib.sha256(b"lock-1").hexdigest(),
    )
    run_pool(tmp_path, gpu=_FakeGpu(), hostname="lk-h", poll_s=0.01, gpu_wait_s=0.01, elastic=limits)
    env = dict(line.split("=", 1) for line in (tmp_path / "env.txt").read_text().splitlines() if "=" in line)
    assert "LAB_RUN_SET_ID" not in env and "PYTHONPATH" not in env
    assert env["UV_PROJECT_ENVIRONMENT"] == str(tmp_path / "venv") and env["UV_NO_SYNC"] == "1"
    assert env["OMP_NUM_THREADS"] == "1" and env["CUDA_VISIBLE_DEVICES"] == "3"


def test_elastic_cell_with_another_uv_lock_fails_loudly(tmp_path):
    _env_cell(tmp_path, b"lock-2")
    limits = ElasticRun(
        claim_until=time.time() + 3600, idle_exit_s=0.3,
        venv=tmp_path / "venv", venv_lock_sha256=hashlib.sha256(b"lock-1").hexdigest(),
    )
    run_pool(tmp_path, gpu=_FakeGpu(), hostname="lk-h", poll_s=0.01, gpu_wait_s=0.01, elastic=limits)
    (res,) = store.load_results(tmp_path, "q")
    assert res["rc"] == 2 and not (tmp_path / "env.txt").exists()
    assert "differs from the pool's environment" in Path(res["log"]).read_text()


# ------------------------- memory headroom -------------------------


def test_headroom_is_added_to_every_admission(tmp_path):
    (tmp_path / f"gpu_policy.{HOST}.json").write_text(
        json.dumps({"gpus": [0], "cap_per_gpu": 4, "free_mem_mib": 1, "headroom_mib": 8192})
    )
    free = {0: 10000}
    gm = GpuManager(
        tmp_path, HOST, lock_prefix=str(tmp_path / "locks" / "p"),
        mem_query=lambda: dict(free), mem_interval_s=0.0,
    )
    (tmp_path / "locks").mkdir()
    assert gm.acquire(2000) is None
    slot = gm.acquire(1500)
    assert slot is not None and slot.gpu == 0
    slot.release()


# ------------------------- home-path aliases -------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("cd /home/u/projects/r && python x.py", "cd /home2/u/projects/r && python x.py"),
        ("/home/u/a/src:/home/u/a", "/home2/u/a/src:/home2/u/a"),
        ("--config=/home/u/c.yaml", "--config=/home2/u/c.yaml"),
        ("/home/u", "/home2/u"),
        ("/data/home/u/x /home/user2/x", "/data/home/u/x /home/user2/x"),
    ],
)
def test_localize_rewrites_only_whole_home_prefixes(text, expected):
    assert localize(text, ["/home/u", "/home2/u"], "/home2/u") == expected


def test_localize_is_identity_on_the_home_node():
    assert localize("/home/u/x", ["/home/u", "/home2/u"], "/home/u") == "/home/u/x"


def test_pool_rewrites_cells_with_policy_home_aliases(tmp_path):
    out = tmp_path / "out.txt"
    (tmp_path / "gpu_policy.lk-h.json").write_text(json.dumps({
        "gpus": [0], "cap_per_gpu": 1, "free_mem_mib": 1,
        "home_aliases": ["/nowhere/u", str(Path.home())],
    }))
    store.create_queue(tmp_path, "q")
    store.append_jobs(tmp_path, "q", [Job("p", f"echo /nowhere/u/x > {out}")])
    run_pool(
        tmp_path, gpu=_FakeGpu(), hostname="lk-h", poll_s=0.01, gpu_wait_s=0.01,
        elastic=ElasticRun(claim_until=time.time() + 3600, idle_exit_s=0.3),
    )
    assert out.read_text().strip() == f"{Path.home()}/x"


# ------------------------- archiving ended batches -------------------------


def test_own_batch_matches_only_this_campaigns_ids(tmp_path):
    cfg = _cfg(tmp_path)
    smoke = _cfg(tmp_path, smoke=True)
    assert labkit.own_batch(cfg, labkit.batch_run_set_id(cfg, 7, "20261211"))
    assert not labkit.own_batch(cfg, labkit.batch_run_set_id(_cfg(tmp_path, name="other"), 7, "20261211"))
    assert not labkit.own_batch(cfg, "20261211_recovery-selftest_smoke1")
    assert labkit.own_batch(smoke, labkit.batch_run_set_id(smoke, 1, "20261211"))
    assert not labkit.own_batch(smoke, labkit.batch_run_set_id(cfg, 1, "20261211"))


def test_archivable_waits_for_every_pool_record_of_the_batch():
    records = {
        "a": {"lab_run_set_id": "b1", "ended_utc": "x"},
        "b": {"lab_run_set_id": "b1"},
        "c": {"lab_run_set_id": "b2", "released_utc": "x"},
    }
    assert labkit.archivable(["b1", "b2", "sweep"], records) == ["b2", "sweep"]


def test_archive_batch_never_calls_lab_for_another_campaigns_run_set(tmp_path):
    calls = []
    assert not labkit.archive_batch(
        _cfg(tmp_path), "20261211_recovery-selftest_smoke1", run=lambda argv, **kw: calls.append(argv)
    )
    assert calls == []


def _state(tmp_path: Path, **state) -> None:
    sdir = labkit.state_dir(tmp_path, "camp")
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "supervisor.json").write_text(json.dumps(state))


def test_supervise_once_archives_ended_batches_once_their_records_are_final(tmp_path):
    cfg = _cfg(tmp_path)
    done_b = labkit.batch_run_set_id(cfg, 1, "20261211")
    open_b = labkit.batch_run_set_id(cfg, 2, "20261211")
    _state(tmp_path, next_batch=3, batches=[
        {"run_set_id": done_b, "kind": "pool"}, {"run_set_id": open_b, "kind": "pool"},
    ])
    labkit.write_pool_record(tmp_path, "camp", "lk-a", lab_run_set_id=done_b, ended_utc="x")
    labkit.write_pool_record(
        tmp_path, "camp", "lk-b", host="elsewhere", lab_run_set_id=open_b,
        lab_jobkey="pool.slot-0", lab_attempt=1,
    )
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv[1:])
        if argv[1] == "ps":
            rows = [{"job": "pool.slot-0", "state": "done", "rc": 0, "attempt": 1}]
            return subprocess.CompletedProcess(argv, 0, json.dumps(rows), "")
        if argv[1] == "archive":
            return subprocess.CompletedProcess(argv, 0, f"archived {argv[2]}\n", "")
        return subprocess.CompletedProcess(argv, 0, "[]", "")

    first = labkit.supervise_once(cfg, run=fake_run)
    assert first["archived"] == [done_b]
    assert [e["run_set_id"] for e in first["ended_batches"]] == [open_b]
    # lk-b held no claims, so this pass released it; the next pass archives its batch.
    calls.clear()
    second = labkit.supervise_once(cfg, run=fake_run)
    assert second["archived"] == [open_b] and second["ended_batches"] == []
    assert calls == [["archive", open_b]]


def test_supervise_once_retries_a_refused_archive_then_gives_up(tmp_path):
    cfg = _cfg(tmp_path)
    rid = labkit.batch_run_set_id(cfg, 1, "20261211")

    def refusing(argv, **kw):
        if argv[1] == "archive":
            return subprocess.CompletedProcess(argv, 2, "", "lab: has not ended (no DONE marker)")
        return subprocess.CompletedProcess(argv, 0, "[]", "")

    _state(tmp_path, ended_batches=[{"run_set_id": rid, "tries": 0}])
    state = labkit.supervise_once(cfg, run=refusing)
    assert state["archived"] == [] and state["ended_batches"] == [{"run_set_id": rid, "tries": 1}]

    _state(tmp_path, ended_batches=[{"run_set_id": rid, "tries": labkit.ARCHIVE_TRIES - 1}])
    assert labkit.supervise_once(cfg, run=refusing)["ended_batches"] == []
