"""LabKit execution for jobq: pools as LabKit jobs, and the supervisor that submits them.

A LabKit pool is one cell of a small LabKit run-set (a *batch*) that runs
``python -m scripts.jobq_labkit_pool --cell <cell.yaml>``. LabKit gives the job one
whole GPU (pool jobs never state ``gpu_mem_gb`` unless sharing is asked for, so LabKit
never packs two pools on one GPU), and the pool packs this campaign's cells onto that
GPU with the usual memory gate and reservation ledger.

Identity: ``lk-<host>-<run_set>-<cell>-a<attempt>`` from LabKit's job environment, so
every pool incarnation has its own claim owner, policy file and pid file. A dead
incarnation never runs again; its claims are released on its own host, where pids can
be checked: by every later pool there (``store.steal_stale_host``), by the supervisor
when it runs on that host, or by a one-cell CPU *sweep* batch the supervisor pins to
that host. Nothing ever releases another host's claims from afar.

The supervisor (``jobq labkit-supervise``, one per campaign, tmux) submits batches
while the campaign's queues hold claimable work, within the campaign's GPU share and a
pending-pool limit, and backs off when pools keep failing to start. Pools exit 0 when
idle, paused or past ``max_life_s``; the supervisor submits new ones when demand comes
back. Once a batch has ended and every pool record that names it is final, the
supervisor moves it out of LabKit's queue with ``lab archive`` (its own batches only;
a refusal is logged and retried, never fatal). With ``explicit_gpus`` every pool is its
own one-cell batch pinned to one listed GPU index, and an index stays taken while its
batch is active in ``supervisor.json``. State lives under ``<root>/labkit/<campaign>/``: ``supervisor.json``,
``pools/<identity>.json`` and ``PAUSED``. Batch specs are written untracked under
``<repo>/.lab_specs/`` (``lab submit`` reads the spec from inside the repo it pins).
"""

from __future__ import annotations

import getpass
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from subliminal_learning.jobqueue import elastic, store
from subliminal_learning.jobqueue.worker import (
    DEFAULT_FAIL_STREAK_LIMIT,
    ElasticRun,
    PoolOutcome,
    run_pool,
)
from subliminal_learning.utils.io import atomic_write_json

BACKEND = "labkit"
POOL_MODULE = "scripts.jobq_labkit_pool"
POOL_STAGE = "pool"
SWEEP_STAGE = "sweep"
IDENTITY_PREFIX = "lk-"
LIVE_STATES = frozenset({"pending", "running"})
TERMINAL_STATES = frozenset({"done", "failed", "blocked"})
CRASH_STREAK = 3
CRASH_BACKOFF_S = 1800.0
# LabKit's rc of a job it cancelled (`lab cancel`): a pause, not a crash.
LAB_EXIT_CANCELLED = -15
SUBMIT_HISTORY = 50
# Passes an ended batch is retried with `lab archive` before the supervisor gives up.
ARCHIVE_TRIES = 20
# Settings ``supervisor.json`` records only when set, so it is unchanged without them.
STATE_OPTIONAL = frozenset({"use_held", "hold_label", "explicit_gpus", "borrow"})
DEFAULT_LOCK_PREFIX = f"/dev/shm/{getpass.getuser()}-jobq"
# Removed from a cell's environment: LabKit's PYTHONPATH points at the POOL's pin, and
# the LAB_* variables describe the pool job, not the cell.
CELL_ENV_DROP = ("PYTHONPATH", "VIRTUAL_ENV", "LAB_*")
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
_SLUG_UNSAFE = re.compile(r"[^a-z0-9-]+")


# --------------------------- identity / pool start ---------------------------


def labkit_identity(env: Mapping[str, str]) -> str:
    """``lk-<host>-<run_set>-<cell>-a<attempt>`` of this LabKit job.

    Raises:
        RuntimeError: Not inside a LabKit job (a ``LAB_*`` variable is missing).
    """
    keys = ("LAB_NODE", "LAB_RUN_SET_ID", "LAB_CELL_ID", "LAB_ATTEMPT")
    missing = [k for k in keys if not env.get(k)]
    if missing:
        raise RuntimeError(f"--labkit needs LabKit's job environment; missing {missing}")
    raw = (
        f"{IDENTITY_PREFIX}{env['LAB_NODE']}-{env['LAB_RUN_SET_ID']}-"
        f"{env['LAB_CELL_ID']}-a{env['LAB_ATTEMPT']}"
    )
    return _UNSAFE.sub("-", raw)


def state_dir(root: Path, name: str) -> Path:
    return elastic.state_dir(root, BACKEND, name)


def paused_path(root: Path, name: str) -> Path:
    return elastic.paused_path(root, BACKEND, name)


def pool_records(root: Path, name: str) -> dict[str, dict]:
    return elastic.pool_records(root, BACKEND, name)


def write_pool_record(root: Path, name: str, node: str, **fields) -> Path:
    return elastic.write_pool_record(root, BACKEND, name, node, **fields)


def prepare_pool(
    root: Path,
    name: str,
    template: Path,
    *,
    idle_exit_s: float,
    max_life_s: float,
    env: Mapping[str, str] | None = None,
) -> tuple[str, ElasticRun]:
    """Set up this LabKit job's pool: identity, allocation policy, record, limits.

    Returns:
        A tuple (node, limits): the pool's identity and its :class:`ElasticRun`.
    """
    env = os.environ if env is None else env
    start = time.time()
    node = labkit_identity(env)
    gpus = elastic.allocated_gpus(env)
    elastic.write_allocation_policy(root, node, template, gpus)
    claim_until = start + max_life_s if max_life_s > 0 else math.inf
    limits = ElasticRun(
        claim_until=claim_until,
        idle_exit_s=idle_exit_s,
        pause_file=paused_path(root, name),
        cell_env_drop=CELL_ENV_DROP,
        venv=Path(sys.prefix),
        venv_lock_sha256=env.get("LAB_UV_LOCK_SHA256") or None,
        steal_host=socket.gethostname(),
        watch_parent=True,
    )
    write_pool_record(
        root, name, node,
        identity=node,
        host=socket.gethostname(),
        gpus=gpus,
        pid=os.getpid(),
        lab_run_set_id=env["LAB_RUN_SET_ID"],
        lab_jobkey=env.get("LAB_JOBKEY", ""),
        lab_attempt=int(env["LAB_ATTEMPT"]),
        started_utc=elastic.iso(start),
        claim_until_utc=None if math.isinf(claim_until) else elastic.iso(claim_until),
        ended_utc=None,
        exit_reason=None,
        cells_started=None,
    )
    return node, limits


def sweep_host(
    root: Path, queues: Iterable[str] | None, host: str
) -> list[tuple[str, str]]:
    """Release claims of dead LabKit pool identities started on ``host`` (run there)."""
    released = []
    for q in elastic.visible_queues(root, queues):
        for jk in store.steal_stale_host(root, q, host, IDENTITY_PREFIX):
            released.append((q, jk))
    return released


def _expand(path: str) -> Path:
    return Path(os.path.expanduser(path))


def run_cell(cell: Mapping[str, Any], env: Mapping[str, str] | None = None) -> PoolOutcome:
    """Run one LabKit cell of a batch: a pool, or a same-host claim sweep.

    Args:
        cell: LabKit's ``cell.yaml`` (``params`` holds the batch settings).
        env: The job environment (default ``os.environ``).

    Returns:
        How the pool ended (a sweep returns reason ``sweep``).
    """
    p = cell["params"]
    root = _expand(p["root"])
    queues = list(p["queues"]) if p.get("queues") else None
    if p.get("mode") == SWEEP_STAGE:
        host = socket.gethostname()
        released = sweep_host(root, queues, host)
        for q, jk in released:
            logger.warning("Swept dead pool claim {} {} on {}", q, jk, host)
        logger.info("Sweep on {}: released {} claim(s)", host, len(released))
        return PoolOutcome(SWEEP_STAGE, 0)
    name = p["name"]
    node, limits = prepare_pool(
        root, name, _expand(p["policy_template"]),
        idle_exit_s=float(p["idle_exit_s"]),
        max_life_s=float(p["max_life_s"]),
        env=env,
    )
    try:
        outcome = run_pool(
            root,
            workers=int(p["workers"]),
            queues=queues,
            hostname=node,
            lock_prefix=p.get("lock_prefix") or DEFAULT_LOCK_PREFIX,
            fail_streak_limit=int(p.get("fail_streak_limit", DEFAULT_FAIL_STREAK_LIMIT)),
            elastic=limits,
        )
    except Exception:
        write_pool_record(root, name, node, ended_utc=store.now_iso(), exit_reason="error")
        raise
    write_pool_record(
        root, name, node,
        ended_utc=store.now_iso(),
        exit_reason=outcome.reason,
        cells_started=outcome.cells_started,
    )
    return outcome


# --------------------------- supervisor ---------------------------


@dataclass(frozen=True)
class LabkitConfig:
    """One campaign's LabKit pool settings.

    Attributes:
        root: Campaign queue root (on the NFS home so every node sees it).
        name: Campaign name (unique; names the batches).
        repo: Checkout the batches are submitted from (``lab submit`` pins it).
        code_sha: Pushed commit the pools run (``lab submit --code-sha``).
        project: LabKit project name (lowercase letters, digits, dashes).
        policy_template: GPU policy JSON whose ``gpus`` each pool replaces.
        nodes: LabKit nodes pools may run on (each must mount the queue root).
        queues: Restrict pools to these queues; None = all under ``root``.
        workers_per_gpu: Pool threads per pool (= the policy's ``cap_per_gpu``).
        cpus: CPU threads LabKit reserves per pool.
        max_gpus: This campaign's GPU share (running + pending pools).
        max_pending_pools: Pending pool jobs allowed at once.
        priority: LabKit priority of the batches.
        idle_exit_s: Pools exit after this long with nothing to run.
        max_life_s: Pools stop claiming after this long (0 = no limit).
        share_mem_gb: >0 lets a pool start on a GPU another user occupies when this
            much memory (plus LabKit's reserve) is unused; 0 = whole free GPUs only.
        use_held: Pools may take over GPUs this user holds with ``lab hold``; LabKit
            stops only the holder of the GPU a pool gets. Free GPUs stay eligible.
        hold_label: Only take over holds with this label (needs ``use_held``).
        explicit_gpus: GPU indices on the one node in ``nodes``; each pool is pinned to
            one of them (LabKit's ``explicit_gpus``) and no other GPU is ever used.
        borrow: Pools run only on LabKit's ``lendable`` GPUs and give them back when
            another user arrives (LabKit ``borrow: true``); excludes ``share_mem_gb``
            and ``use_held``, as LabKit does. With ``explicit_gpus`` the listed GPUs
            must be lendable.
        lock_prefix: Node-local GPU slot lock prefix of the pools.
        smoke: Batches are LabKit smoke run-sets (``_smoke`` ids, ``smoke/`` tree).
        done_marker: The supervisor exits once this file exists.
        interval_s: Seconds between passes.
        lab_bin: The ``lab`` command.
    """

    root: Path
    name: str
    repo: Path
    code_sha: str
    project: str
    policy_template: Path
    nodes: tuple[str, ...]
    queues: tuple[str, ...] | None = None
    workers_per_gpu: int = 1
    cpus: int = 4
    max_gpus: int = 8
    max_pending_pools: int = 4
    priority: int = 0
    idle_exit_s: int = 600
    max_life_s: int = 86400
    share_mem_gb: float = 0.0
    use_held: bool = False
    hold_label: str = ""
    explicit_gpus: tuple[int, ...] = ()
    borrow: bool = False
    lock_prefix: str = DEFAULT_LOCK_PREFIX
    smoke: bool = False
    done_marker: Path | None = None
    interval_s: float = 60.0
    lab_bin: str = "lab"

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", self.project):
            raise ValueError(f"project must be lowercase letters, digits, dashes: {self.project!r}")
        if not self.nodes:
            raise ValueError("nodes must name at least one LabKit node")
        if self.max_gpus < 1 or self.max_pending_pools < 1 or self.workers_per_gpu < 1:
            raise ValueError("max_gpus, max_pending_pools and workers_per_gpu must be >= 1")
        if not re.fullmatch(r"[0-9a-f]{7,40}", self.code_sha):
            raise ValueError(f"code_sha must be a commit hash: {self.code_sha!r}")
        if self.hold_label and not self.use_held:
            raise ValueError(f"hold_label {self.hold_label!r} needs use_held")
        if self.explicit_gpus:
            if len(self.nodes) != 1:
                raise ValueError("explicit_gpus needs exactly one node")
            if len(set(self.explicit_gpus)) != len(self.explicit_gpus) or min(self.explicit_gpus) < 0:
                raise ValueError(f"explicit_gpus must be unique indices >= 0: {self.explicit_gpus!r}")
            if self.max_gpus > len(self.explicit_gpus):
                raise ValueError(
                    f"max_gpus {self.max_gpus} exceeds the {len(self.explicit_gpus)} explicit_gpus"
                )
        if self.borrow and (self.share_mem_gb > 0 or self.use_held):
            raise ValueError("borrow excludes share_mem_gb and use_held")


def _home_rel(path: Path) -> str:
    """``~/...`` form of ``path`` when it is under HOME (portable across mounts)."""
    p = Path(path)
    try:
        return "~/" + str(p.relative_to(Path.home()))
    except ValueError:
        return str(p)


def _batch_slug(cfg: LabkitConfig) -> str:
    return _SLUG_UNSAFE.sub("-", cfg.name.lower()).strip("-") or "campaign"


def batch_run_set_id(cfg: LabkitConfig, n: int, day: str) -> str:
    """``<YYYYMMDD>_jobq-<campaign>_b<NNNN>[_smoke]``: a valid LabKit run-set id."""
    rid = f"{day}_jobq-{_batch_slug(cfg)}_b{n:04d}"
    return rid + "_smoke" if cfg.smoke else rid


def own_batch(cfg: LabkitConfig, run_set_id: str) -> bool:
    """Whether ``run_set_id`` has the shape of one of this campaign's batch ids."""
    smoke = "_smoke" if cfg.smoke else ""
    pattern = rf"\d{{8}}_jobq-{re.escape(_batch_slug(cfg))}_b\d{{4}}{smoke}"
    return re.fullmatch(pattern, run_set_id) is not None


def batch_spec(
    cfg: LabkitConfig,
    run_set_id: str,
    slots: int,
    sweep_host: str | None = None,
    gpu: int | None = None,
) -> dict[str, Any]:
    """LabKit run-set spec for ``slots`` pools, or one CPU sweep pinned to a host.

    Args:
        gpu: Pin the batch's one pool to this GPU index of the node.

    Raises:
        ValueError: ``gpu`` is given for more than one pool.
    """
    if gpu is not None and slots != 1:
        raise ValueError(f"a pinned batch holds one pool, not {slots}")
    params = {
        "root": _home_rel(cfg.root),
        "name": cfg.name,
        "queues": list(cfg.queues) if cfg.queues else None,
    }
    if sweep_host is not None:
        stage = {
            "name": SWEEP_STAGE,
            "module": POOL_MODULE,
            "params": {**params, "mode": SWEEP_STAGE},
            "requirements": {"gpus": 0, "cpus": 1, "nodes": [sweep_host]},
        }
    else:
        req: dict[str, Any] = {"gpus": 1, "cpus": cfg.cpus, "nodes": list(cfg.nodes)}
        if cfg.share_mem_gb > 0:
            req.update(share=True, gpu_mem_gb=cfg.share_mem_gb)
        if cfg.use_held:
            req["use_held"] = True
            if cfg.hold_label:
                req["hold_label"] = cfg.hold_label
        if gpu is not None:
            req["explicit_gpus"] = [gpu]
        if cfg.borrow:
            req["borrow"] = True
        stage = {
            "name": POOL_STAGE,
            "module": POOL_MODULE,
            "grid": {"slot": list(range(slots))},
            "params": {
                **params,
                "mode": POOL_STAGE,
                "policy_template": _home_rel(cfg.policy_template),
                "workers": cfg.workers_per_gpu,
                "idle_exit_s": cfg.idle_exit_s,
                "max_life_s": cfg.max_life_s,
                "lock_prefix": cfg.lock_prefix,
            },
            "requirements": req,
        }
    return {
        "run_set_id": run_set_id,
        "project": cfg.project,
        "max_attempts": 2,
        "priority": cfg.priority,
        "smoke": cfg.smoke,
        "stages": [stage],
    }


def write_spec(cfg: LabkitConfig, spec: Mapping[str, Any]) -> Path:
    """Write the batch spec under ``<repo>/.lab_specs/`` (untracked)."""
    path = Path(cfg.repo) / ".lab_specs" / f"{spec['run_set_id']}.yaml"
    store.mkdir_open(path.parent)
    path.write_text(yaml.safe_dump(dict(spec), sort_keys=False))
    return path


def _run_lab(
    lab_bin: str, args: Sequence[str], cwd: Path | None, run: Callable
) -> subprocess.CompletedProcess | None:
    try:
        return run(
            [lab_bin, *args], capture_output=True, text=True, timeout=1800,
            cwd=None if cwd is None else str(cwd),
        )
    except (OSError, subprocess.SubprocessError):
        logger.exception("lab {} failed", " ".join(args))
        return None


def _lab(cfg: LabkitConfig, args: Sequence[str], run: Callable) -> subprocess.CompletedProcess | None:
    return _run_lab(cfg.lab_bin, args, cfg.repo, run)


def lab_ps(cfg: LabkitConfig, run_set_id: str, run: Callable = subprocess.run) -> list[dict] | None:
    """Rows of ``lab ps <run_set> --json`` (None: LabKit state unknown)."""
    return lab_ps_rows(run_set_id, cfg.lab_bin, cfg.repo, run)


def lab_ps_rows(
    run_set_id: str,
    lab_bin: str = "lab",
    cwd: Path | None = None,
    run: Callable = subprocess.run,
) -> list[dict] | None:
    """Rows of ``lab ps <run_set> --json`` (None: LabKit state unknown)."""
    out = _run_lab(lab_bin, ["ps", run_set_id, "--json"], cwd, run)
    if out is None or out.returncode != 0:
        if out is not None:
            logger.error("lab ps {} rc={} stderr={!r}", run_set_id, out.returncode, out.stderr[-500:])
        return None
    try:
        rows = json.loads(out.stdout)
    except json.JSONDecodeError:
        logger.error("lab ps {} printed no JSON: {!r}", run_set_id, out.stdout[-500:])
        return None
    return rows if isinstance(rows, list) else None


def submit_batch(cfg: LabkitConfig, spec_path: Path, run: Callable = subprocess.run) -> str | None:
    """``lab submit <spec> --no-tests --code-sha <sha>``; the run-set id, or None."""
    out = _lab(
        cfg, ["submit", str(spec_path), "--no-tests", "--code-sha", cfg.code_sha], run
    )
    if out is None:
        return None
    if out.returncode != 0:
        logger.error("lab submit rc={} stdout={!r} stderr={!r}", out.returncode, out.stdout[-800:], out.stderr[-800:])
        return None
    try:
        return str(json.loads(out.stdout)["run_set_id"])
    except (json.JSONDecodeError, KeyError, TypeError):
        logger.error("lab submit printed no run_set_id: {!r}", out.stdout[-800:])
        return None


def cancel(cfg: LabkitConfig, run_set_id: str, jobkey: str | None = None, run: Callable = subprocess.run) -> bool:
    """``lab cancel <run_set> [--jobkey JOB]``; whether lab accepted it."""
    args = ["cancel", run_set_id] + (["--jobkey", jobkey] if jobkey else [])
    out = _lab(cfg, args, run)
    ok = out is not None and out.returncode == 0
    if not ok and out is not None:
        logger.error("lab {} rc={} stderr={!r}", " ".join(args), out.returncode, out.stderr[-500:])
    return ok


def archive_batch(cfg: LabkitConfig, run_set_id: str, run: Callable = subprocess.run) -> bool:
    """``lab archive <run_set>`` for one of this campaign's batches; whether it moved.

    Never touches a run-set that is not this campaign's batch; a refusal is logged.
    """
    if not own_batch(cfg, run_set_id):
        logger.error("not archiving {}: not a batch of campaign {}", run_set_id, cfg.name)
        return False
    out = _lab(cfg, ["archive", run_set_id], run)
    ok = out is not None and out.returncode == 0
    if not ok and out is not None:
        logger.warning("lab archive {} rc={} stderr={!r}", run_set_id, out.returncode, out.stderr[-500:])
    return ok


def archivable(ended: Iterable[str], records: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Ended batches whose pool records are all final (pure).

    A batch is archived only after every pool record that names it has ended or been
    released, so the claims of its dead pools were swept first. A sweep batch has no
    pool records and is archivable as soon as it ends.

    Args:
        ended: Run-set ids of batches whose LabKit jobs all ended.
        records: Pool records by identity.
    """
    open_batches = {
        rec.get("lab_run_set_id")
        for rec in records.values()
        if not (rec.get("ended_utc") or rec.get("released_utc"))
    }
    return [rs for rs in ended if rs not in open_batches]


def _epoch(iso_text: str | None) -> float | None:
    if not iso_text:
        return None
    try:
        return datetime.fromisoformat(iso_text).timestamp()
    except ValueError:
        return None


def dead_identities(
    records: Mapping[str, Mapping[str, Any]],
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    active: Iterable[str],
) -> list[str]:
    """Pool identities whose LabKit job is no longer alive (pure).

    Dead = the record has not ended and its batch is no longer active, or LabKit's row
    for its job is not live, or that attempt already ended (LabKit's ``attempt`` counts
    finished attempts, so attempt N is over once the row shows ``attempt >= N``).

    Args:
        records: Pool records by identity.
        rows: ``lab ps`` rows of each active batch.
        active: Active batch run-set ids.
    """
    active = set(active)
    dead = []
    for node, rec in records.items():
        if rec.get("ended_utc") or rec.get("released_utc"):
            continue
        rs = rec.get("lab_run_set_id")
        if rs not in active:
            dead.append(node)
            continue
        row = next((r for r in rows.get(rs, ()) if r.get("job") == rec.get("lab_jobkey")), None)
        if row is None:
            continue  # LabKit has not shown the job yet: unknown, never dead
        finished = int(row.get("attempt") or 0)
        if row.get("state") not in LIVE_STATES or finished >= int(rec.get("lab_attempt") or 1):
            dead.append(node)
    return dead


def crash_loop(outcomes: Sequence[Mapping[str, Any]], now: float) -> bool:
    """Whether the last ``CRASH_STREAK`` ended pool jobs all failed, the newest recently.

    Args:
        outcomes: ``{"epoch", "state"}`` of ended pool jobs, oldest first.
        now: Current epoch seconds.
    """
    last = list(outcomes)[-CRASH_STREAK:]
    if len(last) < CRASH_STREAK or not all(o.get("state") == "failed" for o in last):
        return False
    return now - float(last[-1]["epoch"]) < CRASH_BACKOFF_S


@dataclass(frozen=True)
class PassPlan:
    """What one supervisor pass decided.

    Attributes:
        pools: Pools to submit (one batch; one batch per pool with ``explicit_gpus``).
        running: This campaign's running pool jobs before submitting.
        pending: This campaign's pending pool jobs before submitting.
        reason: Why fewer pools than wanted were submitted ("" if none held back).
    """

    pools: int
    running: int
    pending: int
    reason: str


def plan_pass(
    cfg: LabkitConfig,
    pool_rows: Sequence[Mapping[str, Any]],
    unpinned: int,
    paused: bool,
    crashing: bool = False,
) -> PassPlan:
    """Decide how many pools to submit from live pool jobs and pending work (pure)."""
    running = sum(r.get("state") == "running" for r in pool_rows)
    pending = sum(r.get("state") == "pending" for r in pool_rows)
    if paused:
        return PassPlan(0, running, pending, "paused")
    if crashing:
        return PassPlan(0, running, pending, "crash-loop")
    wanted = max(0, math.ceil(unpinned / cfg.workers_per_gpu) - running - pending)
    room = cfg.max_gpus - running - pending
    slots = cfg.max_pending_pools - pending
    pools = max(0, min(wanted, room, slots))
    reason = ""
    if pools < wanted:
        reason = "pending-pool limit" if slots <= pools else "GPU budget"
    return PassPlan(pools, running, pending, reason)


def free_explicit_gpus(cfg: LabkitConfig, active: Iterable[Mapping[str, Any]]) -> list[int]:
    """Listed GPU indices that no active batch of this campaign is pinned to (pure)."""
    taken = {g for b in active for g in b.get("explicit_gpus") or ()}
    return [g for g in cfg.explicit_gpus if g not in taken]


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d")


def _claim_holders(root: Path, queues: Iterable[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for q in queues:
        for _jk, owner in store.claim_owners(root, q):
            node = str(owner.get("node") or "")
            counts[node] = counts.get(node, 0) + 1
    return counts


def supervise_once(cfg: LabkitConfig, run: Callable = subprocess.run, now: float | None = None) -> dict | None:
    """One supervisor pass; returns the state written to ``supervisor.json``.

    Returns:
        The new state, or None when LabKit's state could not be read (nothing done).
    """
    now = time.time() if now is None else now
    sdir = state_dir(cfg.root, cfg.name)
    prev = elastic.read_json(sdir / "supervisor.json") or {}
    batches = [dict(b) for b in prev.get("batches") or []]
    ended = [dict(e) for e in prev.get("ended_batches") or []]
    outcomes = list(prev.get("outcomes") or [])
    rows: dict[str, list[dict]] = {}
    for b in batches:
        got = lab_ps(cfg, b["run_set_id"], run)
        if got is None:
            return None
        rows[b["run_set_id"]] = got
    active = []
    for b in batches:
        brows = rows[b["run_set_id"]]
        if brows and all(r.get("state") in TERMINAL_STATES for r in brows):
            if b["kind"] == POOL_STAGE:
                outcomes += [
                    {"epoch": now, "state": r.get("state")}
                    for r in brows
                    if r.get("rc") != LAB_EXIT_CANCELLED
                ]
            ended.append({"run_set_id": b["run_set_id"], "tries": 0})
            continue
        active.append(b)
    active_ids = {b["run_set_id"] for b in active}
    queues = elastic.visible_queues(cfg.root, cfg.queues)
    records = pool_records(cfg.root, cfg.name)
    dead = dead_identities(records, rows, active_ids)
    holders = _claim_holders(cfg.root, queues)
    here = socket.gethostname()
    sweep_hosts = sorted({
        str(records[n].get("host")) for n in dead
        if holders.get(n) and records[n].get("host")
    })
    swept = []
    for host in sweep_hosts:
        if host == here:
            swept += sweep_host(cfg.root, queues, here)
    for node in dead:
        if not holders.get(node):
            write_pool_record(cfg.root, cfg.name, node, released_utc=store.now_iso())
    ready = set(archivable([e["run_set_id"] for e in ended], records))
    archived, still_ended = [], []
    for e in ended:
        if e["run_set_id"] in ready and archive_batch(cfg, e["run_set_id"], run):
            archived.append(e["run_set_id"])
            continue
        e["tries"] = int(e.get("tries") or 0) + (e["run_set_id"] in ready)
        if e["tries"] >= ARCHIVE_TRIES:
            logger.error("giving up archiving {} after {} tries", e["run_set_id"], e["tries"])
            continue
        still_ended.append(e)
    remote = [
        h for h in sweep_hosts
        if h != here and not any(b["kind"] == SWEEP_STAGE and b.get("host") == h for b in active)
    ]
    unpinned, pinned = elastic.demand(cfg.root, cfg.queues)
    pool_rows = [r for b in active if b["kind"] == POOL_STAGE for r in rows[b["run_set_id"]]]
    crashing = crash_loop(outcomes, now)
    plan = plan_pass(cfg, pool_rows, unpinned, paused_path(cfg.root, cfg.name).exists(), crashing)
    next_batch = int(prev.get("next_batch") or 1)
    submitted = []
    requests: list[tuple[str | None, int, int | None]] = [(h, 1, None) for h in remote]
    if cfg.explicit_gpus:
        requests += [(None, 1, g) for g in free_explicit_gpus(cfg, active)[: plan.pools]]
    elif plan.pools:
        requests.append((None, plan.pools, None))
    for host, slots, gpu in requests:
        rid = batch_run_set_id(cfg, next_batch, _today())
        next_batch += 1
        spec_path = write_spec(cfg, batch_spec(cfg, rid, slots, sweep_host=host, gpu=gpu))
        got = submit_batch(cfg, spec_path, run)
        if got is None:
            continue
        kind = SWEEP_STAGE if host else POOL_STAGE
        batch = {"run_set_id": got, "kind": kind, "host": host, "slots": slots, "epoch": now}
        if gpu is not None:
            batch["explicit_gpus"] = [gpu]
        active.append(batch)
        submitted.append(got)
    state = {
        "config": {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in asdict(cfg).items()
            if v or k not in STATE_OPTIONAL
        },
        "host": here,
        "pid": os.getpid(),
        "updated_utc": store.now_iso(),
        "unpinned_pending": unpinned,
        "pinned_ignored": pinned,
        "running_pools": plan.running,
        "pending_pools": plan.pending,
        "held_back": plan.reason,
        "submitted": submitted,
        "dead_identities": dead,
        "swept_claims": len(swept),
        "paused": plan.reason == "paused",
        "crash_loop": crashing,
        "next_batch": next_batch,
        "batches": active,
        "ended_batches": still_ended,
        "archived": archived,
        "outcomes": outcomes[-SUBMIT_HISTORY:],
    }
    store.mkdir_open(sdir)
    atomic_write_json(sdir / "supervisor.json", state)
    return state


def supervise(cfg: LabkitConfig, run: Callable = subprocess.run, max_passes: int | None = None) -> None:
    """Run passes every ``interval_s`` until the done marker exists."""
    passes = 0
    while cfg.done_marker is None or not Path(cfg.done_marker).exists():
        state = supervise_once(cfg, run)
        if state is not None and (state["submitted"] or state["swept_claims"] or state["archived"]):
            logger.info(
                "{}: submitted {} swept {} archived {} (running {} / pending {} pools, pending cells {}{})",
                cfg.name, state["submitted"], state["swept_claims"], state["archived"], state["running_pools"],
                state["pending_pools"], state["unpinned_pending"],
                f", held back: {state['held_back']}" if state["held_back"] else "",
            )
        passes += 1
        if max_passes is not None and passes >= max_passes:
            return
        time.sleep(cfg.interval_s)
    logger.info("{}: done marker {} present; supervisor exiting", cfg.name, cfg.done_marker)


def active_batches(root: Path, name: str) -> list[dict]:
    """Batches the supervisor last saw as active (pure read)."""
    state = elastic.read_json(state_dir(root, name) / "supervisor.json") or {}
    return [dict(b) for b in state.get("batches") or []]


def pause(cfg: LabkitConfig, now_mode: bool, run: Callable = subprocess.run) -> dict[str, list[str]]:
    """Pause a campaign: no new pools; pending pool jobs cancelled; live pools drain.

    With ``now_mode`` every active pool batch is cancelled: LabKit SIGTERMs the pools,
    whose cells go back to pending without an attempt charge.

    Returns:
        ``{"cancelled": [...], "draining": [...]}`` (run-set ids or ``rs:job``).
    """
    p = paused_path(cfg.root, cfg.name)
    store.mkdir_open(p.parent)
    p.touch()
    cancelled, draining = [], []
    for b in active_batches(cfg.root, cfg.name):
        if b["kind"] != POOL_STAGE:
            continue
        rs = b["run_set_id"]
        if now_mode:
            if cancel(cfg, rs, run=run):
                cancelled.append(rs)
            continue
        for row in lab_ps(cfg, rs, run) or []:
            if row.get("state") == "pending":
                if cancel(cfg, rs, row.get("job"), run=run):
                    cancelled.append(f"{rs}:{row.get('job')}")
            elif row.get("state") == "running":
                draining.append(f"{rs}:{row.get('job')}")
    return {"cancelled": cancelled, "draining": draining}
