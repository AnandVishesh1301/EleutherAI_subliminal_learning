"""The threaded worker pool: claim -> acquire GPU -> run -> record, log-and-continue.

One process, ``--workers N`` threads, all sharing one :class:`GpuManager` (so the per-GPU
slot cap is global). Each thread loops over the READY queues (node filter + deps satisfied,
ordered by priority desc then created_utc), steals its own node's stale claims, claims the
first pending job, runs it, records the result, and moves on. A job failure never aborts the
pool. Between jobs it honors the ``stop.<hostname>`` file (and, in Slurm mode, the campaign's
``PAUSED`` file).

A thread that returns while some queue is still incomplete is replaced by the
supervisor (RESPAWN). Threads exit on ``all_complete()``, which is only final for a
one-shot drain: under a campaign driver that submits the next stage later, the pool
would otherwise keep whichever thread happened to be mid-job and run the new stage
single-threaded, and the ``while true`` respawn in the launchers never fires because
the process never exits.

Master-log verbs (``[<iso-utc>] VERB ...``): CLAIM, START, END rc=<rc>, STEAL, WAIT,
RESPAWN, SCANERR <name> (a queue whose steal/claim scan raised; skipped for that pass),
TRIPPED <name>, QUEUE COMPLETE <name>, and a final ALL QUEUES COMPLETE (EXIT stopped when
a stop file ended it). Elastic mode (a pool inside a scheduler job:
``run_pool(elastic=...)``, see ``jobqueue/slurm.py`` and ``jobqueue/labkit.py``) adds
CLOSE <reason>, SIGNAL <name>, PREEMPT <queue> <key> gpu=N, REQUEUE <queue> <key>,
SWEEP <queue> <key> (a dead same-host pool's claim released) and a final EXIT <reason>. The
opt-in GPU-yielding framework (``jobqueue/yielding.py``) adds YIELD gpu=N foreign=K,
KILL <queue> <key> gpu=N, DRAIN <queue> <key> gpu=N pct=P (finishing) (a near-done
job spared under drain_if_near_done), and RECLAIM gpu=N.

A queue whose jobs fail back-to-back is *tripped* rather than drained: a job that
dies during startup (bad config, provenance guard, missing checkpoint) fails in
seconds and deterministically, so an untripped pool converts one broken job into a
whole burnt queue in minutes. The pool keeps serving other queues and re-admits a
tripped one as soon as its pending count grows (i.e. after a requeue). A yield-kill
is NOT a failure and never counts toward the streak.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import signal
import subprocess
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from subliminal_learning.jobqueue import store, yielding
from subliminal_learning.jobqueue.gpu import GpuManager, load_policy
from subliminal_learning.jobqueue.paths import localize, localize_env
from subliminal_learning.jobqueue.store import (
    QueueMeta,
    REPO_ROOT,
    now_iso,
    utc_stamp,
)
from subliminal_learning.jobqueue.model import Job
from subliminal_learning.utils.io import atomic_write_text

DEFAULT_FAIL_STREAK_LIMIT = 5
# Slurm allows 10 s between SIGTERM and SIGKILL at a job's time limit.
PREEMPT_GRACE_S = 5.0


def _spawn_worker(pool: "_Pool", tid: int) -> threading.Thread:
    """Start and return worker thread ``tid`` for ``pool``."""
    t = threading.Thread(target=pool.loop, args=(tid,), name=f"jobq-worker-{tid}")
    t.start()
    return t


class MasterLog:
    """Thread-safe append-only master log; also mirrors each line to loguru."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        # Reentrant: the SIGTERM handler logs from the main thread, maybe mid-log.
        self._lock = threading.RLock()
        store.mkdir_open(self.path.parent)

    def log(self, verb: str, msg: str = "") -> None:
        line = f"[{now_iso()}] {verb} {msg}".rstrip()
        with self._lock:
            with open(self.path, "a") as f:
                f.write(line + "\n")
        logger.info(line)


@dataclass
class _RunHandle:
    """A live job subprocess, tracked per-GPU so the yield watchdog can kill it.

    ``killed`` distinguishes "I killed this to yield the card" from "it exited on its own"
    so the runner requeues (not fails) a yield-killed job. ``log_path``/``start_ts`` feed the
    ``drain_if_near_done`` progress estimate (log-tail regex + elapsed/median); ``drained``
    records that a spared job's DRAIN line was already logged (so it is not re-logged every
    poll while the card stays yielded).
    """

    proc: subprocess.Popen
    queue: str
    job: Job
    gpu: int
    killed: bool = False
    preempted: bool = False
    log_path: str = ""
    start_ts: float = 0.0
    drained: bool = False


def _kill_group(proc: subprocess.Popen, *, grace_s: float = 20.0, poll_s: float = 0.5) -> None:
    """SIGTERM the process's group, wait ``grace_s``, then SIGKILL (best-effort, no raise).

    The job is launched with ``start_new_session=True`` so ``bash -c`` and every child share
    a process group we can signal in one shot.
    """
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        return
    deadline = time.time() + grace_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(poll_s)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _acquire_pid_file(root: Path, hostname: str) -> None:
    """Refuse to start if a live worker pid for THIS node already holds the pid file."""
    p = store.worker_pid_path(root, hostname)
    if p.exists():
        try:
            host, pid_s = p.read_text().strip().split(":")
            pid = int(pid_s)
        except (ValueError, OSError):
            host, pid = "", 0
        if host == hostname and pid and store.pid_alive(pid):
            raise RuntimeError(
                f"a worker is already running on {hostname} (pid {pid}); "
                f"remove {p} if it is stale"
            )
    atomic_write_text(p, f"{hostname}:{os.getpid()}")


class _Pool:
    """Shared coordinator across worker threads (deps, once-only completion logs, stop)."""

    def __init__(
        self,
        root: Path,
        hostname: str,
        gpu: GpuManager,
        master: MasterLog,
        *,
        queues_filter: set[str] | None,
        poll_s: float,
        gpu_wait_s: float,
        fail_streak_limit: int = DEFAULT_FAIL_STREAK_LIMIT,
        slurm: bool = False,
        pinned_only: bool = False,
        pause_file: Path | None = None,
        cell_env_drop: tuple[str, ...] = (),
        venv: Path | None = None,
        venv_lock_sha256: str | None = None,
        steal_host: str | None = None,
        home_aliases: tuple[str, ...] = (),
    ) -> None:
        self.root = Path(root)
        self.hostname = hostname
        self.gpu = gpu
        self.master = master
        self.queues_filter = queues_filter
        self.poll_s = poll_s
        self.gpu_wait_s = gpu_wait_s
        self.fail_streak_limit = fail_streak_limit
        # Reentrant: the SIGTERM handler (main thread) closes the pool, maybe while the
        # main thread already holds this lock (idle_s, close).
        self._lock = threading.RLock()
        self._complete_logged: set[str] = set()
        self._dep_warned: set[str] = set()
        # Live jobs by physical GPU so the yield watchdog can kill this card's jobs:
        # {gpu: {jobkey: _RunHandle}}. Guarded by its own lock (touched from worker
        # threads + the watchdog thread).
        self._running_lock = threading.Lock()
        self._running: dict[int, dict[str, _RunHandle]] = {}
        self._fail_streak: dict[str, int] = {}
        self._tripped_pending: dict[str, int] = {}
        # Elastic mode (Slurm or LabKit): a cell that dies with the pool's SIGTERM is
        # preempted, not failed. The attribute keeps its historical name.
        self.slurm = slurm
        self.pinned_only = pinned_only
        self.pause_file = pause_file
        self.cell_env_drop = tuple(cell_env_drop)
        self.venv = venv
        self.venv_lock_sha256 = venv_lock_sha256
        self.steal_host = steal_host
        self.home_aliases = tuple(home_aliases)
        self.home = str(Path.home())
        self.cells_started = 0
        self._closed = threading.Event()
        self.close_reason = ""
        self._term = threading.Event()
        self._busy = 0
        self._last_busy = time.monotonic()

    # ------------------- Slurm mode: close / idle / preempt -------------------

    @property
    def closed(self) -> bool:
        """Whether claiming has stopped for good (Slurm mode only)."""
        return self._closed.is_set()

    def halted(self) -> bool:
        """Whether threads must claim nothing new: stop file, ``PAUSED``, or closed."""
        if self.pause_file is not None and self.pause_file.exists():
            self.close("paused")
        return store.stop_path(self.root, self.hostname).exists() or self.closed

    def wait_closed(self, timeout: float) -> bool:
        return self._closed.wait(timeout)

    def close(self, reason: str) -> None:
        """Stop claiming new jobs; running ones finish (idempotent)."""
        with self._lock:
            if self._closed.is_set():
                return
            self.close_reason = reason
            self._closed.set()
        self.master.log("CLOSE", reason)

    def _add_busy(self, delta: int) -> None:
        with self._lock:
            self._busy += delta
            self._last_busy = time.monotonic()

    def idle_s(self) -> float:
        """Seconds since this pool last held a job (0 while it holds one)."""
        with self._lock:
            return 0.0 if self._busy else time.monotonic() - self._last_busy

    def preempt_all(self, grace_s: float = PREEMPT_GRACE_S) -> None:
        """Kill every running cell and return its claim to pending, attempt not charged."""
        self._term.set()
        self.close("preempted")
        with self._running_lock:
            handles = [
                h for jobs in self._running.values() for h in jobs.values()
                if h.proc.poll() is None
            ]
            for h in handles:
                h.preempted = True
        killers = []
        for h in handles:
            self.master.log("PREEMPT", f"{h.queue} {h.job.key} gpu={h.gpu}")
            t = threading.Thread(target=_kill_group, args=(h.proc,), kwargs={"grace_s": grace_s, "poll_s": 0.1})
            t.start()
            killers.append(t)
        for t in killers:
            t.join()

    # ------------------- failure circuit breaker -------------------

    def _record_outcome(self, name: str, rc: int) -> None:
        """Count consecutive failures; trip the queue at the limit (<=0 disables)."""
        if self.fail_streak_limit <= 0:
            return
        with self._lock:
            if rc == 0:
                self._fail_streak[name] = 0
                return
            streak = self._fail_streak.get(name, 0) + 1
            self._fail_streak[name] = streak
            if streak < self.fail_streak_limit or name in self._tripped_pending:
                return
            self._tripped_pending[name] = store.queue_status(self.root, name)["pending"]
        self.master.log(
            "TRIPPED",
            f"{name} — {self.fail_streak_limit} consecutive job failures; not "
            "claiming from it again until its pending count grows. Inspect the "
            f"newest log under {store.queue_logs_dir(self.root, name)}, fix the "
            f"cause, then `jobq requeue --root {self.root} --name {name}`.",
        )

    def _is_tripped(self, name: str) -> bool:
        """Whether `name` is still tripped; a requeue (more pending) re-admits it."""
        with self._lock:
            at_trip = self._tripped_pending.get(name)
            if at_trip is None:
                return False
            if store.queue_status(self.root, name)["pending"] <= at_trip:
                return True
            del self._tripped_pending[name]
            self._fail_streak[name] = 0
        self.master.log("WAIT", f"{name} re-admitted after requeue")
        return False

    # ------------------- queue selection -------------------

    def _node_queues(self) -> list[str]:
        """Queue names visible to this node (node filter + optional --queues restriction).

        A ``pinned_only`` pool (the carrier of a legacy pinned queue) sees only the queues
        pinned to its hostname, so it never holds unpinned claims nobody would sweep.
        """
        out = []
        for name in store.list_queues(self.root):
            if self.queues_filter is not None and name not in self.queues_filter:
                continue
            node = store.read_meta(self.root, name).node
            if node == self.hostname or (node is None and not self.pinned_only):
                out.append(name)
        return out

    def _maybe_log_complete(self, name: str) -> None:
        with self._lock:
            if name in self._complete_logged:
                return
            self._complete_logged.add(name)
        self.master.log("QUEUE COMPLETE", name)

    def _deps_ok(self, meta: QueueMeta) -> bool:
        for dep in meta.depends_on:
            if not (store.queue_exists(self.root, dep) and store.queue_complete(self.root, dep)):
                return False
            failed = store.queue_status(self.root, dep)["failed"]
            if failed:
                strict = meta.strict_deps
                with self._lock:
                    warn_key = f"{meta.name}<-{dep}"
                    warn = warn_key not in self._dep_warned
                    self._dep_warned.add(warn_key)
                if warn:
                    self.master.log(
                        "WAIT",
                        f"dep {dep} completed with {failed} failed job(s) "
                        + (
                            f"— strict_deps blocks {meta.name} until they are requeued/fixed"
                            if strict
                            else "(treated as terminal)"
                        ),
                    )
                if strict:
                    return False
        return True

    def ready_queues(self) -> list[tuple[str, QueueMeta]]:
        """Ready = node-visible, not complete, deps satisfied — ordered (prio desc, ctime)."""
        ready: list[tuple[str, QueueMeta]] = []
        for name in self._node_queues():
            meta = store.read_meta(self.root, name)
            if store.queue_complete(self.root, name):
                self._maybe_log_complete(name)
                continue
            if not self._deps_ok(meta) or self._is_tripped(name):
                continue
            ready.append((name, meta))
        ready.sort(key=lambda nm: (-nm[1].priority, nm[1].created_utc))
        return ready

    def all_complete(self) -> bool:
        """True once every node-visible queue is complete (or there are none)."""
        names = self._node_queues()
        return all(store.queue_complete(self.root, n) for n in names)

    # ------------------- run one job -------------------

    def _effective_mem(self, meta: QueueMeta, job: Job) -> int:
        if job.mem_mib is not None:
            return job.mem_mib
        d = meta.defaults.get("mem_mib")
        if d is not None:
            return int(d)
        return self.gpu.default_mem_mib()

    def _effective_slots(self, meta: QueueMeta, job: Job) -> int:
        """The job's weight in global slot-units (job field > queue default > 1)."""
        if job.slots is not None:
            return job.slots
        return int(meta.defaults.get("slots", 1))

    def _node_defaults(self, meta: QueueMeta) -> dict:
        """This host's entry of ``defaults.nodes`` (``{}`` when absent).

        An unpinned queue drained by nodes whose clones live at different paths keeps
        each node's code-pin ``cwd`` / env there; they override the queue-wide ones.
        """
        return dict((meta.defaults.get("nodes") or {}).get(self.hostname) or {})

    def _effective_cwd(self, meta: QueueMeta, job: Job) -> str:
        """Working directory to run the job in (job field > this node's default > queue
        default > this checkout).

        The fallback is the CLAIMING pool's checkout, so on a queue root shared by two users
        an unpinned job runs against whoever claims it — including their
        ``configs/paths/paths_local.yaml`` and therefore their ``output_root``. Set
        ``defaults.cwd`` (or a per-job ``cwd``) to bind jobs to the submitter's checkout.
        """
        if job.cwd is not None:
            return job.cwd
        for d in (self._node_defaults(meta).get("cwd"), meta.defaults.get("cwd")):
            if d is not None:
                return str(d)
        return str(REPO_ROOT)

    def _effective_cap(self, meta: QueueMeta) -> tuple[int | None, str | None]:
        """Queue-level stage ceiling: (cap_per_gpu, cap_group) from meta.defaults.

        ``cap_group`` defaults to the queue name so each capped queue gets its own ceiling;
        set the same ``cap_group`` on several queues to co-cap them (the old shared
        ``LOCK_PREFIX`` pattern).
        """
        cap = meta.defaults.get("cap_per_gpu")
        if cap is None:
            return None, None
        return int(cap), str(meta.defaults.get("cap_group") or meta.name)

    def _acquire_gpu(
        self,
        mem_mib: int,
        slots: int,
        cap_per_gpu: int | None,
        cap_group: str | None,
        job_key: str,
    ):
        """Block until a reservation is free or a stop is requested (returns None on stop).

        WAIT lines are rate-limited (first miss, then ~once a minute) and name the waiting
        job, so an unsatisfiable request (mem_mib/slots no GPU can ever meet) is visible in
        the master log instead of silently wedging a thread.
        """
        misses = 0
        while True:
            if self.halted():
                return None
            slot = self.gpu.acquire(
                mem_mib, slots=slots, cap_per_gpu=cap_per_gpu, cap_group=cap_group
            )
            if slot is not None:
                return slot
            misses += 1
            per_min = max(1, int(60 / max(self.gpu_wait_s, 0.001)))
            if misses == 1 or misses % per_min == 0:
                waited_min = int(misses * self.gpu_wait_s / 60)
                self.master.log(
                    "WAIT",
                    f"{job_key} needs {mem_mib} MiB free + {slots} slot-unit(s); "
                    f"~{waited_min}min so far"
                    + (
                        " — check mem_mib/slots against this node's gpu_policy"
                        if waited_min >= 10
                        else ""
                    ),
                )
            time.sleep(self.gpu_wait_s)

    def _run_job(
        self, name: str, meta: QueueMeta, job: Job, slot, attempt: int
    ) -> int | None:
        """Run one job to completion. Returns its rc, or ``None`` if a yield killed it.

        A yield-killed job is requeued to PENDING (claim removed, NO result recorded,
        attempt bumped) so it retries later — it is never recorded as failed.
        """
        store.update_owner_gpu(self.root, name, job.jobkey, slot.gpu)
        pid = os.getpid()
        stamp = utc_stamp()
        log_path = (
            store.queue_logs_dir(self.root, name)
            / f"{stamp}_{job.jobkey}.{self.hostname}.log"
        )
        store.mkdir_open(log_path.parent)
        start = now_iso()
        env = _drop_env(os.environ, self.cell_env_drop)
        env.update(self.gpu.env())
        for d in (meta.defaults, self._node_defaults(meta)):
            env.update({str(k): str(v) for k, v in (d.get("env") or {}).items()})
        env.update(job.env or {})
        env["CUDA_VISIBLE_DEVICES"] = str(slot.gpu)
        cwd = self._effective_cwd(meta, job)
        cmd = job.cmd
        if self.home_aliases:
            cwd = localize(cwd, self.home_aliases, self.home)
            cmd = localize(cmd, self.home_aliases, self.home)
            env = localize_env(env, self.home_aliases, self.home)
        venv_error = self._venv_env(env, cwd)
        with open(log_path, "w") as f:
            f.write(
                f"=== node={self.hostname} pid={pid} gpu={slot.gpu} "
                f"queue={name} job={job.key} start={start} ===\n"
            )
            f.flush()
            if venv_error:
                f.write(f"ERROR {venv_error}\n")
                f.flush()
                store.record_result(
                    self.root, name, job, rc=2, node=self.hostname, gpu=slot.gpu,
                    start_utc=start, end_utc=now_iso(), log=str(log_path),
                    attempt=attempt,
                )
                store.remove_claim(self.root, name, job.jobkey)
                return 2
            # start_new_session=True: bash -c and its children get their own process group
            # so the yield watchdog can kill the whole tree in one killpg.
            proc = subprocess.Popen(
                ["bash", "-c", cmd],
                stdout=f,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=cwd,
                start_new_session=True,
            )
            store.stamp_owner_cell(self.root, name, job.jobkey, proc.pid)
            handle = _RunHandle(
                proc=proc,
                queue=name,
                job=job,
                gpu=slot.gpu,
                log_path=str(log_path),
                start_ts=time.time(),
            )
            with self._running_lock:
                self._running.setdefault(slot.gpu, {})[job.jobkey] = handle
            if self._term.is_set():  # preempt_all ran before this cell was registered
                handle.preempted = True
                _kill_group(proc, grace_s=PREEMPT_GRACE_S, poll_s=0.1)
            try:
                rc = proc.wait()
            finally:
                with self._running_lock:
                    self._running.get(slot.gpu, {}).pop(job.jobkey, None)
        if handle.killed:  # yielded the card: requeue, don't record a result
            store.remove_claim(self.root, name, job.jobkey)
            store.bump_attempt(self.root, name, job.jobkey)
            return None
        # Slurm signals cells and pool together; a cell that died with the pool's
        # SIGTERM is preempted, not failed.
        if handle.preempted or (
            rc != 0 and self.slurm and self._term.wait(PREEMPT_GRACE_S)
        ):
            store.remove_claim(self.root, name, job.jobkey)
            self.master.log("REQUEUE", f"{name} {job.key} (preempted; attempt not charged)")
            return None
        store.record_result(
            self.root,
            name,
            job,
            rc=rc,
            node=self.hostname,
            gpu=slot.gpu,
            start_utc=start,
            end_utc=now_iso(),
            log=str(log_path),
            attempt=attempt,
        )
        store.remove_claim(self.root, name, job.jobkey)
        return rc

    def _venv_env(self, env: dict[str, str], cwd: str) -> str:
        """Point ``uv run`` in the cell at the pool's environment; return an error or "".

        Elastic pools started by a scheduler run from that scheduler's environment
        (LabKit builds one per ``uv.lock``). A cell may use it only when its own code
        pin has the same ``uv.lock``; otherwise the cell would silently run other
        package versions, so it fails instead.
        """
        if self.venv is None:
            return ""
        lock = Path(cwd) / "uv.lock"
        try:
            digest = hashlib.sha256(lock.read_bytes()).hexdigest()
        except OSError:
            return f"cell cwd {cwd} has no readable uv.lock; cannot verify its environment"
        if self.venv_lock_sha256 and digest != self.venv_lock_sha256:
            return (
                f"uv.lock of the cell's pin ({cwd}, sha256 {digest[:12]}) differs from "
                f"the pool's environment ({self.venv_lock_sha256[:12]}); start pools "
                "from a commit with the same uv.lock"
            )
        env["UV_PROJECT_ENVIRONMENT"] = str(self.venv)
        env["UV_NO_SYNC"] = "1"
        return ""

    def yield_kill_gpu(self, gpu: int, spec: "yielding.DrainSpec | None" = None) -> None:
        """Yield ``gpu`` (called by the watchdog); kill our jobs there, or spare near-done ones.

        Only handles whose process is still alive (``poll() is None``) are considered: a job
        that already exited naturally (but whose handle is not yet popped — ``_run_job`` pops
        only after ``wait()`` returns) is left alone so its real rc is recorded normally
        instead of being discarded and requeued as if we killed it.

        ``spec is None`` (``yield_action == "kill"``) kills EVERY live job on the card — the
        historical behavior, unchanged. With a :class:`~yielding.DrainSpec`
        (``drain_if_near_done``) each live job is evaluated: a job estimated ``>= threshold``
        done is SPARED (runs to completion, records its real rc), one below threshold is killed
        and requeued exactly as before, and any spared job that has held the card past
        ``max_s`` since the yield began is killed with a reason suffix. The GPU stays marked
        yielded (that is the watchdog's marker), so no new work lands here either way.
        """
        to_kill: list[tuple[_RunHandle, str | None]] = []
        to_drain: list[tuple[_RunHandle, int]] = []
        median_cache: dict[str, float | None] = {}
        with self._running_lock:
            handles = [
                h for h in self._running.get(gpu, {}).values() if h.proc.poll() is None
            ]
            for h in handles:
                if spec is None:
                    h.killed = True
                    to_kill.append((h, None))
                    continue
                if h.queue not in median_cache:
                    median_cache[h.queue] = yielding.median_duration_s(
                        store.load_results(self.root, h.queue)
                    )
                verb, pct, reason = self._drain_decision(h, spec, median_cache[h.queue])
                if verb == "kill":
                    h.killed = True
                    to_kill.append((h, reason))
                elif not h.drained:  # spare, and log DRAIN exactly once
                    h.drained = True
                    to_drain.append((h, pct))
        for h, reason in to_kill:
            suffix = f" ({reason})" if reason else ""
            self.master.log("KILL", f"{h.queue} {h.job.key} gpu={gpu}{suffix}")
            _kill_group(h.proc)
        for h, pct in to_drain:
            self.master.log("DRAIN", f"{h.queue} {h.job.key} gpu={gpu} pct={pct} (finishing)")

    def _drain_decision(
        self, handle: _RunHandle, spec: "yielding.DrainSpec", median_s: float | None
    ) -> tuple[str, int | None, str | None]:
        """Decide a live job's fate under ``drain_if_near_done`` -> (verb, pct, reason).

        The safety cap wins first (a spared job may not keep a promised-away card forever);
        otherwise progress drives it (>= threshold spares, below kills). See
        :func:`yielding.estimate_progress` for the log-regex -> median -> 0.0 priority chain.
        """
        if spec.now - spec.yield_started_ts >= spec.max_s:
            return "kill", None, "drain cap expired"
        progress = yielding.estimate_progress(
            log_path=handle.log_path or None,
            progress_regex=spec.progress_regex,
            elapsed_s=spec.now - handle.start_ts,
            median_s=median_s,
        )
        pct = int(round(progress * 100))
        if progress >= spec.threshold:
            return "spare", pct, None
        return "kill", None, None

    # ------------------- thread loop -------------------

    @contextlib.contextmanager
    def _scan_guard(self, name: str) -> Iterator[None]:
        """Contain IO faults while scanning ``name`` so they cannot kill this thread.

        A scan that raises leaves behind no result and no failure, so the supervisor
        respawns the thread into the identical fault: uncontained, one unreadable queue
        silently wedges the whole pool instead of only itself.
        """
        try:
            yield
        except OSError:
            logger.exception("scanning queue {} failed; skipping this pass", name)
            self.master.log("SCANERR", f"{name} scan failed (see log)")

    def loop(self, tid: int) -> None:
        while True:
            if store.stop_path(self.root, self.hostname).exists():
                self.master.log("WAIT", f"stop file present; worker {tid} exiting")
                return
            if self.halted():
                return
            ready = self.ready_queues()
            for name, _ in ready:
                with self._scan_guard(name):
                    for jk in store.steal_stale(self.root, name, self.hostname):
                        self.master.log("STEAL", f"{name} {jk}")
                    if self.steal_host is not None:
                        for jk in store.steal_stale_host(self.root, name, self.steal_host):
                            self.master.log("SWEEP", f"{name} {jk}")
            claim = None
            for name, meta in ready:
                job = None
                with self._scan_guard(name):
                    job = store.claim_next(self.root, name, self.hostname, os.getpid())
                if job is not None:
                    claim = (name, meta, job)
                    break
            if claim is None:
                if self.all_complete():
                    return
                self._closed.wait(self.poll_s)
                continue
            name, meta, job = claim
            self._add_busy(1)
            self.master.log("CLAIM", f"{name} {job.key}")
            cap, group = self._effective_cap(meta)
            slot = self._acquire_gpu(
                self._effective_mem(meta, job),
                self._effective_slots(meta, job),
                cap,
                group,
                job.key,
            )
            if slot is not None and self.halted():  # closed while acquiring: don't start
                slot.release()
                slot = None
            if slot is None:  # stop requested while waiting -> let a peer take it
                store.remove_claim(self.root, name, job.jobkey)
                self._add_busy(-1)
                return
            self.master.log("START", f"{name} {job.key} gpu={slot.gpu}")
            with self._lock:
                self.cells_started += 1
            attempt = store.read_attempt(self.root, name, job.jobkey)
            try:
                rc = self._run_job(name, meta, job, slot, attempt)
                if rc is None:  # yield-killed: KILL already logged, job requeued to pending
                    pass  # not a job failure — must not count toward the trip streak
                else:
                    self.master.log("END", f"{name} {job.key} rc={rc}")
                    self._record_outcome(name, rc)
            except Exception:  # noqa: BLE001 — log-and-continue; never abort the pool
                logger.exception("job {} in queue {} crashed the runner", job.key, name)
                store.remove_claim(self.root, name, job.jobkey)
                self._record_outcome(name, 1)
            finally:
                slot.release()
                self._add_busy(-1)
            if store.queue_complete(self.root, name):
                self._maybe_log_complete(name)


@dataclass(frozen=True)
class ElasticRun:
    """Limits of a pool running inside one scheduler job (Slurm or LabKit).

    Attributes:
        claim_until: Epoch after which the pool claims nothing new (``math.inf``:
            no limit).
        idle_exit_s: Close after this long without a job.
        pinned_only: Claim only from queues pinned to this pool's hostname (carrier).
        pause_file: Close (drain) once this file exists (the campaign's ``PAUSED``).
        cell_env_drop: Environment names removed before a cell starts; a name
            ending in ``*`` is a prefix (``LAB_*``).
        venv: The pool's Python environment, used by cells whose pin has the same
            ``uv.lock`` (``UV_PROJECT_ENVIRONMENT``); None leaves cells alone.
        venv_lock_sha256: sha256 of the ``uv.lock`` that built ``venv``.
        steal_host: Release dead claims of other pool identities on this host
            (``store.steal_stale_host``); None disables.
        watch_parent: Preempt the cells if this process's parent (the scheduler's
            runner) goes away.
    """

    claim_until: float
    idle_exit_s: float
    pinned_only: bool = False
    pause_file: Path | None = None
    cell_env_drop: tuple[str, ...] = field(default_factory=tuple)
    venv: Path | None = None
    venv_lock_sha256: str | None = None
    steal_host: str | None = None
    watch_parent: bool = False


# Historical name: Slurm pools were the first elastic pools.
SlurmRun = ElasticRun


def _drop_env(env, names: tuple[str, ...]) -> dict[str, str]:
    """A copy of ``env`` without ``names`` (``X*`` drops every name starting with X)."""
    exact = {n for n in names if not n.endswith("*")}
    prefixes = tuple(n[:-1] for n in names if n.endswith("*"))
    return {
        k: v for k, v in env.items()
        if k not in exact and not (prefixes and k.startswith(prefixes))
    }


def _watch_parent(pool: "_Pool", master: "MasterLog", stop: threading.Event) -> None:
    """Preempt the pool's cells once the parent process changes (the runner died)."""
    parent = os.getppid()
    while not stop.wait(2.0):
        if os.getppid() != parent:
            master.log("SIGNAL", f"parent {parent} gone")
            pool.preempt_all()
            return


@dataclass(frozen=True)
class PoolOutcome:
    """How a pool ended.

    Attributes:
        reason: The close reason (Slurm mode), ``stopped`` (stop file) or ``complete``.
        cells_started: Cells this pool started.
    """

    reason: str
    cells_started: int


def run_pool(
    root: Path,
    *,
    workers: int = 1,
    queues: list[str] | None = None,
    gpu: GpuManager | None = None,
    hostname: str | None = None,
    poll_s: float = 20.0,
    gpu_wait_s: float = 5.0,
    lock_prefix: str | None = None,
    fail_streak_limit: int = DEFAULT_FAIL_STREAK_LIMIT,
    slurm: ElasticRun | None = None,
    elastic: ElasticRun | None = None,
) -> PoolOutcome:
    """Run the foreground worker pool until every ready queue is complete (or stopped).

    Args:
        lock_prefix: Optional override for GPU slot flock paths (default
            ``SL_JOBQ_LOCK_PREFIX``, else ``/tmp/subliminal_jobq_<user>``).
        fail_streak_limit: Consecutive failures that trip a queue; the pool then
            skips it until a requeue grows its pending count.
        slurm: Elastic-mode limits (historical name, kept for callers).
        elastic: Elastic-mode limits (a pool inside a Slurm or LabKit job); the pool
            then also closes at ``claim_until`` or when idle or paused, and
            SIGTERM/SIGINT preempt its cells (claims back to pending, attempts not
            charged). None keeps the classic behaviour.

    Returns:
        How the pool ended.

    Raises:
        FileNotFoundError: No ``gpu_policy.<hostname>.json`` under `root` (checked before
            any claim when the pool builds its own :class:`GpuManager`).
        SharedLockNamespaceError: `lock_prefix` is inside another node's shared lock
            namespace (see :func:`~subliminal_learning.jobqueue.gpu.check_lock_namespace`).
    """
    # World-writable outputs, unconditionally. The stash under
    # /mnt/ssd-2/soar-subliminal/angela is shared by BOTH nodes, where angela has
    # different uids/gids (1002 on -0, 1001 on -1). A default umask of 002 would
    # birth job outputs as 664/775 — not writable by the *other* node (it is neither
    # owner nor in the matching group), so the tree slowly drifts un-shareable. umask
    # 0 makes every file this pool's subprocesses create 666/777 -> always cross-node
    # writable, independent of how the worker was launched. See fix_perms_worldrw.sh
    # for the one-time backfill of files created before this landed.
    os.umask(0)
    slurm = elastic if elastic is not None else slurm
    root = Path(root)
    hostname = hostname or store.this_host()
    if gpu is None:
        load_policy(root, hostname)
        gpu = GpuManager(root, hostname, lock_prefix=lock_prefix)
    try:
        home_aliases = tuple(load_policy(root, hostname).home_aliases)
    except FileNotFoundError:
        home_aliases = ()
    _acquire_pid_file(root, hostname)
    master = MasterLog(root / "logs" / f"{utc_stamp()}_worker.{hostname}.log")
    pool = _Pool(
        root,
        hostname,
        gpu,
        master,
        queues_filter=set(queues) if queues else None,
        poll_s=poll_s,
        gpu_wait_s=gpu_wait_s,
        fail_streak_limit=fail_streak_limit,
        slurm=slurm is not None,
        pinned_only=slurm is not None and slurm.pinned_only,
        pause_file=slurm.pause_file if slurm is not None else None,
        cell_env_drop=slurm.cell_env_drop if slurm is not None else (),
        venv=slurm.venv if slurm is not None else None,
        venv_lock_sha256=slurm.venv_lock_sha256 if slurm is not None else None,
        steal_host=slurm.steal_host if slurm is not None else None,
        home_aliases=home_aliases,
    )
    if slurm is not None:

        def _on_signal(signum: int, _frame) -> None:
            master.log("SIGNAL", signal.Signals(signum).name)
            pool.preempt_all()

        signal.signal(signal.SIGTERM, _on_signal)
        signal.signal(signal.SIGINT, _on_signal)
    parent_stop = threading.Event()
    if slurm is not None and slurm.watch_parent:
        threading.Thread(
            target=_watch_parent, args=(pool, master, parent_stop),
            name="jobq-parent-watch", daemon=True,
        ).start()
    # Opt-in GPU yielding: ALWAYS start the watchdog when this node has a policy file, and
    # let poll_once no-op while yield_to_foreign is false. This makes the switch hot-ENABLE:
    # flip the flag in the policy JSON on a running pool and yielding begins within one
    # yield_poll_s — no restart (a restart here would kill+requeue every running job, exactly
    # the pain this feature manages). A missing policy (e.g. tests with a fake GpuManager)
    # means no thread; if one exists, poll_once returns harmlessly on FileNotFoundError.
    stop_event = threading.Event()
    watch_thread: threading.Thread | None = None
    try:
        load_policy(root, hostname)
        have_policy = True
    except FileNotFoundError:
        have_policy = False
    if have_policy:
        watchdog = yielding.YieldWatchdog(
            root,
            hostname,
            load_policy=lambda: load_policy(root, hostname),
            master=master,
            on_yield=pool.yield_kill_gpu,
        )
        watch_thread = threading.Thread(
            target=watchdog.run, args=(stop_event,), name="jobq-yield-watchdog", daemon=True
        )
        watch_thread.start()
    pool.halted()  # a pool that starts while PAUSED closes before any thread claims
    n_workers = max(1, workers)
    threads: dict[int, threading.Thread] = {}
    for i in range(n_workers):
        threads[i] = _spawn_worker(pool, i)
    while threads:
        if pool.closed:
            for t in list(threads.values()):
                t.join(timeout=0.5)
        else:
            pool.wait_closed(poll_s)
        for i, t in list(threads.items()):
            if not t.is_alive():
                del threads[i]
        if slurm is not None and not pool.closed:
            if slurm.pause_file is not None and slurm.pause_file.exists():
                pool.close("paused")
            elif time.time() >= slurm.claim_until:
                pool.close("claim window over")
            elif pool.idle_s() >= slurm.idle_exit_s:
                pool.close("idle")
        if (
            store.stop_path(root, hostname).exists()
            or pool.closed
            or pool.all_complete()
        ):
            continue
        for i in range(n_workers):
            if i in threads:
                continue
            threads[i] = _spawn_worker(pool, i)
            master.log(
                "RESPAWN",
                f"worker {i} had exited while queues were still incomplete "
                f"({len(threads)}/{n_workers} threads live)",
            )
    parent_stop.set()
    stop_event.set()  # let the daemon watchdog exit promptly (it also dies at process end)
    if watch_thread is not None:
        watch_thread.join(timeout=5.0)
    if pool.closed:
        reason = pool.close_reason
        master.log("EXIT", reason)
    elif store.stop_path(root, hostname).exists():
        reason = "stopped"
        master.log("EXIT", reason)
    else:
        reason = "complete"
        master.log("ALL QUEUES COMPLETE")
    store.worker_pid_path(root, hostname).unlink(missing_ok=True)
    return PoolOutcome(reason, pool.cells_started)
