"""Backend-neutral parts of elastic pools: allocation, state files, demand, claims.

An *elastic* pool is a ``jobq`` worker pool that a scheduler starts inside one of
its jobs (a Slurm job: ``jobqueue/slurm.py``; a LabKit job: ``jobqueue/labkit.py``).
The scheduler hands it GPUs; the pool packs cells onto them exactly as a tmux pool
does. Each backend keeps its per-campaign state under ``<root>/<backend>/<campaign>/``:
``supervisor.json``, ``pools/<identity>.json`` and ``PAUSED``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path

from subliminal_learning.jobqueue import store
from subliminal_learning.jobqueue.gpu import policy_path
from subliminal_learning.utils.io import atomic_write_json


def allocated_gpus(env: Mapping[str, str]) -> list[int]:
    """Physical (nvidia-smi) indices of the GPUs the scheduler gave this job.

    Raises:
        RuntimeError: ``CUDA_VISIBLE_DEVICES`` is not a list of indices or
            ``CUDA_DEVICE_ORDER`` is not ``PCI_BUS_ID`` (indices would not match
            ``nvidia-smi``).
    """
    cvd = env.get("CUDA_VISIBLE_DEVICES", "")
    parts = [p.strip() for p in cvd.split(",") if p.strip()]
    if env.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or not parts or not all(
        p.isdecimal() for p in parts
    ):
        raise RuntimeError(
            "an elastic pool needs physical GPU indices (Slurm: `lab ... --gpu-ids "
            "indices`; LabKit: its runner); got "
            f"CUDA_VISIBLE_DEVICES={cvd!r} CUDA_DEVICE_ORDER={env.get('CUDA_DEVICE_ORDER')!r}"
        )
    return [int(p) for p in parts]


def write_allocation_policy(root: Path, node: str, template: Path, gpus: list[int]) -> Path:
    """Write ``gpu_policy.<node>.json`` = template with this allocation's ``gpus``."""
    body = json.loads(Path(template).read_text())
    body["gpus"] = list(gpus)
    body["yield_to_foreign"] = False
    path = policy_path(root, node)
    atomic_write_json(path, body)
    return path


def iso(epoch: float) -> str:
    """UTC ISO-8601 time of ``epoch``."""
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


# --------------------------- state files ---------------------------


def state_dir(root: Path, backend: str, name: str) -> Path:
    """``<root>/<backend>/<campaign>``: one campaign's supervisor and pool state."""
    return Path(root) / backend / name


def pool_record_path(root: Path, backend: str, name: str, node: str) -> Path:
    return state_dir(root, backend, name) / "pools" / f"{node}.json"


def paused_path(root: Path, backend: str, name: str) -> Path:
    return state_dir(root, backend, name) / "PAUSED"


def read_json(path: Path) -> dict | None:
    """Parsed JSON object at ``path``, or None if missing or unreadable."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def write_pool_record(root: Path, backend: str, name: str, node: str, **fields) -> Path:
    """Create or update a pool's record (fields merge into the existing JSON)."""
    path = pool_record_path(root, backend, name, node)
    body = read_json(path) or {}
    body.update(fields)
    store.mkdir_open(path.parent)
    atomic_write_json(path, body)
    return path


def pool_records(root: Path, backend: str, name: str) -> dict[str, dict]:
    """Every pool record of this campaign, keyed by node identity."""
    pdir = state_dir(root, backend, name) / "pools"
    if not pdir.exists():
        return {}
    out = {}
    for p in sorted(pdir.glob("*.json")):
        body = read_json(p)
        if body is not None:
            out[p.stem] = body
    return out


# --------------------------- claims / demand ---------------------------


def release_node_claims(
    root: Path, node: str, queues: Iterable[str] | None = None
) -> list[tuple[str, str]]:
    """Return ``node``'s open claims to pending without charging an attempt.

    Only for a node identity whose every process is known dead (a finished Slurm
    job, or an explicit identity at its single carrier's start).
    """
    released = []
    for q in queues if queues is not None else store.list_queues(root):
        for jk, owner in store.claim_owners(root, q):
            if owner.get("node") == node:
                store.remove_claim(root, q, jk)
                released.append((q, jk))
    return released


def visible_queues(root: Path, queues: Iterable[str] | None) -> list[str]:
    """Queues under ``root``, restricted to ``queues`` when given."""
    allowed = None if queues is None else set(queues)
    return [n for n in store.list_queues(root) if allowed is None or n in allowed]


def deps_satisfied(root: Path, meta: store.QueueMeta) -> bool:
    """Whether every dependency of ``meta`` is complete (and clean if strict)."""
    for dep in meta.depends_on:
        if not (store.queue_exists(root, dep) and store.queue_complete(root, dep)):
            return False
        if meta.strict_deps and store.queue_status(root, dep)["failed"]:
            return False
    return True


def demand(root: Path, queues: Iterable[str] | None) -> tuple[int, dict[str, int]]:
    """Pending work: ``(unpinned pending jobs, {pinned node: pending + open claims})``.

    A pinned node whose stop file exists is left out (its carrier would exit at once).
    """
    unpinned = 0
    pinned: dict[str, int] = {}
    for q in visible_queues(root, queues):
        meta = store.read_meta(root, q)
        if meta.node is not None and store.stop_path(root, meta.node).exists():
            continue
        st = store.queue_status(root, q)
        if meta.node is not None:
            if st["pending"] or st["running"]:
                pinned[meta.node] = pinned.get(meta.node, 0) + st["pending"] + st["running"]
            continue
        if st["pending"] and deps_satisfied(root, meta):
            unpinned += st["pending"]
    return unpinned, pinned


def stopped_pinned_nodes(root: Path, queues: Iterable[str] | None) -> list[str]:
    """Pinned nodes of the visible queues whose stop file exists (no carrier for them)."""
    nodes = {store.read_meta(root, q).node for q in visible_queues(root, queues)}
    return sorted(n for n in nodes if n is not None and store.stop_path(root, n).exists())
