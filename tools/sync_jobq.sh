#!/usr/bin/env bash
# Vendor this repo's job queue (jobq) into a sibling repo that carries its own copy
# (subliminal_learning_ddpm), byte-identical up to the package rename, and write
# src/<pkg>/jobqueue/VENDORED.json, which that repo's unit test checks.
#
# Usage: tools/sync_jobq.sh <dest_repo> [dest_package]   (default package: subliminal_learning_ddpm)
#
# Edit jobq here, commit, then run this; never edit the vendored copy directly.
set -euo pipefail

SRC="$(cd "$(dirname "$0")/.." && pwd)"
DST="$(cd "${1:?usage: tools/sync_jobq.sh <dest_repo> [dest_package]}" && pwd)"
PKG="${2:-subliminal_learning_ddpm}"

FILES=(
  src/subliminal_learning/jobqueue/__init__.py
  src/subliminal_learning/jobqueue/elastic.py
  src/subliminal_learning/jobqueue/gpu.py
  src/subliminal_learning/jobqueue/labkit.py
  src/subliminal_learning/jobqueue/model.py
  src/subliminal_learning/jobqueue/paths.py
  src/subliminal_learning/jobqueue/preempt.py
  src/subliminal_learning/jobqueue/slurm.py
  src/subliminal_learning/jobqueue/store.py
  src/subliminal_learning/jobqueue/worker.py
  src/subliminal_learning/jobqueue/yielding.py
  src/subliminal_learning/utils/code_pin_io.py
  scripts/jobq.py
  scripts/jobq_pool_loop.sh
  scripts/jobq_labkit_pool.py
  tests/unit/test_jobq_labkit.py
  tests/unit/test_jobq_slurm.py
)

if [ -n "$(git -C "$SRC" status --porcelain -- "${FILES[@]}")" ]; then
  echo "refusing: jobq files have uncommitted changes in $SRC (commit first)" >&2
  exit 1
fi
SHA="$(git -C "$SRC" rev-parse HEAD)"

python3 - "$SRC" "$DST" "$PKG" "$SHA" "${FILES[@]}" <<'PY'
import hashlib
import json
import re
import sys
from pathlib import Path

src, dst, pkg, sha, *files = sys.argv[1:]
rename = re.compile(r"\bsubliminal_learning\b")
manifest = {}
for rel in files:
    out_rel = rel.replace("src/subliminal_learning/", f"src/{pkg}/", 1)
    text = rename.sub(pkg, (Path(src) / rel).read_text())
    out = Path(dst) / out_rel
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    out.chmod((Path(src) / rel).stat().st_mode & 0o777)
    manifest[out_rel] = hashlib.sha256(text.encode()).hexdigest()
body = {
    "source_repo": "EleutherAI_subliminal_learning",
    "source_sha": sha,
    "package_rename": ["subliminal_learning", pkg],
    "files": manifest,
}
path = Path(dst) / "src" / pkg / "jobqueue" / "VENDORED.json"
path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n")
print(f"vendored {len(manifest)} files from {sha[:12]} into {dst} ({path})")
PY
