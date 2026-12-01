"""The pilot's request files, read from ``main`` at commit ``58d9674``.

Gate C1 removed the pilot manifest and its configs from this branch (G2 v3
protocol section 14). The transport and codec-screen analyses still need the pilot's
short-task requests and split, so they read them from the commit:

- the split, found among the commit's ``configs/evaluation/`` files by its
  SHA-256, through ``git show``;
- the manifest it names, through ``git show`` too, written under
  ``data/cache/pilot/`` (two levels below ``data/``, like the original, so
  its relative image paths still reach ``data/raw/``) and verified against
  the split's SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import posixpath
import subprocess
from pathlib import Path
from typing import Any

from adaptive_vlm.data.manifest import FrozenManifest, load_frozen_manifest

ROOT = Path(__file__).resolve().parents[2]
PILOT_COMMIT = "58d9674"
PILOT_SPLIT_DIR = "configs/evaluation"
PILOT_SPLIT_SHA256 = "9133a9d3011d4c92d377abd30b29265ee1179cd03d157f1bcc7f81be64143dd1"
CACHE = ROOT / "data/cache/pilot"


def git_show(path: str, commit: str = PILOT_COMMIT) -> bytes:
    return subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{commit}:{path}"],
        check=True,
        capture_output=True,
    ).stdout


def _pilot_split_path() -> str:
    names = subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "ls-tree",
            "--name-only",
            PILOT_COMMIT + ":" + PILOT_SPLIT_DIR,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    for name in names:
        path = f"{PILOT_SPLIT_DIR}/{name}"
        if hashlib.sha256(git_show(path)).hexdigest() == PILOT_SPLIT_SHA256:
            return path
    raise RuntimeError(f"no pilot split with the pinned hash at {PILOT_COMMIT}")


def pilot_split() -> dict[str, Any]:
    value: dict[str, Any] = json.loads(git_show(_pilot_split_path()))
    return value


def pilot_manifest() -> FrozenManifest:
    """The pilot's short-task manifest, verified against its split."""

    split = pilot_split()
    name = posixpath.normpath(
        posixpath.join(PILOT_SPLIT_DIR, split["dataset_manifest_path"])
    )
    data = git_show(name)
    if hashlib.sha256(data).hexdigest() != split["dataset_manifest_sha256"]:
        raise RuntimeError("the pilot manifest differs from its split's hash")
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "short.jsonl"
    if not path.exists() or path.read_bytes() != data:
        path.write_bytes(data)
    return load_frozen_manifest(path, expected_revision=split["dataset_revision"])
