"""Gate X1 of the G2 v3 protocol (section 14): no trace of the earlier testbed.

Every tracked file is searched for the pattern below. A match is allowed only
under the protocol's list: this test and the protocol itself; VQA content in
JSON and JSONL files (questions and answers are about the images); ``2070``
inside a longer number or digest; and, until gate C1, the pilot manifest's
path stem and revision.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATTERN = re.compile(r"physical|RTX 3050|2070|laptop|WDDM|WSL", re.IGNORECASE)
EXEMPT_FILES = frozenset(
    {"docs/protocols/g2-v3-protocol.md", "tests/test_repository_terms.py"}
)
CONTENT_KEYS = frozenset(
    {
        "question",
        "prompt",
        "references",
        "answer",
        "answers",
        "multiple_choice_answer",
        "output_text",
        "text",
    }
)
# Allowed until gate C1, which removes the pilot manifest (protocol section 14).
PILOT_TOKENS = ("physical_vqa_v2", "vqa-v2-val2014-physical-v2")
_NUMBER_NEIGHBOUR = re.compile(r"[0-9A-Za-z.]")
_WALKED = ("README.md", "pyproject.toml", "src", "tests", "scripts", "configs")
_WALKED += ("docs", "data", "container", "infra", "requirements", ".github")
_SKIPPED_DIRS = frozenset({"__pycache__", ".mypy_cache", ".pytest_cache"})


def tracked_files(root: Path = ROOT) -> list[str]:
    """``git ls-files``; without a checkout, the source folders on disk."""

    if (root / ".git").exists() and shutil.which("git"):
        output = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            check=True,
            capture_output=True,
        ).stdout
        return [name for name in output.decode().split("\0") if name]
    files = []
    for top in _WALKED:
        path = root / top
        if path.is_file():
            files.append(top)
        for directory, subdirectories, names in os.walk(path):
            subdirectories[:] = [d for d in subdirectories if d not in _SKIPPED_DIRS]
            for name in names:
                files.append(Path(directory, name).relative_to(root).as_posix())
    return files


def _allowed(text: str, match: re.Match[str]) -> bool:
    start, end = match.span()
    if match.group().lower() == "2070":
        before = text[start - 1 : start]
        after = text[end : end + 1]
        if _NUMBER_NEIGHBOUR.fullmatch(before) or _NUMBER_NEIGHBOUR.fullmatch(after):
            return True
    for token in PILOT_TOKENS:
        for found in re.finditer(re.escape(token), text):
            if found.start() <= start and end <= found.end():
                return True
    return False


def violations_in_text(text: str) -> list[str]:
    return [
        text[max(0, m.start() - 30) : m.end() + 30].replace("\n", " ")
        for m in PATTERN.finditer(text)
        if not _allowed(text, m)
    ]


def _strings(value: Any) -> Iterator[str]:
    """Keys and string values, skipping the subtrees of VQA content keys."""

    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            if key not in CONTENT_KEYS:
                yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str):
        yield value


def violations_in_file(name: str, data: bytes) -> list[str]:
    text = data.decode("utf-8", errors="replace")
    if not PATTERN.search(text):
        return []
    if name.endswith((".json", ".jsonl")):
        try:
            documents = (
                [json.loads(line) for line in text.splitlines() if line.strip()]
                if name.endswith(".jsonl")
                else [json.loads(text)]
            )
        except json.JSONDecodeError:
            pass
        else:
            return [
                found
                for document in documents
                for string in _strings(document)
                for found in violations_in_text(string)
            ]
    return violations_in_text(text)


def test_no_trace_of_the_earlier_testbed() -> None:
    files = tracked_files()
    assert "pyproject.toml" in files
    found = {
        name: hits
        for name in files
        if name not in EXEMPT_FILES and (ROOT / name).is_file()
        if (hits := violations_in_file(name, (ROOT / name).read_bytes()))
    }
    assert not found, json.dumps(found, indent=1)


@pytest.mark.parametrize(
    ("name", "content", "expected"),
    [
        ("a.md", "Runs on the laptop.", 1),
        ("a.py", "# WSL keeps NVML busy", 1),
        ("a.md", "an RTX 2070 SUPER", 1),
        ("a.md", "sha 9a2070bc and 12070.5 ms", 0),
        ("a.json", '{"question": "Where are the laptops?", "x": 2070}', 0),
        ("a.json", '{"host": "laptop-edge"}', 1),
        ("a.jsonl", '{"references": ["laptop"]}\n{"note": "WDDM"}\n', 1),
        ("a.json", '{"path": "data/manifests/physical_vqa_v2/x.jsonl"}', 0),
        ("a.json", '{"mode": "physical"}', 1),
        ("a.json", "not json, mentions a laptop", 1),
    ],
)
def test_allow_list_rules(name: str, content: str, expected: int) -> None:
    assert len(violations_in_file(name, content.encode())) == expected


def test_walk_without_a_checkout(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "src" / "pkg" / "__pycache__").mkdir(parents=True)
    (tmp_path / "src" / "pkg" / "a.py").write_text("")
    (tmp_path / "src" / "pkg" / "__pycache__" / "a.pyc").write_text("")
    assert sorted(tracked_files(tmp_path)) == ["pyproject.toml", "src/pkg/a.py"]
