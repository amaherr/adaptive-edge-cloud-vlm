"""Run the frozen derive_g2v2_tables.py with the campaign's /app/ paths mapped.

The campaign stored container paths: the grid in the campaign plan and the
dataset manifest in the run plans, both under /app (the image's checkout).
This wrapper maps them onto ``freeze-src``, an extract of ``git archive
g2v3-freeze`` next to it, and runs the unchanged derivation script with it.
Nothing in the extract is modified, so the reference verifier's source hashes
hold. Run from ``freeze-src`` with ``PYTHONPATH=freeze-src/src``.
"""

import runpy
import sys
from pathlib import Path
from typing import Any

import adaptive_vlm.benchmark.profile as profile
import adaptive_vlm.prediction.common.campaign_data as campaign_data

FREEZE = Path(__file__).resolve().parent / "freeze-src"


def mapped(path: Any) -> Path:
    value = Path(path)
    if value.is_absolute() and value.parts[:2] == ("/", "app"):
        return FREEZE.joinpath(*value.parts[2:])
    return value


_load_grid = campaign_data.load_grid
_load_manifest = profile.load_frozen_manifest


def load_grid(path: Any, **kwargs: Any) -> Any:
    return _load_grid(mapped(path), **kwargs)


def load_frozen_manifest(path: Any, **kwargs: Any) -> Any:
    return _load_manifest(mapped(path), **kwargs)


campaign_data.load_grid = load_grid  # type: ignore[assignment]
profile.load_frozen_manifest = load_frozen_manifest  # type: ignore[assignment]
sys.argv = [str(FREEZE / "scripts/campaign/derive_g2v2_tables.py"), *sys.argv[1:]]
runpy.run_path(sys.argv[0], run_name="__main__")
