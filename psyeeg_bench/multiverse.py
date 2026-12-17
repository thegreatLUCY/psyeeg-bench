"""Frozen YAML multiverse expansion and SHA-256 specification hashing."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml


def load_spec(path_or_dict) -> dict:
    """Load a YAML/JSON spec from path (or return dict)."""
    if isinstance(path_or_dict, dict):
        return path_or_dict
    p = Path(path_or_dict)
    with open(p, "r", encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)
    if not isinstance(spec, dict):
        raise ValueError("spec must decode to a mapping")
    return spec


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def spec_sha256(spec_or_path) -> str:
    """Stable SHA-256 hex digest of a specification (independent of YAML formatting/key order)."""
    spec = load_spec(spec_or_path)
    return hashlib.sha256(canonical_json(spec).encode("utf-8")).hexdigest()


def freeze_spec(spec: dict, out_path, frozen_at_utc: str | None = None) -> str:
    """Write a frozen spec wrapper containing its SHA-256 and timestamp."""
    import time
    h = spec_sha256(spec)
    wrapper = {
        "frozen_at_utc": frozen_at_utc or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "spec_sha256": h,
        "spec": spec,
    }
    Path(out_path).write_text(yaml.safe_dump(wrapper, sort_keys=False), encoding="utf-8")
    return h


def expand_grid(spec_or_path) -> list[dict]:
    """Expand the frozen grid into a list of cell dicts (regime x normalization x featureset x model)."""
    spec = load_spec(spec_or_path)
    grid = spec.get("grid_definition", spec)
    regimes = grid.get("evaluation_regimes", {})
    norms = grid.get("normalizations", {})
    fsets = grid.get("feature_sets", {})
    models = grid.get("models", {})
    cells = []
    for regime in regimes:
        for norm in norms:
            for fset in fsets:
                for model in models:
                    cells.append({
                        "cell_id": f"{regime}|{norm}|{fset}|{model}",
                        "regime": regime,
                        "normalization": norm,
                        "feature_set": fset,
                        "model": model,
                    })
    return cells


def verify_spec_hash(spec_or_path, expected_sha256: str) -> bool:
    return spec_sha256(spec_or_path) == str(expected_sha256)


def run_multiverse(spec_or_path, cell_runner=None) -> dict:
    """Run all frozen grid cells with a user callback (or just return the expanded grid).

    ``cell_runner(cell)`` should return a JSON-serialisable dict of metrics. The result
    includes the SHA-256 spec hash so every reported multiverse is traceable to its freeze.
    """
    spec = load_spec(spec_or_path)
    h = spec_sha256(spec)
    cells = expand_grid(spec)
    if cell_runner is None:
        return {"spec_sha256": h, "n_cells": len(cells), "cells": cells}
    out_cells = []
    for cell in cells:
        res = cell_runner(cell)
        out_cells.append({**cell, "result": res})
    return {"spec_sha256": h, "n_cells": len(out_cells), "cells": out_cells}
