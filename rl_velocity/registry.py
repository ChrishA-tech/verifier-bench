"""Run registry: one JSON line per run, config hash and result path."""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path


def append_run(registry_path: Path, config_hash: str, seed: int,
               result_path: str, summary: dict) -> dict:
    entry = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_hash": config_hash,
        "seed": seed,
        "data_version": "verifiable-arithmetic-v1",
        "hardware": f"{platform.machine()} {platform.system()} python {platform.python_version()}",
        "result_path": result_path,
        "summary": summary,
    }
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    with registry_path.open("a") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry
