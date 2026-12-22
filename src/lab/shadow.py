"""Immutable shadow-prediction recorder for prospective out-of-sample tracking.

Predictions written for a forecast date are locked with a SHA-256 manifest so
they cannot be silently overwritten or retroactively edited before the target
horizon matures.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SHADOW_DIR = ROOT / "artifacts" / "lab" / "shadow"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def record_shadow_predictions(
    run_name: str,
    forecast_date: str,
    predictions: pd.DataFrame,
    metadata: dict[str, Any] | None = None,
    shadow_dir: Path = SHADOW_DIR,
) -> Path:
    """Write predictions once with an exclusive SHA-256 manifest.

    Refuses to overwrite an existing ``(run_name, forecast_date)`` lock.
    """
    required_cols = {"date", "cik", "y_pred"}
    missing = required_cols - set(predictions.columns)
    if missing:
        raise ValueError(f"Shadow predictions missing required columns: {sorted(missing)}")

    slot_dir = shadow_dir / run_name / forecast_date
    manifest_path = slot_dir / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(
            f"Shadow prediction already locked at {manifest_path}. Overwrites are forbidden."
        )

    slot_dir.mkdir(parents=True, exist_ok=True)
    pred_path = slot_dir / "predictions.parquet"
    predictions.to_parquet(pred_path, index=False)

    manifest = {
        "run_name": run_name,
        "forecast_date": forecast_date,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": int(len(predictions)),
        "predictions_sha256": _sha256_file(pred_path),
        "metadata": metadata or {},
    }
    # Exclusive creation so concurrent calls cannot clobber each other
    with manifest_path.open("x", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    return manifest_path


def verify_shadow_lock(manifest_path: Path) -> bool:
    """Verify that the locked predictions parquet matches its recorded SHA-256."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pred_path = manifest_path.parent / "predictions.parquet"
    if not pred_path.exists():
        return False
    return _sha256_file(pred_path) == manifest["predictions_sha256"]


def list_shadow_locks(shadow_dir: Path = SHADOW_DIR) -> list[dict[str, Any]]:
    if not shadow_dir.exists():
        return []
    items: list[dict[str, Any]] = []
    for manifest_path in sorted(shadow_dir.rglob("manifest.json")):
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        data["integrity_ok"] = verify_shadow_lock(manifest_path)
        data["manifest_path"] = str(manifest_path)
        items.append(data)
    return items
