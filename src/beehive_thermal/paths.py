"""Portable repository path resolution and SHA-256 verification."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path


def _resolve_repo_root() -> Path:
    """Resolve repository root cleanly for both editable and non-editable installs."""
    env_root = os.environ.get("BEEHIVE_THERMAL_ROOT")
    if env_root:
        cand = Path(env_root).expanduser().resolve()
        if (cand / "data" / "SHA256SUMS.txt").exists():
            return cand

    pkg_root = Path(__file__).resolve().parents[2]
    if (pkg_root / "data" / "SHA256SUMS.txt").exists():
        return pkg_root

    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if (candidate / "data" / "SHA256SUMS.txt").exists():
            return candidate

    return pkg_root


REPO_ROOT: Path = _resolve_repo_root()
DATA_DIR: Path = REPO_ROOT / "data"
RAW_TELEMETRY_DIR: Path = DATA_DIR / "raw_telemetry"
SHA256SUMS_PATH: Path = DATA_DIR / "SHA256SUMS.txt"
DATASET_MANIFEST_PATH: Path = DATA_DIR / "dataset_manifest.json"

FIRMWARE_DIR: Path = REPO_ROOT / "firmware"
ARCHIVED_FIRMWARE_DIR: Path = FIRMWARE_DIR / "archived"

LOGGERS_DIR: Path = REPO_ROOT / "loggers"
RECORD_TELEMETRY_PATH: Path = LOGGERS_DIR / "record_telemetry.py"

RESULTS_DIR: Path = REPO_ROOT / "results"
METRICS_DIR: Path = RESULTS_DIR / "metrics"
TABLES_DIR: Path = RESULTS_DIR / "tables"
FIGURES_DIR: Path = RESULTS_DIR / "figures"

TESTS_DIR: Path = REPO_ROOT / "tests"

TELEMETRY_FILES: dict[str, Path] = {
    "BB-050": RAW_TELEMETRY_DIR / "BB-050_20260330_120235.csv",
    "BB-025": RAW_TELEMETRY_DIR / "BB-025_20260330_160645.csv",
    "Run-1": RAW_TELEMETRY_DIR / "Run-1_SSR_20260331_110825.csv",
    "Run-2": RAW_TELEMETRY_DIR / "Run-2_Triac_20260401_180201.csv",
    "Run-3": RAW_TELEMETRY_DIR / "Run-3_Triac_20260402_075028.csv",
    "Run-4": RAW_TELEMETRY_DIR / "Run-4_SSR_20260403_134010.csv",
}

FIRMWARE_FILES: dict[str, Path] = {
    "deney04_5xds18b20_ssr_hyst050.c": ARCHIVED_FIRMWARE_DIR / "deney04_5xds18b20_ssr_hyst050.c",
    "deney05_5xds18b20_ssr_hyst025.c": ARCHIVED_FIRMWARE_DIR / "deney05_5xds18b20_ssr_hyst025.c",
    "deney06v5_5xds18b20_ssr_pid_final_25c.c": ARCHIVED_FIRMWARE_DIR / "deney06v5_5xds18b20_ssr_pid_final_25c.c",
    "deney08_5xds18b20_triyak_pid_final_25c.c": ARCHIVED_FIRMWARE_DIR / "deney08_5xds18b20_triyak_pid_final_25c.c",
}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file deterministically."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256_manifest(sha256sums_path: Path = SHA256SUMS_PATH, root: Path = REPO_ROOT) -> list[tuple[str, str]]:
    """Verify all entries in a POSIX SHA256SUMS.txt file; raise RuntimeError on mismatch."""
    if not sha256sums_path.exists():
        raise FileNotFoundError(f"Missing SHA-256 manifest: {sha256sums_path}")
    verified: list[tuple[str, str]] = []
    for raw_line in sha256sums_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        expected_hex, rel_posix = line.split("  ", 1)
        target = root / Path(rel_posix)
        if not target.exists():
            raise RuntimeError(f"Missing file referenced in SHA256SUMS.txt: {rel_posix}")
        actual_hex = sha256_file(target)
        if actual_hex != expected_hex:
            raise RuntimeError(
                f"SHA-256 mismatch for {rel_posix}: expected {expected_hex}, got {actual_hex}"
            )
        verified.append((rel_posix, actual_hex))
    return verified
