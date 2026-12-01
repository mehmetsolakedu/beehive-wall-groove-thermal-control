"""beehive_thermal: Reproducibility library for wooden beehive wall-groove thermal control."""

from __future__ import annotations

from typing import Any

from beehive_thermal.controllability_and_scaling import run_controllability_and_scaling
from beehive_thermal.controller_comparison import run_controller_comparison
from beehive_thermal.greybox_identification import run_greybox_identification
from beehive_thermal.paths import (
    DATA_DIR,
    FIRMWARE_DIR,
    FIRMWARE_FILES,
    REPO_ROOT,
    RESULTS_DIR,
    TELEMETRY_FILES,
    verify_sha256_manifest,
)
from beehive_thermal.pwm_and_power_audit import run_pwm_and_power_audit

__version__ = "1.0.2"

__all__ = [
    "__version__",
    "DATA_DIR",
    "FIRMWARE_DIR",
    "FIRMWARE_FILES",
    "REPO_ROOT",
    "RESULTS_DIR",
    "TELEMETRY_FILES",
    "export_all_tables",
    "run_controllability_and_scaling",
    "run_controller_comparison",
    "run_greybox_identification",
    "run_pwm_and_power_audit",
    "verify_sha256_manifest",
]


def __getattr__(name: str) -> Any:
    if name == "export_all_tables":
        from beehive_thermal.cli import export_all_tables

        return export_all_tables
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
