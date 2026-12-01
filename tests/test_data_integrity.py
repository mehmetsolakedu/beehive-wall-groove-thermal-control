"""Cryptographic SHA-256, dataset manifest, 10-table parity, and repository hygiene unit tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import beehive_thermal  # noqa: E402
from beehive_thermal.cli import (  # noqa: E402
    EXPECTED_METRIC_FILES,
    EXPECTED_TABLE_FILES,
    build_parser,
    export_all_tables,
    verify_dataset_manifest,
)
from beehive_thermal.paths import (  # noqa: E402
    ARCHIVED_FIRMWARE_DIR,
    DATASET_MANIFEST_PATH,
    FIGURES_DIR,
    METRICS_DIR,
    SHA256SUMS_PATH,
    TABLES_DIR,
    TELEMETRY_FILES,
    sha256_file,
    verify_sha256_manifest,
)


class TestDataAndArchiveIntegrity(unittest.TestCase):
    def test_sha256sums_manifest_all_10_files(self) -> None:
        verified = verify_sha256_manifest(SHA256SUMS_PATH, REPO_ROOT)
        self.assertEqual(len(verified), 10)

    def test_repo_root_resolution_and_minimal_dependencies(self) -> None:
        from beehive_thermal.paths import _resolve_repo_root

        resolved = _resolve_repo_root()
        self.assertEqual(resolved, REPO_ROOT)
        self.assertTrue((resolved / "data" / "SHA256SUMS.txt").exists())
        pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertNotIn("matplotlib", pyproject_txt)
        readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("[[AUTHOR:", readme_txt)

    def test_dataset_manifest_schema_row_counts_and_complete_columns(self) -> None:
        count = verify_dataset_manifest()
        self.assertEqual(count, 6)

        manifest = json.loads(DATASET_MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], "1.0.2")

        expected_rows = {
            "BB-050": 6440,
            "BB-025": 13554,
            "Run-1": 7842,
            "Run-2": 8186,
            "Run-3": 8093,
            "Run-4": 7828,
        }
        actual_rows = {entry["run_id"]: entry["records"] for entry in manifest["telemetry_runs"]}
        self.assertEqual(actual_rows, expected_rows)
        self.assertEqual(sum(actual_rows.values()), 51943)

        union_cols: set[str] = set()
        for run_id, csv_path in TELEMETRY_FILES.items():
            self.assertTrue(csv_path.exists(), f"Missing {run_id}: {csv_path}")
            with csv_path.open("r", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                union_cols.update(reader.fieldnames or [])
                ts = [float(r["timestamp"]) for r in reader]
            self.assertEqual(len(ts), expected_rows[run_id])
            self.assertTrue(all(ts[i + 1] > ts[i] for i in range(len(ts) - 1)))

        defined_cols = set(manifest["column_units_and_definitions"].keys())
        self.assertEqual(defined_cols, union_cols)
        self.assertEqual(len(defined_cols), 10)

    def test_deney06v5_and_deney08_identical_sha256(self) -> None:
        d6 = ARCHIVED_FIRMWARE_DIR / "deney06v5_5xds18b20_ssr_pid_final_25c.c"
        d8 = ARCHIVED_FIRMWARE_DIR / "deney08_5xds18b20_triyak_pid_final_25c.c"
        expected = "e2588f406700301baf5a132af558d0791ddf353e63ab1836d1abea1e058158c1"
        self.assertEqual(sha256_file(d6), expected)
        self.assertEqual(sha256_file(d8), expected)

    def test_committed_results_10_tables_regenerate_identically(self) -> None:
        self.assertEqual(len(EXPECTED_METRIC_FILES), 6)
        self.assertEqual(len(EXPECTED_TABLE_FILES), 10)
        actual_metrics = sorted(p.name for p in METRICS_DIR.glob("*.json"))
        self.assertEqual(actual_metrics, sorted(EXPECTED_METRIC_FILES))
        actual_tables = sorted(p.name for p in TABLES_DIR.glob("*.csv"))
        self.assertEqual(actual_tables, sorted(EXPECTED_TABLE_FILES))

        with tempfile.TemporaryDirectory(prefix="beehive-tables-test-") as td:
            tmp_tables = Path(td)
            written = export_all_tables(METRICS_DIR, tmp_tables)
            self.assertEqual(tuple(written), EXPECTED_TABLE_FILES)
            for tfile in EXPECTED_TABLE_FILES:
                with (TABLES_DIR / tfile).open("r", encoding="utf-8", newline="") as f1, (tmp_tables / tfile).open(
                    "r", encoding="utf-8", newline=""
                ) as f2:
                    self.assertEqual(list(csv.reader(f1)), list(csv.reader(f2)), f"Table regeneration drift in {tfile}")

    def test_committed_figures_clean_11_asset_inventory(self) -> None:
        expected_stems = [
            "Figure_1_apparatus_photos",
            "Figure_2_hive_design",
            "Figure_3_installed_assembly",
            "Figure_4_architecture",
            "Figure_5_controller_evolution",
            "Figure_6_spatial_and_energy",
            "Figure_7_greybox_identification",
            "Figure_8_controllability_and_power_stage",
            "Figure_9_surface_thermography",
            "Figure_S1_hardware_setup_and_sensor_check",
            "Graphical_Abstract",
        ]
        expected_files = sorted(f"{stem}.{ext}" for stem in expected_stems for ext in ("png", "pdf"))
        actual_files = sorted(
            p.name for p in FIGURES_DIR.iterdir() if p.is_file() and not p.name.startswith(".")
        )
        self.assertEqual(actual_files, expected_files)

    def test_release_version_title_and_author_order(self) -> None:
        self.assertEqual(beehive_thermal.__version__, "1.0.2")
        pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        cff_txt = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
        cli_desc = build_parser().description or ""
        zenodo = json.loads((REPO_ROOT / ".zenodo.json").read_text(encoding="utf-8"))
        expected_title = (
            "Embedded Wall-Groove Resistance Heating in an Unoccupied Wooden Beehive: "
            "SSR Versus Triac PI Control, Multipoint Thermal Dynamics, and Grey-Box System Identification"
        )
        self.assertIn('version = "1.0.2"', pyproject_txt)
        self.assertIn('version: "1.0.2"', cff_txt)
        self.assertIn(expected_title, cff_txt)
        self.assertIn(expected_title, readme_txt)
        self.assertIn(expected_title, cli_desc)
        self.assertIn("mehmetsolak@siirt.edu.tr", cff_txt)
        self.assertEqual(zenodo["version"], "1.0.2")
        self.assertIn(expected_title, zenodo["title"])
        self.assertEqual(zenodo["creators"][0]["name"], "Solak, Mehmet")
        self.assertEqual(zenodo["creators"][1]["name"], "Kibar, Mustafa")
        for lic_name in ("LICENSE", "LICENSE-DATA"):
            lic_txt = (REPO_ROOT / lic_name).read_text(encoding="utf-8")
            first_positions = [m.start() for m in re.finditer(r"Mehmet\s+Solak", lic_txt)]
            second_positions = [m.start() for m in re.finditer(r"Mustafa\s+Kibar", lic_txt)]
            self.assertTrue(
                first_positions and len(first_positions) == len(second_positions),
                f"Expected paired author names in {lic_name}",
            )
            for first_idx, second_idx in zip(first_positions, second_positions):
                self.assertLess(
                    first_idx,
                    second_idx,
                    f"Mehmet Solak must precede Mustafa Kibar in {lic_name}",
                )

    def test_repository_directory_inventory_and_portable_paths(self) -> None:
        this_file = Path(__file__).resolve()
        data_entries = sorted(p.name for p in (REPO_ROOT / "data").iterdir() if not p.name.startswith("."))
        self.assertEqual(data_entries, ["SHA256SUMS.txt", "dataset_manifest.json", "raw_telemetry"])

        raw_entries = sorted(
            p.name for p in (REPO_ROOT / "data" / "raw_telemetry").iterdir() if p.is_file() and not p.name.startswith(".")
        )
        self.assertEqual(raw_entries, sorted(p.name for p in TELEMETRY_FILES.values()))

        fw_entries = sorted(p.name for p in (REPO_ROOT / "firmware").iterdir() if not p.name.startswith("."))
        self.assertEqual(fw_entries, ["README.md", "archived"])

        archived_fw = sorted(
            p.name for p in ARCHIVED_FIRMWARE_DIR.iterdir() if p.is_file() and not p.name.startswith(".")
        )
        self.assertEqual(
            archived_fw,
            [
                "deney04_5xds18b20_ssr_hyst050.c",
                "deney05_5xds18b20_ssr_hyst025.c",
                "deney06v5_5xds18b20_ssr_pid_final_25c.c",
                "deney08_5xds18b20_triyak_pid_final_25c.c",
            ],
        )

        results_entries = sorted(p.name for p in (REPO_ROOT / "results").iterdir() if not p.name.startswith("."))
        self.assertEqual(results_entries, ["figures", "metrics", "tables"])

        non_portable_patterns = [
            re.compile(r"(?:/Users/|/home/|[A-Za-z]:\\Users\\)"),
            re.compile(r"\[\[AUTHOR:"),
        ]
        for path in REPO_ROOT.rglob("*"):
            if not path.is_file() or path.resolve() == this_file:
                continue
            rel_parts = path.relative_to(REPO_ROOT).parts
            if any(part.startswith(".") and part not in (".github", ".zenodo.json", ".gitignore") for part in rel_parts):
                continue
            if any(part in {"build", "dist", "__pycache__"} or part.endswith(".egg-info") for part in rel_parts):
                continue
            if (
                path.suffix.lower() in {".py", ".c", ".h", ".md", ".json", ".cff", ".toml", ".yml", ".yaml", ".txt", ".csv"}
                or path.name in {"LICENSE", "LICENSE-DATA", ".gitignore"}
            ):
                text = path.read_text(encoding="utf-8", errors="ignore")
                for pat in non_portable_patterns:
                    self.assertIsNone(
                        pat.search(text),
                        f"Non-portable path or placeholder {pat.pattern!r} in {path.relative_to(REPO_ROOT)}",
                    )


if __name__ == "__main__":
    unittest.main()
