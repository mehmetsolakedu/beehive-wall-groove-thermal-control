"""Host UART telemetry parser and session-capture tests (19 baseline + sub-zero/fault tests).

Synthetic UART input verifies lossless frame parsing and fault-preservation invariants;
host parser tests do not establish physical hardware or biological safety.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE = REPO_ROOT / "loggers" / "record_telemetry.py"
SPEC = importlib.util.spec_from_file_location("record_telemetry", MODULE)
assert SPEC is not None and SPEC.loader is not None
logger = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(logger)

SYNTHETIC_FAULT_FIXTURE = """\
--- Historical-compatible telemetry replay fixture (synthetic, not experiment data) ---
Sensor 1 ROM: 28-AA-01
Sensor 1 [28-AA-01] = 42.00 C
Sensor 2 [28-AA-02] = 40.25 C
Sensor 3 [28-AA-03] = 37.00 C
Sensor 4 [28-AA-04] = 32.25 C
Sensor 5 [28-AA-05] = 38.00 C
SSR=1 STATE=HOLDING PID=25.0 HOLD_ELAPSED=120/7200
-----------------------------
Sensor 1 [28-AA-01] = BUS ERROR
Sensor 2 [28-AA-02] = CRC ERROR
Sensor 4 [28-AA-04] = 32.25 C
Sensor 5 [28-AA-05] = 38.00 C
>> STATE: FAULT
SSR=0 STATE=FAULT PID=0.0 FAULT_MASK=6 FAULT_SENSOR=1
-----------------------------
Sensor 1 [28-AA-01] = 41.50 C
Sensor 2 [28-AA-02] = 40.00 C
Sensor 3 [28-AA-03] = 37.00 C
Sensor 4 [28-AA-04] = 32.25 C
Sensor 5 [28-AA-05] = 38.00 C
SSR=0 STATE=SAFE_COOLDOWN SEG=3/0 SEGTYPE=SAFE SEED=987 DSP_X10=425 PID_X100=0 HOLD_ELAPSED=123 EVENT=SAFE_TRIGGER EINFO=MAX_TEMP SAFETY=1 SREASON=MAX_TEMP FAULT_MASK=16 FAULT_SENSOR=4
-----------------------------
Sensor 1 [28-AA-01] = 40.00 C"""


def lines_for(
    values: tuple[float, ...] = (42.0, 40.0, 37.0, 32.0, 38.0),
    status: str = "SSR=1 STATE=HOLDING PID=25.0 HOLD_ELAPSED=120/7200",
) -> list[str]:
    return [f"Sensor {i} [28-0{i}] = {value:.2f} C" for i, value in enumerate(values, 1)] + [status, "----------------"]


def parse(lines: list[str]):
    parser = logger.TelemetryParser()
    records = []
    for index, line in enumerate(lines, 1):
        records.extend(parser.feed_line(line, 100.0 + index, index))
    return parser, records


class ParserTests(unittest.TestCase):
    def test_complete_fixed_frame_and_roms(self) -> None:
        parser, records = parse(lines_for())
        self.assertFalse(parser.pending)
        self.assertEqual(len(records), 1)
        row = records[0]
        self.assertTrue(row["record_valid"])
        self.assertFalse(row["fault_active"])
        self.assertEqual([row[f"sensor{i}"] for i in range(1, 6)], [42, 40, 37, 32, 38])
        self.assertEqual((row["ssr"], row["pid_output"], row["hold_elapsed_s"], row["hold_target_s"]), (1, 25, 120, 7200))
        self.assertEqual(row["sensor_roms"]["sensor1"], "28-01")
        self.assertEqual((row["first_raw_line"], row["last_raw_line"]), (1, 7))

    def test_bus_crc_and_missing_sensor_are_retained_without_imputation(self) -> None:
        lines = [
            "Sensor 1 [ROM-A] = BUS ERROR",
            "Sensor 2 [ROM-B] = CRC ERROR",
            "Sensor 4 [ROM-D] = 32.0 C",
            "Sensor 5 [ROM-E] = 38.0 C",
            "SSR=0 STATE=FAULT PID=0.0 FAULT_MASK=6 FAULT_SENSOR=1",
            "----",
        ]
        _, records = parse(lines)
        row = records[0]
        self.assertFalse(row["record_valid"])
        self.assertFalse(row["block_complete"])
        self.assertEqual(row["missing_sensors"], [3])
        self.assertIsNone(row["sensor1"])
        self.assertIsNone(row["sensor2"])
        self.assertIsNone(row["sensor3"])
        self.assertIn("sensor1:BUS ERROR", row["errors"])
        self.assertIn("sensor2:CRC ERROR", row["errors"])
        self.assertEqual((row["fault_mask"], row["fault_sensor"]), (6, 1))

    def test_fault_channels_are_structurally_complete_but_invalid(self) -> None:
        lines = lines_for()
        lines[0] = "Sensor 1 [28-01] = CRC ERROR"
        _, records = parse(lines)
        self.assertTrue(records[0]["block_complete"])
        self.assertFalse(records[0]["record_valid"])
        self.assertEqual(records[0]["missing_sensors"], [])

    def test_extended_status_fields_and_safety_metadata(self) -> None:
        status = (
            "SSR=0 STATE=FAULT SEG=3/0 SEGTYPE=SAFE SEED=987 DSP_X10=425 "
            "PID_X100=0 P_X100=-250 I_X100=125 HOLD_ELAPSED=123 "
            "EVENT=SAFE_TRIGGER EINFO=MAX_TEMP SAFETY=1 SREASON=MAX_TEMP "
            "FAULT_MASK=16 FAULT_SENSOR=4 UNKNOWN_NEW_TOKEN=preserved"
        )
        _, records = parse(lines_for(status=status))
        row = records[0]
        self.assertTrue(row["record_valid"])
        self.assertTrue(row["fault_active"])
        self.assertEqual((row["dynamic_setpoint"], row["pid_p"], row["pid_i"]), (42.5, -2.5, 1.25))
        self.assertEqual((row["segment_index"], row["segment_total"]), (3, 0))
        self.assertEqual((row["hold_elapsed_s"], row["hold_target_s"]), (123, None))
        self.assertEqual(row["event_detail"], "MAX_TEMP")
        self.assertEqual(row["status"]["UNKNOWN_NEW_TOKEN"], "preserved")

    def test_no_channels_are_carried_into_later_frame(self) -> None:
        _, records = parse(lines_for() + ["Sensor 1 [ROM] = 41.0 C", "SSR=0 STATE=COOLING PID=0.0", "----"])
        self.assertEqual(len(records), 2)
        self.assertIsNone(records[1]["sensor2"])
        self.assertEqual(records[1]["missing_sensors"], [2, 3, 4, 5])

    def test_missing_status_and_missing_delimiter(self) -> None:
        parser, records = parse(lines_for()[:5])
        self.assertEqual(records, [])
        row = parser.finish(120, "eof")
        self.assertFalse(row["frame_terminated"])
        self.assertIn("missing_status", row["errors"])
        self.assertIn("unterminated_frame:eof", row["errors"])

    def test_missing_boundary_does_not_mix_two_cycles(self) -> None:
        _, records = parse(lines_for()[:-1] + lines_for(values=(41, 39, 36, 31, 37)))
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["termination"], "sensor_after_status")
        self.assertFalse(records[0]["record_valid"])
        self.assertTrue(records[1]["record_valid"])
        self.assertEqual(records[1]["sensor1"], 41)

    def test_repeated_sensor_splits_incomplete_frame(self) -> None:
        _, records = parse(["Sensor 1 = 42.00 C", "Sensor 2 = 40.00 C"] + lines_for())
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["termination"], "repeated_sensor")
        self.assertEqual(records[0]["missing_sensors"], [3, 4, 5])
        self.assertTrue(records[1]["record_valid"])

    def test_invalid_numbers_and_sentinel_not_accepted(self) -> None:
        lines = lines_for(status="SSR=2 STATE=FAULT PID=nan FAULT_MASK=oops")
        lines[0] = "Sensor 1 = -999.00 C"
        _, records = parse(lines)
        row = records[0]
        self.assertIsNone(row["sensor1"])
        self.assertIsNone(row["pid_output"])
        self.assertIn("status:PID:invalid_number", row["errors"])
        self.assertIn("status:SSR:outside_binary_range", row["errors"])
        self.assertFalse(row["record_valid"])
        json.dumps(row, allow_nan=False)

    def test_huge_integer_status_is_retained_as_invalid_frame(self) -> None:
        _, records = parse(lines_for(status="SSR=" + "9" * 400 + " STATE=HEATING PID=10.0"))
        self.assertEqual(len(records), 1)
        self.assertIsNone(records[0]["ssr"])
        self.assertIn("status:SSR:invalid_number", records[0]["errors"])
        self.assertFalse(records[0]["record_valid"])
        self.assertEqual(records[0]["status"]["SSR"], "9" * 400)

    def test_startup_rom_lines_are_not_temperature_frames(self) -> None:
        parser, records = parse(["Sensor 1 ROM: 28-AA-01", "Total sensors found: 5", "----"])
        self.assertFalse(parser.pending)
        self.assertEqual(records, [])

    def test_fault_event_does_not_replace_end_of_cycle_status(self) -> None:
        lines = lines_for(status="SSR=0 STATE=FAULT PID=0.0 FAULT_MASK=2 FAULT_SENSOR=1")
        lines.insert(5, ">> STATE: FAULT FAULT_MASK=2 FAULT_SENSOR=1")
        _, records = parse(lines)
        self.assertEqual(len(records), 1)
        self.assertTrue(records[0]["record_valid"])
        self.assertTrue(records[0]["fault_active"])
        self.assertEqual(records[0]["events"], [">> STATE: FAULT FAULT_MASK=2 FAULT_SENSOR=1"])

    def test_truncated_sensor_line_becomes_incomplete_record(self) -> None:
        parser, _ = parse(["Sensor 1 [28-AA"])
        row = parser.finish(120, "eof")
        self.assertIn("unparsed_sensor_line", row["errors"])
        self.assertFalse(row["record_valid"])

    def test_subzero_fractional_celsius_and_plausibility_fault(self) -> None:
        lines = lines_for(
            values=(25.00, -0.93, -0.06, 25.00, 25.00),
            status="SSR=0 STATE=FAULT PID=0.0 FAULT_MASK=48 FAULT_SENSOR=1",
        )
        _, records = parse(lines)
        self.assertEqual(len(records), 1)
        row = records[0]
        self.assertTrue(row["record_valid"])
        self.assertTrue(row["fault_active"])
        self.assertEqual(row["sensor2"], -0.93)
        self.assertEqual(row["sensor3"], -0.06)
        self.assertEqual(row["fault_mask"], 48)
        self.assertEqual(row["fault_sensor"], 1)


class CaptureTests(unittest.TestCase):
    def test_fragmented_bytes_and_invalid_utf8_remain_lossless(self) -> None:
        raw = b"Boot invalid byte: \xff\r\n" + "\r\n".join(lines_for()).encode() + b"\r\nSensor 1 = BUS ERR"
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "capture"
            writer = logger.SessionWriter(output)
            for offset in range(0, len(raw), 3):
                writer.feed(raw[offset : offset + 3], 100 + offset)
            writer.finish(1000, "eof")
            writer.close()
            self.assertEqual((output / "serial.bin").read_bytes(), raw)
            rows = [json.loads(line) for line in (output / "records.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertTrue(rows[0]["record_valid"])
            self.assertFalse(rows[1]["record_valid"])
            raw_lines = [json.loads(line) for line in (output / "serial_lines.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertFalse(raw_lines[-1]["newline_terminated"])
            self.assertEqual(sum(line["byte_count"] for line in raw_lines), len(raw))
            for line in raw_lines:
                part = raw[line["byte_offset"] : line["byte_offset"] + line["byte_count"]]
                self.assertEqual(part.decode(errors="replace").rstrip("\r\n"), line["text"])

    def test_timeout_keeps_fragments_and_ctrl_c_flushes(self) -> None:
        class FakeSerial:
            def __init__(self) -> None:
                self.parts = iter([b"Sensor 1 = 4", b"", b"2.00 C\r\nSensor 2 = CRC ERROR"])

            def read(self, _size: int) -> bytes:
                try:
                    return next(self.parts)
                except StopIteration:
                    raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "capture"
            writer = logger.SessionWriter(output)
            reason = logger.capture_stream(FakeSerial(), writer, replay=False, clock=lambda: 123.0)
            writer.close()
            self.assertEqual(reason, "interrupted")
            row = json.loads((output / "records.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(row["sensor1"], 42.0)
            self.assertIn("sensor2:CRC ERROR", row["errors"])
            self.assertEqual(row["termination"], "interrupted")

    def test_read_error_flushes_pending_data(self) -> None:
        class FailingSerial:
            def __init__(self) -> None:
                self.called = False

            def read(self, _size: int) -> bytes:
                if self.called:
                    raise OSError("disconnected")
                self.called = True
                return b"Sensor 1 = BUS ERROR\r\n"

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "capture"
            writer = logger.SessionWriter(output)
            with self.assertRaisesRegex(OSError, "disconnected"):
                logger.capture_stream(FailingSerial(), writer, replay=False, clock=lambda: 123.0)
            writer.close()
            row = json.loads((output / "records.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(row["termination"], "read_error")
            self.assertIn("sensor1:BUS ERROR", row["errors"])

    def test_exclusive_output_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            sentinel = output / "untouched.txt"
            sentinel.write_text("existing", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                logger.SessionWriter(output)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "existing")
            self.assertEqual(list(output.iterdir()), [sentinel])

    def test_cli_replay_and_no_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            fixture_path = Path(temp) / "fault_telemetry.txt"
            fixture_path.write_bytes(SYNTHETIC_FAULT_FIXTURE.encode("utf-8"))
            output = Path(temp) / "capture"
            command = [sys.executable, str(MODULE), "--replay", str(fixture_path), "--output-dir", str(output)]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Mode: offline replay", result.stderr)
            self.assertIn("does not stop", result.stderr)
            self.assertEqual((output / "serial.bin").read_bytes(), fixture_path.read_bytes())
            rows = [json.loads(line) for line in (output / "records.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 4)
            self.assertEqual([r["record_valid"] for r in rows], [True, False, True, False])
            session = json.loads((output / "session.json").read_text(encoding="utf-8"))
            self.assertFalse(session["stop_command_sent"])
            self.assertFalse(session["heater_shutdown_verified"])
            second = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertIn("already exists", second.stderr)
            self.assertEqual((output / "serial.bin").read_bytes(), fixture_path.read_bytes())

    def test_import_does_not_require_serial_or_create_files(self) -> None:
        script = (
            "import importlib.util, sys, pathlib; sys.modules['serial'] = None; "
            f"spec=importlib.util.spec_from_file_location('logger', {str(MODULE)!r}); "
            "module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); "
            "assert not list(pathlib.Path('.').iterdir())"
        )
        with tempfile.TemporaryDirectory() as temp:
            result = subprocess.run([sys.executable, "-c", script], cwd=temp, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
