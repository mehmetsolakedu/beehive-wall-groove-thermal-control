#!/usr/bin/env python3
"""Record new sessions without discarding incomplete or faulty telemetry.

Historical loggers and datasets are not modified. The raw byte stream is the
primary capture; JSONL and CSV are parsed views. All timestamps are host receipt
times, not microcontroller measurement times. This program sends no commands to
the controller. Stopping it does not stop the heater.

``record_valid`` describes parsing/completeness, never biological or electrical
safety. ``fault_active`` reflects a reported FAULT state, nonzero FAULT_MASK, or
SAFETY=1; false does not establish that hardware is safe or fault-free.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, BinaryIO, Callable


SENSOR_LINE = re.compile(r"^Sensor\s+(\d+)\s*(?:\[([^]]*)\])?\s*=\s*(.*?)\s*$")
TEMPERATURE = re.compile(r"^([-+]?\d+(?:\.\d+)?)\s*C$")
STATUS_TOKEN = re.compile(r"(?:^|\s)([A-Z][A-Z0-9_]*)=([^\s]+)")
SCALED_FIELDS = {
    "DSP_X10": ("dynamic_setpoint", 10.0),
    "SEG_SP_X10": ("segment_setpoint", 10.0),
    "SEG_RAMP_X10": ("segment_ramp_c_per_min", 10.0),
    "TMIN_X100": ("temp_min", 100.0),
    "TMAX_X100": ("temp_max", 100.0),
    "TAVG_X100": ("temp_avg", 100.0),
    "TSPREAD_X100": ("temp_spread", 100.0),
    "CTRL_X100": ("control_temp", 100.0),
    "ERR_X100": ("temp_error", 100.0),
    "P_X100": ("pid_p", 100.0),
    "I_X100": ("pid_i", 100.0),
    "D_X100": ("pid_d", 100.0),
    "IRAW_X100": ("pid_integral_raw", 100.0),
    "SEG_MAX_ERR_X100": ("segment_max_abs_error", 100.0),
    "SEG_OVERSHOOT_X100": ("segment_overshoot", 100.0),
    "HOLD_BAND_PCTX10": ("hold_band_pct", 10.0),
    "MAXSEEN_X100": ("max_seen_temp", 100.0),
    "MAXSPREAD_X100": ("max_spread_seen", 100.0),
}
INTEGER_FIELDS = {
    "SEG_HOLD_MIN": "segment_hold_min",
    "SEG_ELAPSED": "segment_elapsed_s",
    "SEED": "seed",
    "SEG_REACHED": "segment_reached",
    "SEG_REACH_S": "segment_reach_time_s",
    "HOLD_BAND_S": "hold_within_band_s",
    "SEG_SUCCESS": "segment_success",
    "SAFETY": "safety_triggered",
    "FAULT_MASK": "fault_mask",
    "FAULT_SENSOR": "fault_sensor",
}
TEXT_FIELDS = {
    "SEGTYPE": "segment_type",
    "SREASON": "safety_reason",
    "EVENT": "event",
    "EINFO": "event_detail",
    "SOK": "segment_success_reason",
}
BASE_FIELDS = [
    "record_index", "timestamp", "first_timestamp", "first_raw_line",
    "last_raw_line", "termination", "frame_terminated", "block_complete",
    "record_valid", "fault_active", *[f"sensor{i}" for i in range(1, 6)],
    *[f"sensor{i}_valid" for i in range(1, 6)], "ssr", "state", "pid_output",
    "hold_elapsed_s", "hold_target_s", "setpoint", "segment_index",
    "segment_total",
]
CSV_FIELDS = BASE_FIELDS + [v[0] for v in SCALED_FIELDS.values()] + list(
    INTEGER_FIELDS.values()
) + list(TEXT_FIELDS.values()) + [
    "missing_sensors", "errors", "sensor_roms", "status", "events",
]
STOP_NOTICE = (
    "Recording stopped. No stop command was sent to the MCU; closing this "
    "logger does not stop or verify shutdown of the heater."
)


class TelemetryParser:
    """Parse delimited frames while preserving every invalid/incomplete frame.

    A repeated sensor number or a second status line is treated as a missing
    frame boundary. This conservative rule prevents stale channels from being
    carried into another cycle; both resulting records remain inspectable.
    """

    def __init__(self) -> None:
        self.record_index = 0
        self._reset()

    def _reset(self) -> None:
        self.sensors: dict[int, float | None] = {}
        self.roms: dict[str, str] = {}
        self.status: dict[str, str] = {}
        self.errors: list[str] = []
        self.events: list[str] = []
        self.first_timestamp: float | None = None
        self.first_line: int | None = None
        self.last_line: int | None = None

    @property
    def pending(self) -> bool:
        return self.first_timestamp is not None

    def _touch(self, timestamp: float, line_number: int) -> None:
        if not self.pending:
            self.first_timestamp = timestamp
            self.first_line = line_number
        self.last_line = line_number

    def feed_line(self, line: str, timestamp: float, line_number: int) -> list[dict[str, Any]]:
        records = []
        line = line.strip()
        sensor = SENSOR_LINE.match(line)
        tokens = dict(STATUS_TOKEN.findall(line))
        status_line = "SSR" in tokens or "STATE" in tokens
        if line.startswith("----"):
            record = self.finish(timestamp, "delimiter", line_number)
            return [record] if record is not None else []

        if sensor:
            index = int(sensor.group(1))
            if self.status or index in self.sensors:
                boundary = "sensor_after_status" if self.status else "repeated_sensor"
                records.append(self.finish(timestamp, boundary))
            self._touch(timestamp, line_number)
            if not 1 <= index <= 5:
                self.errors.append(f"unexpected_sensor:{index}")
                return records
            if sensor.group(2):
                self.roms[f"sensor{index}"] = sensor.group(2)
            value_text = sensor.group(3)
            match = TEMPERATURE.match(value_text)
            value = float(match.group(1)) if match else None
            # Device measurement bounds, not accuracy or biological safety:
            # DS18B20 datasheet Rev 6 (7/19), p. 1, Analog Devices.
            # https://www.analog.com/media/en/technical-documentation/data-sheets/ds18b20.pdf
            if value is not None and not (-55.0 <= value <= 125.0):
                self.errors.append(f"sensor{index}:outside_ds18b20_range")
                value = None
            elif match is None:
                reason = value_text if value_text in {"BUS ERROR", "CRC ERROR"} else "unparsed_value"
                self.errors.append(f"sensor{index}:{reason}")
            self.sensors[index] = value
        elif status_line:
            if self.status:
                records.append(self.finish(timestamp, "repeated_status"))
            self._touch(timestamp, line_number)
            self.status = tokens
        elif line.startswith(">>") or "ERROR" in line or "FAULT" in line:
            self._touch(timestamp, line_number)
            self.events.append(line)
        elif re.match(r"^Sensor\s+\d+", line) and " ROM:" not in line:
            self._touch(timestamp, line_number)
            self.errors.append("unparsed_sensor_line")
            self.events.append(line)
        elif self.pending:
            self.last_line = line_number
        return records

    def finish(self, timestamp: float, reason: str, line_number: int | None = None) -> dict[str, Any] | None:
        if not self.pending:
            return None
        if line_number is not None:
            self.last_line = line_number
        errors = list(self.errors)

        def number(key: str, scale: float = 1.0, integer: bool = False) -> float | int | None:
            text = self.status.get(key)
            if text is None:
                return None
            try:
                value = int(text) if integer else float(text) / scale
                if not math.isfinite(value):
                    raise ValueError("not finite")
                return value
            except (ValueError, OverflowError):
                errors.append(f"status:{key}:invalid_number")
                return None

        self.record_index += 1
        row: dict[str, Any] = {
            "record_index": self.record_index,
            "timestamp": timestamp,
            "first_timestamp": self.first_timestamp,
            "first_raw_line": self.first_line,
            "last_raw_line": self.last_line,
            "termination": reason,
            "frame_terminated": reason == "delimiter",
            "block_complete": len(self.sensors) == 5 and bool(self.status) and reason == "delimiter",
            "missing_sensors": [i for i in range(1, 6) if i not in self.sensors],
            "sensor_roms": dict(self.roms),
            "status": dict(self.status),
            "events": list(self.events),
            "ssr": number("SSR", integer=True),
            "state": self.status.get("STATE"),
            "pid_output": number("PID_X100", 100.0) if "PID_X100" in self.status else number("PID"),
            "setpoint": number("SP"),
        }
        for i in range(1, 6):
            row[f"sensor{i}"] = self.sensors.get(i)
            row[f"sensor{i}_valid"] = self.sensors.get(i) is not None
        if row["missing_sensors"]:
            errors.append("missing_sensors:" + ",".join(map(str, row["missing_sensors"])))
        if not self.status:
            errors.append("missing_status")
        for field in ("ssr", "state", "pid_output"):
            if row[field] is None:
                errors.append(f"missing_or_invalid:{field}")
        if row["ssr"] is not None and row["ssr"] not in (0, 1):
            errors.append("status:SSR:outside_binary_range")
        if row["pid_output"] is not None and not 0.0 <= row["pid_output"] <= 100.0:
            errors.append("status:PID:outside_percent_range")
        for key, (field, scale) in SCALED_FIELDS.items():
            row[field] = number(key, scale)
        for key, field in INTEGER_FIELDS.items():
            row[field] = number(key, integer=True)
        for key, field in TEXT_FIELDS.items():
            row[field] = self.status.get(key)
        row["fault_active"] = (
            row["state"] == "FAULT"
            or (row["fault_mask"] is not None and row["fault_mask"] != 0)
            or row["safety_triggered"] == 1
        ) if self.status else None
        for key, fields in (("SEG", ("segment_index", "segment_total")),
                            ("HOLD_ELAPSED", ("hold_elapsed_s", "hold_target_s"))):
            parts = self.status.get(key, "").split("/")
            for position, field in enumerate(fields):
                row[field] = None
                if position < len(parts) and parts[position]:
                    try:
                        row[field] = int(parts[position])
                    except ValueError:
                        errors.append(f"status:{key}:invalid_integer")
        if reason != "delimiter":
            errors.append(f"unterminated_frame:{reason}")
        row["errors"] = errors
        row["record_valid"] = row["block_complete"] and not errors
        self._reset()
        return row


class SessionWriter:
    """Exclusive new directory, byte-exact raw capture, and traceable parsed views."""

    def __init__(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=False)
        self.raw = (output_dir / "serial.bin").open("xb")
        self.lines = (output_dir / "serial_lines.jsonl").open("x", encoding="utf-8")
        self.blocks = (output_dir / "records.jsonl").open("x", encoding="utf-8")
        self.csv_file = (output_dir / "records.csv").open("x", newline="", encoding="utf-8")
        self.csv = csv.DictWriter(self.csv_file, CSV_FIELDS)
        self.csv.writeheader()
        self.csv_file.flush()
        self.parser = TelemetryParser()
        self.buffer = b""
        self.raw_offset = 0
        self.line_number = 0
        self.finished = False

    def _write_records(self, records: list[dict[str, Any]]) -> None:
        for record in records:
            self.blocks.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            self.csv.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                               for key, value in record.items()})
        self.blocks.flush()
        self.csv_file.flush()

    def _line(self, raw_line: bytes, timestamp: float, terminated: bool) -> None:
        self.line_number += 1
        text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        self.lines.write(json.dumps({
            "line_number": self.line_number, "timestamp": timestamp,
            "byte_offset": self.raw_offset, "byte_count": len(raw_line),
            "newline_terminated": terminated, "text": text,
        }, ensure_ascii=False) + "\n")
        self.lines.flush()
        self.raw_offset += len(raw_line)
        self._write_records(self.parser.feed_line(text, timestamp, self.line_number))

    def feed(self, chunk: bytes, timestamp: float) -> None:
        if self.finished:
            raise RuntimeError("Cannot append after session finish")
        self.raw.write(chunk)
        self.raw.flush()
        self.buffer += chunk
        while b"\n" in self.buffer:
            raw_line, self.buffer = self.buffer.split(b"\n", 1)
            self._line(raw_line + b"\n", timestamp, True)

    def finish(self, timestamp: float, reason: str) -> None:
        if self.finished:
            return
        if self.buffer:
            self._line(self.buffer, timestamp, False)
            self.buffer = b""
        record = self.parser.finish(timestamp, reason)
        self._write_records([record] if record is not None else [])
        self.finished = True

    def close(self) -> None:
        for handle in (self.raw, self.lines, self.blocks, self.csv_file):
            handle.close()


def capture_stream(stream: BinaryIO, writer: SessionWriter, *, replay: bool,
                   clock: Callable[[], float] = time.time, chunk_size: int = 4096) -> str:
    """Empty serial reads are timeouts; empty replay reads are end of input."""
    try:
        while True:
            chunk = stream.read(chunk_size)
            if chunk:
                writer.feed(chunk, clock())
            elif replay:
                writer.finish(clock(), "eof")
                return "eof"
    except KeyboardInterrupt:
        writer.finish(clock(), "interrupted")
        return "interrupted"
    except Exception:
        writer.finish(clock(), "read_error")
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--port", help="Explicit serial device; requires existing pyserial")
    source.add_argument("--replay", type=Path, help="Parse saved raw UART bytes without hardware")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory; existing paths are refused")
    parser.add_argument("--baud", type=int, default=115200)
    args = parser.parse_args(argv)
    if args.baud <= 0:
        parser.error("--baud must be positive")
    if args.output_dir.exists():
        parser.error("--output-dir already exists; use a new directory")
    mode = "offline replay" if args.replay else "live serial"
    print(f"Mode: {mode}. Read-only receiver; no MCU commands are sent. "
          "Closing the logger does not stop the heater.", file=sys.stderr)
    stream = None
    writer = None
    started = time.time()
    reason = "not_started"
    result = 0
    error = None
    try:
        if args.replay is not None:
            stream = args.replay.open("rb")
        else:
            import serial  # Optional for offline replay; never opens a port on import.
            stream = serial.Serial(args.port, args.baud, timeout=0.5)
        writer = SessionWriter(args.output_dir)
        reason = capture_stream(stream, writer, replay=args.replay is not None)
    except Exception as exc:
        reason = "read_or_open_error"
        error = f"{type(exc).__name__}: {exc}"
        print(error, file=sys.stderr)
        result = 1
    finally:
        if writer is not None:
            writer.finish(time.time(), reason)
            writer.close()
            with (args.output_dir / "session.json").open("x", encoding="utf-8") as handle:
                json.dump({
                    "schema_version": 1, "started": started, "ended": time.time(),
                    "source_kind": "replay" if args.replay else "serial",
                    "source": str(args.replay) if args.replay else args.port,
                    "baud": args.baud if args.port else None,
                    "timestamp_basis": "host_receipt_time; replay times are replay receipt times",
                    "end_reason": reason, "error": error,
                    "record_count": writer.parser.record_index,
                    "stop_command_sent": False, "heater_shutdown_verified": False,
                }, handle, indent=2)
        if stream is not None:
            stream.close()
        print(STOP_NOTICE, file=sys.stderr)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
