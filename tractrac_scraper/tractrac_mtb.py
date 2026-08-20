"""
Reader for TracTrac ``.mtb`` binary race-tracking files.

Ported from the TracTrac web client's ``MultipleDataReader`` worker bundle.
All integers are **big-endian and signed** unless stated otherwise.

Container
---------
A flat sequence of frames, each::

    int32  size        # payload length, excludes this 8-byte header
    int32  frame_type
    byte[size]

``frame_type`` is one of the four stream kinds:

===== ======================= ===================================
value name                    payload header before the records
===== ======================= ===================================
1     EVENT_LATEST            uuid(16) + int32 dataType      = 20
2     EVENT_SEQUENCE          uuid(16) + int32 dataType      = 20
5     RACE_LATEST             uuid(16) + uuid(16) + int32    = 36
6     RACE_SEQUENCE           uuid(16) + uuid(16) + int32    = 36
===== ======================= ===================================

The sequence readers then skip a further four int64s (32 bytes) before the
record array begins.

Position records
----------------
Competitor position record (``COMPETITOR_POSITION*``)::

    int32  record_length
    uint8  flag              # selects 4- vs 8-byte sequence and timestamp
    seq    int32|int64       # flag 1 or 3 -> int32 + 0x80000000, else int64
    ts     int32|int64       # flag 2 or 3 -> (int32 + 0x80000000) * 1000, else int64
    uuid   16 bytes          # competitor id
    <position>

Control/mark record (``POSITIONED_ITEM_POSITION*``) is identical but carries an
extra ``int32`` (the mark point index) between the uuid and the position.

Position body, when the stream is a ``*_WITH_DIMENSIONS`` variant::

    uint8  position_type     # bit field, see PositionFlag
    int32  longitude         # degrees * 1e7
    int32  latitude          # degrees * 1e7
    float  height
    int16  speed             # km/h * 10   (see note below)
    int16  direction         # degrees * 10, course over ground

followed by whichever optional fields ``position_type`` selects, in bit order.
If ``MESSAGE_SIZE`` is set, any declared bytes beyond the fields actually
present are skipped — that is the format's forward-compatibility hook.

For the non-dimensions variants there is no ``position_type`` byte; a float64
``m`` follows instead when the caller requests it (the "snapped" streams).

Timestamps are Unix epoch milliseconds.

Units
-----
The bundle does not name the units for ``speed``. Measured against distance
between consecutive fixes on a real file, the ratio of derived m/s to the
decoded field is 0.2777 (n=68020) — i.e. **km/h**, not knots or m/s
(1 km/h = 0.2778 m/s). :attr:`Position.speed_knots` converts.

``direction`` is course over ground: median absolute error against the bearing
derived from consecutive fixes is 4.25° (n=58298).

Usage::

    python tractrac_mtb.py data.mtb                    # summary
    python tractrac_mtb.py data.mtb --csv out.csv      # competitor fixes
    python tractrac_mtb.py data.mtb --csv-marks m.csv  # mark fixes

    from tractrac_mtb import read_mtb
    race = read_mtb("data.mtb")
    race.competitor_positions   # list[Position]
    race.to_dataframe()         # pandas, if installed
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Iterator, Optional

__all__ = [
    "DataType",
    "FrameType",
    "PositionFlag",
    "Position",
    "Race",
    "MtbReader",
    "read_mtb",
]

_INT32_OFFSET = 0x8000_0000
_COORD_SCALE = 10_000_000  # 0x989680


class FrameType:
    EVENT_LATEST = 1
    EVENT_SEQUENCE = 2
    RACE_LATEST = 5
    RACE_SEQUENCE = 6


class DataType:
    COMPETITOR_POSITION_RAW = 18
    COMPETITOR_POSITION_SNAPPED = 19
    POSITIONED_ITEM_POSITION = 20
    COMPETITOR_SENSOR_DATA = 23
    CONTROL_SENSOR_DATA = 24
    COMPETITOR_POSITION_WITH_DIMENSIONS = 25
    POSITIONED_ITEM_POSITION_WITH_DIMENSIONS = 26
    COMPETITOR_POSITION_SNAPPED_WITH_DIMENSIONS = 27
    CONTROLSPASSED = 34
    ROUTE = 35
    STARTSTOPTIMES = 36
    LATESTMESSAGE = 37
    ROUTE_EXTENDED = 38
    MANEUVER = 39

    _NAMES = {
        18: "COMPETITOR_POSITION_RAW",
        19: "COMPETITOR_POSITION_SNAPPED",
        20: "POSITIONED_ITEM_POSITION",
        23: "COMPETITOR_SENSOR_DATA",
        24: "CONTROL_SENSOR_DATA",
        25: "COMPETITOR_POSITION_WITH_DIMENSIONS",
        26: "POSITIONED_ITEM_POSITION_WITH_DIMENSIONS",
        27: "COMPETITOR_POSITION_SNAPPED_WITH_DIMENSIONS",
        34: "CONTROLSPASSED",
        35: "ROUTE",
        36: "STARTSTOPTIMES",
        37: "LATESTMESSAGE",
        38: "ROUTE_EXTENDED",
        39: "MANEUVER",
    }

    @classmethod
    def name(cls, value: int) -> str:
        return cls._NAMES.get(value, f"UNKNOWN({value})")


class PositionFlag:
    """Bit field selecting which optional position fields are present."""

    STANDARD = 0x00
    TRUE_HEADING = 0x01
    M = 0x02
    RTK_STATUS = 0x04
    HACC = 0x08
    DTL = 0x10
    IS_CLEAR = 0x20
    MESSAGE_SIZE = 0x40


@dataclass
class Position:
    """One position fix. ``timestamp`` is Unix epoch milliseconds."""

    uuid: str
    timestamp: int
    longitude: float
    latitude: float
    height: Optional[float] = None
    speed: Optional[float] = None
    direction: Optional[float] = None
    position_type: int = -1
    sequence: Optional[int] = None
    true_heading: Optional[float] = None
    m: Optional[float] = None
    rtk_status: Optional[int] = None
    hacc: Optional[int] = None
    dtl: Optional[float] = None
    is_clear: Optional[bool] = None
    point_index: Optional[int] = None  # marks only

    KMH_PER_KNOT = 1.852

    @property
    def speed_knots(self) -> Optional[float]:
        """``speed`` converted from km/h to knots."""
        return None if self.speed is None else self.speed / self.KMH_PER_KNOT


@dataclass
class ControlPassing:
    competitor_uuid: str
    control_uuid: str
    timestamp: int


@dataclass
class Maneuver:
    competitor_uuid: str
    timestamp: int
    value_a: int
    value_b: int


@dataclass
class Race:
    competitor_positions: list[Position] = field(default_factory=list)
    mark_positions: list[Position] = field(default_factory=list)
    control_passings: list[ControlPassing] = field(default_factory=list)
    maneuvers: list[Maneuver] = field(default_factory=list)
    start_stop_times: list[tuple[str, int, int, int]] = field(default_factory=list)
    routes: list[tuple[str, list[str]]] = field(default_factory=list)
    frames: list[tuple[int, int, int, int]] = field(default_factory=list)
    """(offset, frame_type, data_type, payload_size) for every frame seen."""

    def to_dataframe(self, marks: bool = False):
        """Return positions as a pandas DataFrame with a UTC time column."""
        import pandas as pd

        rows = self.mark_positions if marks else self.competitor_positions
        df = pd.DataFrame([r.__dict__ for r in rows])
        if not df.empty:
            df["time"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        return df


class _Cursor:
    """Big-endian sequential byte cursor."""

    __slots__ = ("data", "offset")

    def __init__(self, data: bytes, offset: int = 0) -> None:
        self.data = data
        self.offset = offset

    def _take(self, fmt: str, size: int):
        value = struct.unpack_from(fmt, self.data, self.offset)[0]
        self.offset += size
        return value

    def int8(self) -> int:
        return self._take(">b", 1)

    def uint8(self) -> int:
        return self._take(">B", 1)

    def int16(self) -> int:
        return self._take(">h", 2)

    def int32(self) -> int:
        return self._take(">i", 4)

    def int64(self) -> int:
        return self._take(">q", 8)

    def float32(self) -> float:
        return self._take(">f", 4)

    def float64(self) -> float:
        return self._take(">d", 8)

    def boolean(self) -> bool:
        return self.uint8() > 0

    def skip(self, n: int) -> None:
        self.offset += n

    def uuid(self) -> str:
        raw = self.data[self.offset : self.offset + 16]
        self.offset += 16
        h = raw.hex()
        return f"{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"

    def string_nn(self) -> str:
        n = self.int32()
        raw = self.data[self.offset : self.offset + n]
        self.offset += n
        return raw.decode("utf-8", errors="replace")


class MtbReader:
    """Parse a ``.mtb`` byte string into a :class:`Race`."""

    def __init__(self, data: bytes, strict: bool = False) -> None:
        self.data = data
        self.strict = strict
        self.race = Race()
        self.warnings: list[str] = []

    # -- entry point -------------------------------------------------------

    def read(self) -> Race:
        offset = 0
        n = len(self.data)
        while offset < n:
            if offset + 8 > n:
                self._warn(f"truncated frame header at {offset}")
                break
            size, frame_type = struct.unpack_from(">ii", self.data, offset)
            if size < 0 or offset + 8 + size > n:
                self._warn(f"bad frame at {offset}: size={size} type={frame_type}")
                break
            body_start = offset + 8
            cur = _Cursor(self.data, body_start)
            end = body_start + size
            try:
                data_type = self._read_frame(cur, frame_type, end)
            except (struct.error, IndexError) as exc:
                self._warn(f"frame at {offset} (type {frame_type}) failed: {exc}")
                data_type = -1
            self.race.frames.append((offset, frame_type, data_type, size))
            offset = body_start + size
        return self.race

    # -- frame dispatch ----------------------------------------------------

    def _read_frame(self, cur: _Cursor, frame_type: int, end: int) -> int:
        if frame_type in (FrameType.EVENT_LATEST, FrameType.EVENT_SEQUENCE):
            cur.skip(16)  # uuid
        elif frame_type in (FrameType.RACE_LATEST, FrameType.RACE_SEQUENCE):
            cur.skip(32)  # two uuids
        else:
            self._warn(f"unknown frame type {frame_type}")
            return -1

        data_type = cur.int32()

        if frame_type == FrameType.RACE_SEQUENCE:
            if data_type in (
                DataType.COMPETITOR_POSITION_RAW,
                DataType.COMPETITOR_POSITION_SNAPPED,
            ):
                self._read_competitor_positions(
                    cur, end, read_m=data_type == DataType.COMPETITOR_POSITION_SNAPPED,
                    dims=False,
                )
            elif data_type in (
                DataType.COMPETITOR_POSITION_WITH_DIMENSIONS,
                DataType.COMPETITOR_POSITION_SNAPPED_WITH_DIMENSIONS,
            ):
                self._read_competitor_positions(cur, end, read_m=False, dims=True)
            else:
                self._warn(f"unhandled race-sequence type {DataType.name(data_type)}")

        elif frame_type == FrameType.EVENT_SEQUENCE:
            if data_type in (
                DataType.POSITIONED_ITEM_POSITION,
                DataType.POSITIONED_ITEM_POSITION_WITH_DIMENSIONS,
            ):
                self._read_control_positions(
                    cur,
                    end,
                    dims=data_type == DataType.POSITIONED_ITEM_POSITION_WITH_DIMENSIONS,
                )
            else:
                self._warn(f"unhandled event-sequence type {DataType.name(data_type)}")

        elif frame_type == FrameType.RACE_LATEST:
            if data_type == DataType.STARTSTOPTIMES:
                self._read_start_stop(cur)
            elif data_type == DataType.ROUTE:
                while cur.offset < end:
                    self._read_route(cur)
            elif data_type == DataType.CONTROLSPASSED:
                self._read_control_passings(cur, end)
            elif data_type == DataType.MANEUVER:
                self._read_maneuvers(cur, end)
            elif data_type == DataType.LATESTMESSAGE:
                pass  # opaque
            else:
                self._warn(f"unhandled race-latest type {DataType.name(data_type)}")

        return data_type

    # -- record readers ----------------------------------------------------

    def _read_seq_and_time(self, cur: _Cursor) -> tuple[int, int, int]:
        """Read the flag byte then the sequence number and timestamp."""
        flag = cur.uint8()
        if flag in (1, 3):
            seq = cur.int32() + _INT32_OFFSET
        else:
            seq = cur.int64()
        if flag in (2, 3):
            ts = (cur.int32() + _INT32_OFFSET) * 1000
        else:
            ts = cur.int64()
        return flag, seq, ts

    def _read_position_body(
        self, cur: _Cursor, uuid: str, ts: int, seq: int, dims: bool, read_m: bool
    ) -> Position:
        ptype = cur.uint8() if dims else -1
        pos = Position(
            uuid=uuid,
            timestamp=ts,
            sequence=seq,
            position_type=ptype,
            longitude=cur.int32() / _COORD_SCALE,
            latitude=cur.int32() / _COORD_SCALE,
            height=cur.float32(),
            speed=cur.int16() / 10.0,
            direction=cur.int16() / 10.0,
        )

        if not dims:
            if read_m:
                pos.m = cur.float64()
            return pos

        declared = 0
        consumed = 0
        if ptype & PositionFlag.TRUE_HEADING:
            pos.true_heading = cur.int16() / 10.0
            consumed += 2
        if ptype & PositionFlag.M:
            pos.m = cur.float64()
            consumed += 8
        if ptype & PositionFlag.RTK_STATUS:
            pos.rtk_status = cur.uint8()
            consumed += 1
        if ptype & PositionFlag.HACC:
            pos.hacc = cur.int32()
            consumed += 4
        if ptype & PositionFlag.DTL:
            pos.dtl = cur.float64()
            consumed += 8
        if ptype & PositionFlag.IS_CLEAR:
            pos.is_clear = cur.boolean()
            consumed += 1
        if ptype & PositionFlag.MESSAGE_SIZE:
            declared = cur.int16()
            consumed += 2
        if declared > consumed:
            cur.skip(declared - consumed)  # forward compatibility
        return pos

    def _read_competitor_positions(
        self, cur: _Cursor, end: int, read_m: bool, dims: bool
    ) -> None:
        cur.skip(32)  # four int64s
        while cur.offset < end:
            start = cur.offset
            length = cur.int32()
            _flag, seq, ts = self._read_seq_and_time(cur)
            uuid = cur.uuid()
            pos = self._read_position_body(cur, uuid, ts, seq, dims, read_m)
            self.race.competitor_positions.append(pos)
            # `length` counts the bytes after the length field itself.
            expected = start + 4 + length
            if cur.offset != expected:
                self._warn(
                    f"competitor record at {start}: read {cur.offset - start - 4} "
                    f"bytes, header declared {length}"
                )
                cur.offset = expected

    def _read_control_positions(self, cur: _Cursor, end: int, dims: bool) -> None:
        cur.skip(32)
        while cur.offset < end:
            start = cur.offset
            length = cur.int32()
            _flag, seq, ts = self._read_seq_and_time(cur)
            uuid = cur.uuid()
            point_index = cur.int32()
            pos = self._read_position_body(cur, uuid, ts, seq, dims, read_m=False)
            pos.point_index = point_index
            self.race.mark_positions.append(pos)
            expected = start + 4 + length
            if cur.offset != expected:
                self._warn(
                    f"mark record at {start}: read {cur.offset - start - 4} "
                    f"bytes, header declared {length}"
                )
                cur.offset = expected

    def _read_control_passings(self, cur: _Cursor, end: int) -> None:
        while cur.offset < end:
            length = cur.int32()
            competitor = cur.uuid()
            cur.int64()
            count = (length - 16 - 8) // 24
            for _ in range(count):
                control = cur.uuid()
                ts = cur.int64()
                self.race.control_passings.append(
                    ControlPassing(competitor, control, ts)
                )

    def _read_maneuvers(self, cur: _Cursor, end: int) -> None:
        while cur.offset < end:
            length = cur.int32()
            competitor = cur.uuid()
            cur.int64()
            count = (length - 16 - 8) // 16
            for _ in range(count):
                ts = cur.int64()
                a = cur.int32()
                b = cur.int32()
                self.race.maneuvers.append(Maneuver(competitor, ts, a, b))

    def _read_start_stop(self, cur: _Cursor) -> None:
        cur.int32()
        uuid = cur.uuid()
        self.race.start_stop_times.append(
            (uuid, cur.int64(), cur.int64(), cur.int64())
        )

    def _read_route(self, cur: _Cursor) -> None:
        length = cur.int32()
        route_uuid = cur.uuid()
        cur.int64()
        count = (length - 24) // 16
        self.race.routes.append((route_uuid, [cur.uuid() for _ in range(count)]))

    # -- misc --------------------------------------------------------------

    def _warn(self, message: str) -> None:
        if self.strict:
            raise ValueError(message)
        self.warnings.append(message)


def read_mtb(path: str, strict: bool = False) -> Race:
    """Read a ``.mtb`` file and return the parsed :class:`Race`."""
    with open(path, "rb") as fh:
        reader = MtbReader(fh.read(), strict=strict)
    race = reader.read()
    race.warnings = reader.warnings  # type: ignore[attr-defined]
    return race


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _main() -> None:
    import argparse
    import csv
    import datetime as dt

    ap = argparse.ArgumentParser(description="Read a TracTrac .mtb file.")
    ap.add_argument("path")
    ap.add_argument("--csv", help="write competitor fixes to this CSV")
    ap.add_argument("--csv-marks", help="write mark fixes to this CSV")
    args = ap.parse_args()

    race = read_mtb(args.path)

    print(f"{args.path}\n")
    print("frames")
    for offset, ftype, dtype, size in race.frames:
        print(
            f"  @{offset:<9} frame={ftype:<2} size={size:<8} {DataType.name(dtype)}"
        )

    def span(rows):
        if not rows:
            return "-"
        lo = min(r.timestamp for r in rows)
        hi = max(r.timestamp for r in rows)
        f = "%Y-%m-%d %H:%M:%S"
        return (
            f"{dt.datetime.fromtimestamp(lo/1000, dt.timezone.utc):{f}} .. "
            f"{dt.datetime.fromtimestamp(hi/1000, dt.timezone.utc):{f}} UTC"
        )

    cp, mp = race.competitor_positions, race.mark_positions
    print(f"\ncompetitor fixes : {len(cp):>8}  {len({p.uuid for p in cp})} boats")
    print(f"  time span      : {span(cp)}")
    if cp:
        print(
            f"  bbox           : lat {min(p.latitude for p in cp):.5f}..{max(p.latitude for p in cp):.5f}"
            f"  lon {min(p.longitude for p in cp):.5f}..{max(p.longitude for p in cp):.5f}"
        )
        sp = [p.speed for p in cp if p.speed is not None]
        print(f"  speed          : {min(sp):.1f}..{max(sp):.1f} (mean {sum(sp)/len(sp):.2f})")
    print(f"mark fixes       : {len(mp):>8}  {len({p.uuid for p in mp})} marks")
    print(f"control passings : {len(race.control_passings):>8}")
    print(f"maneuvers        : {len(race.maneuvers):>8}")
    print(f"routes           : {len(race.routes):>8}")

    warnings = getattr(race, "warnings", [])
    if warnings:
        print(f"\nwarnings ({len(warnings)}):")
        for w in warnings[:10]:
            print("  ", w)

    for target, rows in ((args.csv, cp), (args.csv_marks, mp)):
        if not target or not rows:
            continue
        cols = list(rows[0].__dict__.keys())
        with open(target, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=cols)
            writer.writeheader()
            for r in rows:
                writer.writerow(r.__dict__)
        print(f"\nwrote {len(rows)} rows to {target}")


if __name__ == "__main__":
    _main()
