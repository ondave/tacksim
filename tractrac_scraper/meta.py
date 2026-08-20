"""
Metadata companion for :mod:`tractrac_scraper.mtb`.

A TracTrac export is two files: the binary ``.mtb`` track data, which carries
only UUIDs, and a ``meta.json`` describing what those UUIDs mean. This module
loads the JSON and joins it to a parsed :class:`~tractrac_mtb.Race`.

Two UUID namespaces
-------------------
This is the one thing that will trip you up. They are *different keys* and they
do not overlap:

* **Positioned items** — the physical objects that report a GPS position
  (committee vessel, pin, each buoy). ``Race.mark_positions`` is keyed by these.
* **Map items** — the logical course marks (start line, mark 1, gate 3, finish).
  A map item owns one positioned item, or two if it is a line or gate. The
  course ``route`` and ``Race.control_passings`` are keyed by these.

So a gate rounding is one passing of one *map item*, while the gate's two buoys
are two separate *positioned items* with their own position streams.

Usage::

    from tractrac_meta import load
    race, meta = load("data.mtb", "meta.json")

    meta.race_name                      # 'R1 ILCA 6 Yellow'
    meta.course_summary()               # 'ST -> M1 -> Ma -> G3 -> Ma -> G3 -> FN'
    meta.competitor_name(uuid)          # 'Alex Stainton'

    df    = fixes_dataframe(race, meta)     # fixes + name/sail/class
    marks = marks_dataframe(race, meta)     # mark fixes + mark names
    legs  = leg_splits(race, meta)          # per-competitor leg times
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional

from .mtb import Race, read_mtb

__all__ = [
    "Competitor",
    "PositionedItem",
    "MapItem",
    "Meta",
    "load",
    "fixes_dataframe",
    "marks_dataframe",
    "leg_splits",
]


@dataclass
class Competitor:
    uuid: str
    name: Optional[str] = None
    sail_number: Optional[str] = None  # 'nameShort', e.g. 'GBR 213658'
    class_name: Optional[str] = None
    class_id: Optional[str] = None
    nationality: Optional[str] = None
    handicap: Optional[float] = None
    non_competing: bool = False
    status: Optional[str] = None
    color: Optional[str] = None


@dataclass
class PositionedItem:
    """A physical object that reports a position."""

    uuid: str
    name: Optional[str] = None
    map_item_uuid: Optional[str] = None
    map_item_short: Optional[str] = None
    map_item_name: Optional[str] = None
    course_area: Optional[str] = None
    is_static: bool = False


@dataclass
class MapItem:
    """A logical course mark. Has two positioned items when it is a line/gate."""

    uuid: str
    short_name: Optional[str] = None
    name: Optional[str] = None
    has_two_points: bool = False
    positioned_item_uuids: list[str] = field(default_factory=list)


@dataclass
class Meta:
    event_name: Optional[str] = None
    event_id: Optional[str] = None
    race_name: Optional[str] = None
    race_id: Optional[str] = None
    race_start_time: Optional[str] = None
    tracking_start_time: Optional[str] = None
    tracking_end_time: Optional[str] = None
    timezone: Optional[str] = None
    competitors: dict[str, Competitor] = field(default_factory=dict)
    positioned_items: dict[str, PositionedItem] = field(default_factory=dict)
    map_items: dict[str, MapItem] = field(default_factory=dict)
    route: list[str] = field(default_factory=list)
    """Ordered map-item UUIDs. Repeats are real — they are extra laps."""
    classes: dict[str, str] = field(default_factory=dict)
    parameters: dict[str, Any] = field(default_factory=dict)
    raw: dict = field(default_factory=dict, repr=False)

    # -- construction ------------------------------------------------------

    @classmethod
    def from_json(cls, path: str) -> "Meta":
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        return cls.from_dict(d)

    @classmethod
    def from_dict(cls, d: dict) -> "Meta":
        classes = {k: v.get("Name") for k, v in (d.get("classes") or {}).items()}

        competitors: dict[str, Competitor] = {}
        for uuid, c in (d.get("competitors") or {}).items():
            handicap = c.get("handicap")
            try:
                handicap = float(handicap) if handicap is not None else None
            except (TypeError, ValueError):
                handicap = None
            competitors[uuid] = Competitor(
                uuid=uuid,
                name=c.get("name"),
                sail_number=c.get("nameShort"),
                class_id=c.get("classId"),
                class_name=classes.get(c.get("classId")),
                nationality=c.get("nationality"),
                handicap=handicap,
                non_competing=bool(c.get("nonCompeting")),
                status=c.get("status"),
                color=c.get("color"),
            )

        map_items: dict[str, MapItem] = {}
        positioned_items: dict[str, PositionedItem] = {}
        for m in d.get("mapItems") or []:
            uuid = m.get("uuid")
            pis = m.get("positionedItems") or []
            item = MapItem(
                uuid=uuid,
                short_name=(m.get("shortName") or "").strip() or None,
                name=(m.get("name") or "").strip() or None,
                has_two_points=bool(m.get("hasTwoPoints")),
                positioned_item_uuids=[p.get("uuid") for p in pis],
            )
            # mapItems repeats across laps; keep the first definition.
            map_items.setdefault(uuid, item)
            for p in pis:
                positioned_items.setdefault(
                    p.get("uuid"),
                    PositionedItem(
                        uuid=p.get("uuid"),
                        name=(p.get("name") or "").strip() or None,
                        map_item_uuid=uuid,
                        map_item_short=item.short_name,
                        map_item_name=item.name,
                        course_area=(p.get("courseArea") or "").strip() or None,
                        is_static=bool(p.get("isStatic")),
                    ),
                )

        routes = d.get("routes") or {}
        default_uuid = d.get("raceDefaultRouteUUID")
        route_obj = routes.get(default_uuid) or (
            next(iter(routes.values())) if routes else {}
        )

        return cls(
            event_name=d.get("eventName"),
            event_id=d.get("eventId"),
            race_name=d.get("raceName"),
            race_id=d.get("raceId"),
            race_start_time=d.get("raceStartTime"),
            tracking_start_time=d.get("raceTrackingStartTime"),
            tracking_end_time=d.get("raceTrackingEndTime"),
            timezone=d.get("raceTimeZone") or d.get("eventTimezone"),
            competitors=competitors,
            positioned_items=positioned_items,
            map_items=map_items,
            route=list(route_obj.get("control_points") or []),
            classes=classes,
            parameters=d.get("parameters") or {},
            raw=d,
        )

    # -- lookups -----------------------------------------------------------

    def competitor_name(self, uuid: str) -> Optional[str]:
        c = self.competitors.get(uuid)
        return c.name if c else None

    def mark_label(self, positioned_item_uuid: str) -> Optional[str]:
        p = self.positioned_items.get(positioned_item_uuid)
        return p.name if p else None

    def course_summary(self) -> str:
        return " -> ".join(
            (self.map_items.get(u).short_name if u in self.map_items else "?") or "?"
            for u in self.route
        )

    def describe(self) -> str:
        lines = [
            f"event   : {self.event_name}",
            f"race    : {self.race_name}",
            f"start   : {self.race_start_time}  (tracking {self.tracking_start_time}"
            f" .. {self.tracking_end_time})",
            f"course  : {self.course_summary()}",
            f"entries : {len(self.competitors)}"
            f"  ({sum(1 for c in self.competitors.values() if c.non_competing)} non-competing)",
        ]
        by_class: dict[Optional[str], int] = {}
        for c in self.competitors.values():
            by_class[c.class_name] = by_class.get(c.class_name, 0) + 1
        lines.append(
            "classes : "
            + ", ".join(f"{k or 'unknown'} x{v}" for k, v in sorted(by_class.items(), key=lambda kv: str(kv[0])))
        )
        lines.append(
            "marks   : "
            + ", ".join(
                f"{p.name} [{p.map_item_short}]" for p in self.positioned_items.values()
            )
        )
        return "\n".join(lines)


def load(mtb_path: str, meta_path: str) -> tuple[Race, Meta]:
    """Read both files and return the parsed race and its metadata."""
    return read_mtb(mtb_path), Meta.from_json(meta_path)


# --------------------------------------------------------------------------
# Joined views
# --------------------------------------------------------------------------


def fixes_dataframe(race: Race, meta: Meta):
    """Competitor fixes with name, sail number and class attached."""
    import pandas as pd

    df = pd.DataFrame([p.__dict__ for p in race.competitor_positions])
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df["speed_kn"] = df["speed"] / 1.852
    info = {
        u: (c.name, c.sail_number, c.class_name, c.non_competing)
        for u, c in meta.competitors.items()
    }
    df[["name", "sail", "boat_class", "non_competing"]] = [
        info.get(u, (None, None, None, None)) for u in df["uuid"]
    ]
    return df.sort_values(["uuid", "timestamp"]).reset_index(drop=True)


def marks_dataframe(race: Race, meta: Meta):
    """Mark fixes with the buoy name and its parent course mark attached."""
    import pandas as pd

    df = pd.DataFrame([p.__dict__ for p in race.mark_positions])
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    info = {
        u: (p.name, p.map_item_short, p.map_item_name)
        for u, p in meta.positioned_items.items()
    }
    df[["mark", "mark_short", "course_mark"]] = [
        info.get(u, (None, None, None)) for u in df["uuid"]
    ]
    return df.sort_values(["uuid", "timestamp"]).reset_index(drop=True)


def leg_splits(race: Race, meta: Meta):
    """Per-competitor mark passings with leg elapsed times.

    Returns one row per passing: the mark, the time, the elapsed time on the leg
    that ended there, and the leg index. This is the cheapest route to beat and
    run times, and to a per-leg finishing order.
    """
    import pandas as pd

    rows = []
    by_comp: dict[str, list] = {}
    for cp in race.control_passings:
        by_comp.setdefault(cp.competitor_uuid, []).append(cp)

    for uuid, passings in by_comp.items():
        passings.sort(key=lambda c: c.timestamp)
        comp = meta.competitors.get(uuid)
        prev = None
        for i, cp in enumerate(passings):
            mi = meta.map_items.get(cp.control_uuid)
            rows.append(
                {
                    "uuid": uuid,
                    "name": comp.name if comp else None,
                    "sail": comp.sail_number if comp else None,
                    "boat_class": comp.class_name if comp else None,
                    "leg": i,
                    "mark": mi.short_name if mi else None,
                    "mark_name": mi.name if mi else None,
                    "timestamp": cp.timestamp,
                    "time": pd.to_datetime(cp.timestamp, unit="ms", utc=True),
                    "leg_seconds": None if prev is None else (cp.timestamp - prev) / 1000,
                }
            )
            prev = cp.timestamp

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # rank within each (leg, mark) by passing time
    df["leg_position"] = df.groupby(["leg", "mark"])["timestamp"].rank(method="min").astype(int)
    return df.sort_values(["leg", "timestamp"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Join a .mtb file with its meta.json.")
    ap.add_argument("mtb")
    ap.add_argument("meta")
    ap.add_argument("--out-prefix", help="write <prefix>_fixes/_marks/_legs .csv")
    args = ap.parse_args()

    race, meta = load(args.mtb, args.meta)
    print(meta.describe())

    fixes = fixes_dataframe(race, meta)
    marks = marks_dataframe(race, meta)
    legs = leg_splits(race, meta)

    print(f"\nfixes {len(fixes)}  marks {len(marks)}  passings {len(legs)}")
    if not legs.empty:
        print("\npassings per mark:")
        print(legs.groupby("mark").size().to_string())
        finish = legs[legs["mark"] == "FN"].nsmallest(5, "timestamp")
        if not finish.empty:
            print("\nfirst 5 finishers:")
            for _, r in finish.iterrows():
                print(f"  {r['leg_position']:>2}. {r['sail']:<12} {r['name']}")

    if args.out_prefix:
        fixes.to_csv(f"{args.out_prefix}_fixes.csv", index=False)
        marks.to_csv(f"{args.out_prefix}_marks.csv", index=False)
        legs.to_csv(f"{args.out_prefix}_legs.csv", index=False)
        print(f"\nwrote {args.out_prefix}_fixes/_marks/_legs .csv")


if __name__ == "__main__":
    _main()
