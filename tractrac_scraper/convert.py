"""
Batch conversion: a directory of TracTrac exports into a tidy dataset.

Input layout — one directory per race, each holding the binary track file and
its metadata. Both naming conventions are recognised::

    races/
      20260723_ILCAUKOpen_R1_ILCA6_Yellow/
        data.mtb
        meta.json

A flat directory of ``<name>.mtb`` / ``<name>.json`` pairs also works.

Output — four tables, written as Parquet if ``pyarrow`` is available and CSV
otherwise:

``races.parquet``
    One row per race: event, race name, times, course, entry count, fix count.
``fixes.parquet``
    Every competitor position fix, with competitor name, sail number and class,
    plus ``race_id`` for joining.
``marks.parquet``
    Every mark position fix, with buoy and course-mark names.
``legs.parquet``
    Every mark passing, with leg elapsed time and position at that mark.

The competitor and mark UUIDs are stable within an event but not across events,
so always join on ``(race_id, uuid)``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterator, Optional

from .meta import Meta, fixes_dataframe, leg_splits, marks_dataframe
from .mtb import read_mtb

__all__ = ["RacePaths", "discover", "convert_directory"]


@dataclass
class RacePaths:
    mtb: str
    meta: str

    @property
    def stem(self) -> str:
        return os.path.splitext(os.path.basename(self.mtb))[0]


def discover(root: str) -> Iterator[RacePaths]:
    """Find ``.mtb`` files that have a metadata JSON beside them."""
    for dirpath, _dirnames, filenames in os.walk(root):
        mtbs = [f for f in filenames if f.lower().endswith(".mtb")]
        jsons = [f for f in filenames if f.lower().endswith(".json")]
        for mtb in mtbs:
            stem = os.path.splitext(mtb)[0]
            candidates = [
                f"{stem}.json",
                "meta.json",
                "metadata.json",
                f"{stem}_meta.json",
            ]
            match = next((c for c in candidates if c in jsons), None)
            if match is None and len(jsons) == 1:
                match = jsons[0]
            if match is None:
                continue
            yield RacePaths(
                mtb=os.path.join(dirpath, mtb), meta=os.path.join(dirpath, match)
            )


def _race_id(meta: Meta, paths: RacePaths) -> str:
    return meta.race_id or paths.stem


def convert_directory(
    root: str,
    out_dir: str,
    class_filter: Optional[str] = "ILCA",
    verbose: bool = True,
) -> dict:
    """Convert every race under ``root`` into tidy tables in ``out_dir``.

    ``class_filter`` keeps only races where at least one competitor's class name
    contains the string, case-insensitively. Pass ``None`` to keep everything.
    """
    import pandas as pd

    os.makedirs(out_dir, exist_ok=True)
    race_rows, fix_frames, mark_frames, leg_frames = [], [], [], []
    skipped: list[tuple[str, str]] = []

    for paths in sorted(discover(root), key=lambda p: p.mtb):
        try:
            meta = Meta.from_json(paths.meta)
        except Exception as exc:
            skipped.append((paths.mtb, f"metadata unreadable: {exc}"))
            continue

        classes = {c.class_name or "" for c in meta.competitors.values()}
        if class_filter and not any(
            class_filter.lower() in c.lower() for c in classes
        ):
            skipped.append((paths.mtb, f"class filter: {sorted(classes)}"))
            continue

        try:
            race = read_mtb(paths.mtb)
        except Exception as exc:
            skipped.append((paths.mtb, f"track file unreadable: {exc}"))
            continue

        warnings = getattr(race, "warnings", [])
        rid = _race_id(meta, paths)

        fixes = fixes_dataframe(race, meta)
        marks = marks_dataframe(race, meta)
        legs = leg_splits(race, meta)
        for frame in (fixes, marks, legs):
            if not frame.empty:
                frame.insert(0, "race_id", rid)

        race_rows.append(
            {
                "race_id": rid,
                "event_id": meta.event_id,
                "event_name": meta.event_name,
                "race_name": meta.race_name,
                "race_start_time": meta.race_start_time,
                "tracking_start_time": meta.tracking_start_time,
                "tracking_end_time": meta.tracking_end_time,
                "classes": ", ".join(sorted(c for c in classes if c)),
                "n_competitors": len(meta.competitors),
                "n_fixes": len(fixes),
                "n_marks": len(marks),
                "n_passings": len(legs),
                "course": meta.course_summary(),
                "median_fix_interval_s": _median_interval(fixes),
                "n_warnings": len(warnings),
                "source_mtb": os.path.relpath(paths.mtb, root),
            }
        )
        for target, frame in (
            (fix_frames, fixes),
            (mark_frames, marks),
            (leg_frames, legs),
        ):
            if not frame.empty:
                target.append(frame)

        if verbose:
            print(
                f"  {rid}  {meta.race_name!r}  {len(fixes)} fixes, "
                f"{len(meta.competitors)} boats"
                + (f"  [{len(warnings)} warnings]" if warnings else "")
            )

    tables = {
        "races": pd.DataFrame(race_rows),
        "fixes": pd.concat(fix_frames, ignore_index=True) if fix_frames else pd.DataFrame(),
        "marks": pd.concat(mark_frames, ignore_index=True) if mark_frames else pd.DataFrame(),
        "legs": pd.concat(leg_frames, ignore_index=True) if leg_frames else pd.DataFrame(),
    }

    for name, frame in tables.items():
        if frame.empty:
            continue
        try:
            path = os.path.join(out_dir, f"{name}.parquet")
            frame.to_parquet(path, index=False)
        except Exception:
            path = os.path.join(out_dir, f"{name}.csv")
            frame.to_csv(path, index=False)
        if verbose:
            print(f"wrote {len(frame):>8} rows -> {path}")

    if verbose and skipped:
        print(f"\nskipped {len(skipped)}:")
        for path, why in skipped[:20]:
            print(f"  {os.path.relpath(path, root)}: {why}")

    tables["skipped"] = skipped
    return tables


def _median_interval(fixes) -> Optional[float]:
    """Median seconds between consecutive fixes for one boat.

    Worth checking per race: 1 Hz is workable for lane-scale analysis, 3 s is
    not, and different events are logged at different rates.
    """
    if fixes.empty:
        return None
    one = fixes[fixes["uuid"] == fixes["uuid"].iloc[0]].sort_values("timestamp")
    if len(one) < 3:
        return None
    return float(one["timestamp"].diff().median() / 1000)


def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description="Convert a directory of TracTrac exports into tidy tables."
    )
    ap.add_argument("root", help="directory to search for .mtb + metadata pairs")
    ap.add_argument("out_dir", help="where to write the tables")
    ap.add_argument(
        "--class-filter",
        default="ILCA",
        help="keep races with this string in a class name (default ILCA; "
        "pass an empty string to keep all)",
    )
    args = ap.parse_args()
    convert_directory(args.root, args.out_dir, args.class_filter or None)


if __name__ == "__main__":
    _main()
