# tractrac_scraper

Read TracTrac race-tracking exports and collate them into a tidy dataset for
the tacksim work.

```python
from tractrac_scraper import load, fixes_dataframe, leg_splits

race, meta = load("data.mtb", "meta.json")
print(meta.describe())

fixes = fixes_dataframe(race, meta)   # every position fix, named
legs  = leg_splits(race, meta)        # mark passings and leg times
```

Batch:

```bash
python -m tractrac_scraper.convert ./races ./dataset --class-filter ILCA
```

## Status

| Component | State |
|---|---|
| `.mtb` binary format | **Fully decoded and validated** |
| `meta.json` join | Working |
| Batch conversion to tidy tables | Working |
| Bulk download from tractrac.com | **Blocked — see below** |

## On downloading in bulk

The endpoint behind the public events list,
`https://live.tractrac.com/rest-api/events/`, is **disallowed by TracTrac's
robots.txt**, and `/events-list` is a JavaScript application with no
server-rendered listing — so there is no way to enumerate events without
hitting that API.

`client.py` therefore honours `robots.txt` and refuses disallowed paths. It is
built to work properly the moment you have authorisation: it supports the
`apiToken` parameter the client bundle already expects, rate-limits per host,
and identifies itself honestly.

**Ask TracTrac for research access.** An authenticated API demonstrably exists.
For a project whose data workstream depends on this dataset, a documented bulk
export beats reverse-engineered endpoints that break on every front-end
redeploy — and it gets you the higher-rate logging that scraped viewer exports
may not include.

In the meantime the reader works on anything you can obtain legitimately:
exports TracTrac provide, files organisers share, or races you have rights to.

### What the download flow looks like once you have access

`getDataProviderURI` in the client bundle shows the `.mtb` URL is not built
from a template — it comes out of the race parameter set:

```
event JSON  ->  races  ->  race parameters  ->  {'all': '<...>.mtb',
                                                 'controls': ...,
                                                 'classes': {...}}
```

`extract_data_uris()` implements that selection. The event JSON service is at
`https://liveserver1.tractrac.com/events/{event_db}/jsonservice.php`, where
`event_db` looks like `event_20260723_ILCAUKOpen`.

## The `.mtb` format

Reverse-engineered from the `MultipleDataReader` worker bundle and validated
against a real file: all 80,034 records parsed with every declared record
length matching the bytes consumed, zero warnings.

Frames are `int32 size, int32 type`, then the payload. Competitor fixes are
46-byte records: length, a flag byte selecting 4- vs 8-byte sequence and
timestamp, competitor UUID, then position type, longitude and latitude as
`int32 / 1e7`, `float32` height, and `int16` speed and direction, both `/10`.
Four-byte timestamps are stored as `(int32 + 0x80000000) * 1000`.

Two details are not in the bundle and were measured:

* **`speed` is km/h.** Derived m/s over the decoded field gives a ratio of
  0.2777 against 0.2778 for km/h (n=68,020). `Position.speed_knots` converts.
* **`direction` is course over ground**, median absolute error 4.25° against
  the bearing between consecutive fixes (n=58,298).

### Two UUID namespaces

They do not overlap, and confusing them is the most likely source of a silent
join failure:

* **Positioned items** — physical objects reporting GPS (committee vessel, pin,
  each buoy). `Race.mark_positions` is keyed by these.
* **Map items** — logical course marks (start, mark 1, gate 3, finish). The
  route and `Race.control_passings` are keyed by these. A gate is one map item
  owning two positioned items.

## Things to check on any new file

* **Fix interval.** The ILCA UK Nationals sample logs at 3 s, not 1 Hz. Fine for
  tack cost and beat-scale work; too coarse for lane-scale wake structure, where
  a boat moves ~10 m between fixes. `races.median_fix_interval_s` reports it.
* **`position_type`.** Zero in the sample, meaning no true heading, RTK status
  or distance-to-line in that export. Heading is generally absent, which is why
  leeway has to be inferred from tacking angle over ground.
* **Control passings.** Present in the sample (321), giving mark roundings and
  therefore leg splits for free.
