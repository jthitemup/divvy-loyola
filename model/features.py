"""
Shared feature code for the empty-risk model (Layer 3).

Used by BOTH the training notebook (notebooks/03_empty_risk_model.ipynb) and the live
scorer (model/predict.py), so the model sees features built exactly the same way when
it learns and when it predicts. Different code in the two places is a classic source of
models that test well and fail live.
"""
import glob
import numpy as np
import pandas as pd

TZ = "America/Chicago"
HOLIDAYS = pd.to_datetime(["2026-06-19", "2026-07-03", "2026-07-04", "2026-09-07", "2026-10-12",
                           "2026-11-26", "2026-11-27", "2026-12-24", "2026-12-25"]).date
NOT_DOCKS = "Public Rack|Test|STAFF|Warehouse"

FEATURES = [
    "bikes", "ebikes", "docks", "capacity", "fill", "disabled",
    "chg_15", "chg_30", "chg_60",
    "h", "dow", "off_day",
    "dep_avg", "arr_avg", "net_avg", "dep_avg_next", "arr_avg_next",
]


def load_snapshots(data_dir, days=None):
    """All saved snapshots for real docking stations, with names and capacity attached.
    days: only read the most recent N daily files (the live scorer needs just the last hour)."""
    files = sorted(glob.glob(f"{data_dir}/station_status/*.csv.gz"))
    if days:
        files = files[-days:]
    s = pd.concat([pd.read_csv(f, dtype={"station_id": str}) for f in files], ignore_index=True)
    s = s.drop_duplicates(["snapshot_utc", "station_id"])
    info = pd.read_csv(f"{data_dir}/station_information.csv", dtype={"station_id": str, "short_name": str})
    d = s.merge(info[["station_id", "name", "capacity", "lat", "lon"]], on="station_id", how="inner")
    # Public Racks and test/staff stations have no docks: "empty" means nothing there. Drop them.
    d = d[~d.name.str.contains(NOT_DOCKS, case=False, na=True) & (d.capacity >= 5)]
    d["t"] = pd.to_datetime(d.snapshot_utc, utc=True)
    return d.sort_values(["station_id", "t"]).reset_index(drop=True)


def build_features(d, profile):
    """Add model features to a snapshot table. profile = station_profile.csv.gz from Layer 1."""
    d = d.copy()
    d["bikes"] = d.num_bikes_available
    d["ebikes"] = d.num_ebikes_available
    d["docks"] = d.num_docks_available
    d["disabled"] = d.num_bikes_disabled
    d["fill"] = d.bikes / d.capacity.clip(lower=1)

    # How fast the station has been gaining or losing bikes: compare with 15, 30, 60 minutes ago.
    # Joined on exact times, so a missing snapshot gives a blank (the model handles blanks), never a wrong value.
    base = d[["station_id", "t", "bikes"]]
    for m in (15, 30, 60):
        past = base.assign(t=base.t + pd.Timedelta(minutes=m)).rename(columns={"bikes": f"_b{m}"})
        d = d.merge(past, on=["station_id", "t"], how="left")
        d[f"chg_{m}"] = d.bikes - d[f"_b{m}"]
        d = d.drop(columns=f"_b{m}")

    # Calendar in Chicago time (trip-history habits are in local time too).
    local = d.t.dt.tz_convert(TZ)
    d["h"] = local.dt.hour
    d["dow"] = local.dt.dayofweek
    d["off_day"] = ((d.dow >= 5) | local.dt.date.isin(HOLIDAYS)).astype(int)
    d["day_type"] = np.where(d.off_day == 1, "off", "work")

    # Station habits from Layer 1 (June to October trips): usual bikes out and in, this hour and next.
    p = profile[["station", "h", "day_type", "dep_avg", "arr_avg"]]
    d = d.merge(p.rename(columns={"station": "name"}), on=["name", "h", "day_type"], how="left")
    nxt = p.assign(h=(p.h - 1) % 24).rename(columns={"station": "name", "dep_avg": "dep_avg_next", "arr_avg": "arr_avg_next"})
    d = d.merge(nxt, on=["name", "h", "day_type"], how="left")
    d["net_avg"] = d.arr_avg - d.dep_avg
    return d


def add_label(d, minutes=30):
    """Target: does the station have 0 bikes `minutes` later? Only rows with that exact future snapshot are kept."""
    fut = d[["station_id", "t", "bikes"]].assign(t=lambda x: x.t - pd.Timedelta(minutes=minutes))
    fut = fut.rename(columns={"bikes": "bikes_future"})
    d = d.merge(fut, on=["station_id", "t"], how="inner")
    d["empty_future"] = (d.bikes_future == 0).astype(int)
    return d
