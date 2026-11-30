"""
Live scorer. Runs right after every 15-minute snapshot (see .github/workflows/collect.yml).

1. Loads the latest snapshots and builds the same features the model was trained on (model/features.py).
2. Scores every docking station within ~3 km of Loyola's Lake Shore Campus with the empty-risk model.
3. Writes what the app reads:      docs/data/live.json
4. Writes the RSS feed:             docs/feed.xml
5. Sends Discord alerts if the DISCORD_WEBHOOK secret is set (only when a station newly crosses the alert threshold).
"""
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone
from email.utils import format_datetime
from pathlib import Path
from xml.sax.saxutils import escape

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
from features import FEATURES, TZ, build_features, load_snapshots  # noqa: E402

ART = ROOT / "model" / "artifacts"
DOCS = ROOT / "docs"
OUT = DOCS / "data"
SITE = "https://jthitemup.github.io/divvy-loyola/"

LSC = (41.99922, -87.65796)   # Loyola Lake Shore Campus, 1032 W Sheridan Rd (latlong.net)
RADIUS_KM = 3.0
ALERT_AT = 0.20               # notebook 03: at 0.2, about 1 in 6 warnings is right vs 1 in 240 by chance
WALK_M_PER_MIN = 80           # ~3 mph walking pace
STREET_FACTOR = 1.3           # streets are longer than a straight line


def km(lat1, lon1, lat2, lon2):
    return np.hypot((lat2 - lat1) * 111.0, (lon2 - lon1) * 111.0 * np.cos(np.radians(lat1)))


def tier(p, bikes):
    if bikes == 0:
        return "empty"
    return "high" if p >= ALERT_AT else "medium" if p >= 0.05 else "low"


def main():
    model = joblib.load(ART / "empty_risk.joblib")
    meta = json.loads((ART / "empty_risk_meta.json").read_text())
    profile = pd.read_csv(ART / "station_profile.csv.gz")

    snaps = load_snapshots(ROOT / "data", days=2)
    snaps["km"] = km(LSC[0], LSC[1], snaps.lat, snaps.lon)
    snaps = snaps[snaps.km <= RADIUS_KM]
    feats = build_features(snaps, profile)
    now_t = feats.t.max()
    cur = feats[feats.t == now_t].copy()
    cur["risk"] = np.where(cur.is_renting == 1, model.predict_proba(cur[FEATURES])[:, 1], np.nan)

    # Last 6 hours of bike counts, for the station page's "recent" line.
    hist = snaps[snaps.t >= now_t - pd.Timedelta(hours=6)].pivot_table(index="t", columns="station_id",
                                                                       values="num_bikes_available")

    stations = []
    for r in cur.sort_values("km").itertuples():
        # Expected bikes over the next hour from the station's usual flow (Layer 1 habits), kept between 0 and capacity.
        net = 0.0 if pd.isna(r.net_avg) else float(r.net_avg)
        expected = [float(np.clip(r.bikes + net * m / 60, 0, r.capacity)) for m in (0, 15, 30, 45, 60)]
        h = hist[r.station_id].dropna() if r.station_id in hist else pd.Series(dtype=float)
        stations.append({
            "id": r.station_id, "name": r.name.strip(), "lat": round(r.lat, 5), "lon": round(r.lon, 5),
            "km": round(float(r.km), 2), "walk_min": int(round(r.km * 1000 * STREET_FACTOR / WALK_M_PER_MIN)),
            "bikes": int(r.bikes), "ebikes": int(r.ebikes), "docks": int(r.docks), "capacity": int(r.capacity),
            "renting": bool(r.is_renting), "risk": None if pd.isna(r.risk) else round(float(r.risk), 4),
            "tier": tier(r.risk, r.bikes) if r.is_renting else "closed",
            "expected_next_hour": [round(x, 1) for x in expected],
            "last_6h": [int(x) for x in h.values],
        })

    # Backup: nearest other station that is low risk with at least 3 bikes.
    for s in stations:
        ok = [o for o in stations if o["id"] != s["id"] and o["bikes"] >= 3 and o["tier"] == "low"]
        if ok:
            b = min(ok, key=lambda o: km(s["lat"], s["lon"], o["lat"], o["lon"]))
            extra = km(s["lat"], s["lon"], b["lat"], b["lon"]) * 1000 * STREET_FACTOR / WALK_M_PER_MIN
            s["backup"] = {"id": b["id"], "name": b["name"], "bikes": b["bikes"], "extra_walk_min": int(round(extra))}

    # Dockless e-bikes near campus from the same snapshot (the Check-in 2 surprise).
    fb_file = sorted((ROOT / "data" / "free_bikes").glob("*.csv.gz"))[-1]
    fb = pd.read_csv(fb_file)
    fb = fb[fb.snapshot_utc == fb.snapshot_utc.max()]
    fb = fb[(fb.is_reserved == 0) & (fb.is_disabled == 0)]
    fb_km = km(LSC[0], LSC[1], fb.lat, fb.lon)

    res = {r["method"] + " | " + r["group"]: r for r in meta["results"]}
    live = {
        "updated_utc": now_t.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "center": {"name": "Loyola Lake Shore Campus", "lat": LSC[0], "lon": LSC[1]},
        "dockless_ebikes": {"within_10_min_walk": int((fb_km * 1000 * STREET_FACTOR / WALK_M_PER_MIN <= 10).sum()),
                            "within_3_km": int((fb_km <= RADIUS_KM).sum())},
        "model": {"alert_threshold": ALERT_AT, "trained_through": meta["final_model_trained_through"],
                  "test_period": meta["test"],
                  "avg_precision_has_bikes": res["Our model | Stations that have bikes now"]["Avg precision"],
                  "avg_precision_rule": res["Rule: fewer bikes | Stations that have bikes now"]["Avg precision"],
                  "roc_auc": res["Our model | All stations"]["ROC AUC"]},
        "stations": stations,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "live.json").write_text(json.dumps(live, separators=(",", ":")))

    write_rss(stations, now_t)
    send_discord(stations, now_t)
    at_risk = sum(s["tier"] in ("high", "empty") for s in stations if s["km"] <= 1.5)
    print(f"{live['updated_utc']}: scored {len(stations)} stations near Loyola, {at_risk} empty or high risk within 1.5 km")


def local_label(t):
    return t.tz_convert(TZ).strftime("%a %b %-d, %-I:%M %p")


def write_rss(stations, now_t):
    """RSS 2.0 feed: one item per snapshot listing stations within 1.5 km that are empty or high risk.
    Keeps the last 24 items (6 hours) in docs/data/feed_items.json."""
    near = [s for s in stations if s["km"] <= 1.5 and s["renting"]]
    flagged = [s for s in near if s["tier"] in ("high", "empty")]
    if flagged:
        title = f"{len(flagged)} station(s) near Loyola empty or at high risk ({local_label(now_t)})"
        lines = [f"{s['name']}: {s['bikes']} bikes, {round(100 * s['risk'])}% chance empty in 30 min" for s in flagged]
    else:
        title = f"All clear near Loyola ({local_label(now_t)})"
        lines = [f"All {len(near)} stations within 1.5 km have bikes and low risk."]
    items_file = OUT / "feed_items.json"
    items = json.loads(items_file.read_text()) if items_file.exists() else []
    guid = now_t.strftime("%Y%m%dT%H%MZ")
    if not any(i["guid"] == guid for i in items):
        items.insert(0, {"guid": guid, "title": title, "body": " | ".join(lines),
                         "date": format_datetime(now_t.to_pydatetime())})
    items = items[:24]
    items_file.write_text(json.dumps(items, indent=1))
    xml = ['<?xml version="1.0" encoding="UTF-8"?>', '<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom"><channel>',
           "<title>Will There Be a Divvy Bike? (Loyola)</title>", f"<link>{SITE}</link>",
           f'<atom:link href="{SITE}feed.xml" rel="self" type="application/rss+xml"/>',
           "<description>Every 15 minutes: Divvy stations near Loyola's Lake Shore Campus that are empty or likely to run out within 30 minutes.</description>",
           f"<lastBuildDate>{format_datetime(now_t.to_pydatetime())}</lastBuildDate>"]
    for i in items:
        xml.append(f"<item><title>{escape(i['title'])}</title><link>{SITE}</link>"
                   f"<description>{escape(i['body'])}</description><pubDate>{i['date']}</pubDate>"
                   f'<guid isPermaLink="false">{i["guid"]}</guid></item>')
    xml.append("</channel></rss>")
    (DOCS / "feed.xml").write_text("\n".join(xml))


def send_discord(stations, now_t):
    """Post to Discord only when a station within 1.5 km NEWLY crosses the alert threshold, 6 AM to 10 PM Chicago time."""
    url = os.environ.get("DISCORD_WEBHOOK", "").strip()
    state_file = OUT / "alert_state.json"
    prev = set(json.loads(state_file.read_text())) if state_file.exists() else set()
    hot = {s["id"] for s in stations if s["km"] <= 1.5 and s["renting"] and s["bikes"] > 0 and s["tier"] == "high"}
    state_file.write_text(json.dumps(sorted(hot)))
    new = [s for s in stations if s["id"] in hot - prev]
    hour = now_t.tz_convert(TZ).hour
    if not url or not new or not (6 <= hour < 22):
        return
    lines = [f"**{s['name']}**: {s['bikes']} bike(s) left, **{round(100 * s['risk'])}%** chance it's empty in 30 min"
             + (f". Backup: {s['backup']['name']} ({s['backup']['bikes']} bikes, +{s['backup']['extra_walk_min']} min walk)"
                if s.get("backup") else "") for s in new]
    body = json.dumps({"username": "Divvy Loyola", "content": f"Heads up ({local_label(now_t)}):\n" + "\n".join(lines)
                       + f"\n{SITE}"}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", "User-Agent": "divvy-loyola"})
    try:
        urllib.request.urlopen(req, timeout=20)
        print(f"Discord: sent {len(new)} alert(s)")
    except Exception as e:
        print("Discord send failed:", e)


if __name__ == "__main__":
    main()
