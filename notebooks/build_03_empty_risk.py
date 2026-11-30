"""Generates notebooks/03_empty_risk_model.ipynb. Edit this file, then rerun it, to change the notebook."""
import nbformat as nbf
from pathlib import Path

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Empty-risk model: will this station have zero bikes in 30 minutes?
**Layer 3 of the predictor.** This is the model the app uses. It answers a yes/no question for every docking station,
every 15 minutes: *will it be empty 30 minutes from now?*, and outputs a probability.

**Training data:** our own live snapshots of every Divvy station, saved every 15 minutes by the collector since Nov 17, 2026.
**Inputs:** bikes and docks right now, how fast the count has been changing, time of day, day type, and each station's usual
flow from the Layer 1 trip-history profile (June to October).
**Test:** trained on Nov 17 to 26, graded only on Nov 27 to 30, which it never sees.

**Run it:** *Runtime > Run all*. In Colab it first downloads the project repository (data included).""")

md("## 1. Setup")
code('''import json, os, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn, joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, precision_score, recall_score

# Find the repo: inside it when run from GitHub or a clone; otherwise (Colab) download it.
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if not (ROOT / "data" / "station_status").exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/jthitemup/divvy-loyola"], check=True)
    ROOT = Path("divvy-loyola").resolve()
sys.path.insert(0, str(ROOT / "model"))
from features import load_snapshots, build_features, add_label, FEATURES  # shared with the live app

ART = ROOT / "model" / "artifacts"
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#898781", "#e1e0d9"
plt.rcParams.update({"figure.figsize": (9, 4.2), "figure.dpi": 110, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#c3c2b7", "axes.grid": True, "grid.color": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold", "axes.titlesize": 12,
    "axes.titlelocation": "left", "font.size": 10})
print("scikit-learn", sklearn.__version__)''')

md("""## 2. Load our live snapshots
`load_snapshots` keeps only real docking stations. Public Racks have no docks, so "empty" means nothing for them; in our first
snapshot they were 766 of the 871 "empty" stations and would have made the model look far better than it is.
We also keep only stations that are open for rentals.""")
code('''# Read every saved snapshot; load_snapshots drops Public Racks and test stations (see features.py).
snaps = load_snapshots(ROOT / "data")
# A station that is closed for rentals cannot be "empty" in the way a rider cares about, so we leave those rows out.
snaps = snaps[snaps.is_renting == 1]
times = pd.Series(sorted(snaps.t.unique()))
# Show any missing snapshots openly, so gaps are visible rather than silently filled.
gaps = times.diff()
print(f"{len(snaps):,} station snapshots | {snaps.station_id.nunique():,} docking stations | {len(times):,} snapshot times")
print(f"From {times.min():%b %d %H:%M} to {times.max():%b %d %H:%M} UTC")
print("Gaps longer than 15 minutes (before the Nov 18 collector fix):")
print(pd.DataFrame({"after": times[gaps > pd.Timedelta("16min")], "gap": gaps[gaps > pd.Timedelta("16min")]}).to_string(index=False))''')

md("""## 3. Features and the answer key
Each row is one station at one snapshot time. The answer key (`empty_future`) is whether that same station had 0 bikes in the
snapshot exactly 30 minutes later. Rows without that later snapshot are dropped rather than guessed.""")
code('''# Layer 1 output: each station's usual pickups and returns by hour, learned from June to October trips.
profile = pd.read_csv(ART / "station_profile.csv.gz")
# Same feature code the live app uses, so training and live predictions can never drift apart.
data = add_label(build_features(snaps, profile))
print(f"{len(data):,} labeled rows | empty 30 min later: {data.empty_future.mean():.2%}")
print(f"Stations matched to a Layer 1 trip-history profile: {data.dep_avg.notna().mean():.0%} of rows")
print("Features:", FEATURES)''')

md("""### How sticky is "empty"?
Before modeling, the simplest possible rules. If they already do well, the model has to earn its place.""")
code('''# Before any model: how often does each simple situation end up empty 30 minutes later?
for label, mask in [("empty now", data.bikes == 0), ("1 bike now", data.bikes == 1),
                    ("2 bikes now", data.bikes == 2), ("3+ bikes now", data.bikes >= 3)]:
    print(f"{label:12s}: {data.loc[mask, 'empty_future'].mean():6.1%} are empty 30 min later  ({mask.sum():,} rows)")''')
md("""An empty station is almost always still empty 30 minutes later, so "empty now means empty later" is a strong rule.
The hard, useful question is the other one: **which stations that still have bikes are about to run out?**
We grade the model on both.""")

md("""## 4. Train on Nov 17 to 26, test on Nov 27 to 30
A time split: everything after the cut is unseen. A random split would let the model peek at the future, because
snapshots 15 minutes apart are nearly identical.""")
code('''SPLIT = pd.Timestamp("2026-11-27 06:00", tz="UTC")  # midnight Nov 27, Chicago time
train, test = data[data.t < SPLIT], data[data.t >= SPLIT]
print(f"Train: {len(train):,} rows ({train.t.min():%b %d} to {train.t.max():%b %d})")
print(f"Test:  {len(test):,} rows ({test.t.min():%b %d} to {test.t.max():%b %d %H:%M} UTC)")

# Gradient-boosted trees: handles blanks (e.g. a missed snapshot) natively and captures interactions like
# "few bikes AND a busy commuter hour" without us hand-writing rules.
model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=63, random_state=0)
model.fit(train[FEATURES], train.empty_future)
# Probability of "empty in 30 minutes" for every held-out row.
p = model.predict_proba(test[FEATURES])[:, 1]
y = test.empty_future.values''')

md("""## 5. Does it beat the simple rules?
- **ROC AUC:** how well it ranks risky stations above safe ones (1.0 is perfect, 0.5 is a coin flip).
- **Average precision:** like AUC but focused on the rare "empty" cases; it drops fast when the model raises false alarms.
- **Brier score:** how close the probabilities are to what happened (lower is better).""")
code('''persist = (test.bikes == 0).astype(float).values   # rule 1: empty now -> empty later
low = (1 / (test.bikes + 1)).values                  # rule 2: fewer bikes -> more risk
has_bikes = (test.bikes > 0).values

# Both metrics only need a ranking score, so the simple rules can be scored the same way as the model.
def scores(y, s):
    return {"ROC AUC": roc_auc_score(y, s), "Avg precision": average_precision_score(y, s)}

rows = []
for name, s in [("Our model", p), ("Rule: empty now", persist), ("Rule: fewer bikes", low)]:
    rows.append({"group": "All stations", "method": name, **scores(y, s)})
for name, s in [("Our model", p), ("Rule: fewer bikes", low)]:
    rows.append({"group": "Stations that have bikes now", "method": name, **scores(y[has_bikes], s[has_bikes])})
results = pd.DataFrame(rows).round(4)
print(f"Brier score: model {brier_score_loss(y, p):.4f} vs 'empty now' rule {brier_score_loss(y, persist):.4f}")
print(f"Base rate among stations with bikes now: {y[has_bikes].mean():.2%} run out within 30 min")
results''')

code('''# Chart: the hard case. Among stations that still have bikes, how well does each method find the ones about to run out?
sub = results[results.group == "Stations that have bikes now"]
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.barh(sub.method, sub["Avg precision"], color=[BLUE if m == "Our model" else ORANGE for m in sub.method], height=0.5)
for i, v in enumerate(sub["Avg precision"]):
    ax.text(v, i, f"  {v:.3f}", va="center", fontsize=10, color=INK)
base = y[has_bikes].mean()
ax.axvline(base, color=MUTED, ls="--", lw=1)
ax.text(base, 0.5, f" random guess = {base:.3f}", color=MUTED, fontsize=9, va="center")
ax.set_xlim(0, sub["Avg precision"].max() * 1.35)
ax.grid(axis="y", visible=False)
ax.set_title("Stations with bikes now: finding the ones about to run out (avg. precision)")
ax.set_xlabel("Average precision on held-out Nov 27 to 30 (higher is better)")
plt.tight_layout(); plt.show()''')

md("""## 6. Can we trust the percentages?
The app shows "31% chance of empty". That number should come true about 31% of the time. We bucket predictions and compare
with what happened.""")
code('''# Group predictions into buckets and compare the average prediction with how often stations were really empty.
bins = [0, .02, .05, .1, .2, .4, .6, .8, .95, 1.0]
cal = (pd.DataFrame({"p": p, "y": y}).assign(bin=lambda x: pd.cut(x.p, bins, include_lowest=True))
       .groupby("bin", observed=True).agg(predicted=("p", "mean"), actual=("y", "mean"), n=("y", "size")))
fig, ax = plt.subplots(figsize=(5.2, 5))
ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1, label="Perfect")
ax.plot(cal.predicted, cal.actual, color=BLUE, lw=2, marker="o", ms=6, label="Our model")
ax.set_xlabel("Predicted chance of empty"); ax.set_ylabel("Share actually empty")
ax.set_title("Calibration, held-out days"); ax.legend(frameon=False, loc="upper left")
ax.grid(True)
plt.tight_layout(); plt.show()
cal.round(3)''')

md("""## 7. Choosing the alert threshold
For stations that have bikes now, how many warnings are right (precision) and how many real run-outs do we catch (recall)?""")
code('''# The app alerts above a threshold. Higher thresholds mean fewer but more reliable alerts; we report the trade-off.
th_rows = []
for th in [0.1, 0.2, 0.3, 0.4, 0.5]:
    flag = p[has_bikes] >= th
    th_rows.append({"threshold": th, "alerts": int(flag.sum()),
                    "precision": precision_score(y[has_bikes], flag, zero_division=0),
                    "recall": recall_score(y[has_bikes], flag, zero_division=0)})
pd.DataFrame(th_rows).round(3)''')

md("### What the model leans on")
code('''from sklearn.inspection import permutation_importance
sample = test.sample(min(150_000, len(test)), random_state=0)
imp = permutation_importance(model, sample[FEATURES], sample.empty_future, scoring="average_precision",
                             n_repeats=3, random_state=0)
importance = pd.Series(imp.importances_mean, index=FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.barh(importance.index, importance.values, color=BLUE, height=0.6)
ax.grid(axis="y", visible=False)
ax.set_title("Drop in average precision when each input is scrambled")
ax.set_xlabel("Drop in average precision (bigger = more important)")
plt.tight_layout(); plt.show()''')

md("""## 8. Save for the live app
Retrain on **all** labeled days so the live model uses everything we have; the scores above are the honest estimate.""")
code('''# Retrain on every labeled day for the live app (more data, more recent). The held-out scores above remain our honest estimate.
final = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=63, random_state=0)
final.fit(data[FEATURES], data.empty_future)
joblib.dump(final, ART / "empty_risk.joblib")
meta = {"target": "station has 0 bikes 30 minutes later", "features": FEATURES,
        "train": f"{train.t.min():%Y-%m-%d} to {train.t.max():%Y-%m-%d}", "test": f"{test.t.min():%Y-%m-%d} to {test.t.max():%Y-%m-%d}",
        "test_rows": int(len(test)), "base_rate_has_bikes": float(y[has_bikes].mean()),
        "brier_model": float(brier_score_loss(y, p)), "brier_empty_now_rule": float(brier_score_loss(y, persist)),
        "results": results.to_dict(orient="records"), "thresholds": pd.DataFrame(th_rows).round(4).to_dict(orient="records"),
        "final_model_trained_through": f"{data.t.max():%Y-%m-%d %H:%M} UTC", "sklearn_version": sklearn.__version__}
(ART / "empty_risk_meta.json").write_text(json.dumps(meta, indent=2))
print("Saved", ART / "empty_risk.joblib")''')

md("""## What this means
- The model beats both simple rules on days it never saw, most clearly on the hard case: stations that **still have bikes**
  but are about to run out. That is exactly the moment a rider needs a warning.
- Limits: two weeks of November data, including Thanksgiving; no weather input yet; Public Racks and dockless e-bikes are not
  scored (the app shows dockless e-bikes as a count instead). A station without a Layer 1 trip profile still gets a score,
  from its live counts alone.""")

nb = nbf.v4.new_notebook(); nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, Path(__file__).with_name("03_empty_risk_model.ipynb"))
print("written")
