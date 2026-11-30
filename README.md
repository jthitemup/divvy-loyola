# Will There Be a Divvy Bike? (Loyola)

**Live app: https://jthitemup.github.io/divvy-loyola/**

A phone-friendly web app that tells Loyola University Chicago riders, **before they leave**, the chance their Divvy station will be **empty 30 minutes from now**, plus the closest backup station and how many dockless e-bikes are nearby. It updates every 15 minutes from Divvy's live data.

Built by Jonathan Afari Takyi, Nick Zureikat, and Daniel Messeh for our data project (Fall 2026). Not affiliated with Divvy, Lyft, or the City of Chicago.

<p>
  <img src="docs/img/app_home.png" alt="Station list near Loyola with bikes, open docks, walking time and empty-risk badges" width="300">
  &nbsp;&nbsp;
  <img src="docs/img/app_station.png" alt="Station page with bikes now, chance of empty in 30 minutes, past and expected bikes chart, and a backup station" width="300">
</p>

## What it does and who it's for

**Who:** students, staff and commuters who ride Divvy to and from Loyola's Lake Shore Campus and the Red Line (Loyola, Granville, Thorndale).

**The problem:** the Divvy app shows how many bikes a station has *now*. It does not say whether they will still be there when you arrive. Our data shows stations near campus lose bikes fastest at 8 AM on weekdays.

**The app shows, for every docking station within about a 20-minute walk of campus:**
- bikes, e-bikes and open docks right now
- the **chance it has zero bikes in 30 minutes**, from a model trained on our own live snapshots
- bikes over the last 6 hours and expected over the next hour
- the nearest low-risk backup station and walking directions
- dockless e-bikes within a 10-minute walk

**Alerts:** an [RSS feed](https://jthitemup.github.io/divvy-loyola/feed.xml) and [Discord alerts](https://discord.gg/QPs29s6hkc) post whenever a station near campus that still has bikes reaches a 20%+ chance of running empty.

## How it works

```mermaid
flowchart LR
  A[Divvy live feed<br/>GBFS] -->|every 15 min| B[Collector<br/>GitHub Actions]
  B --> C[(Snapshots<br/>data/)]
  D[Divvy trip history<br/>Jun to Oct 2026] --> E[Demand model<br/>notebook 02]
  W[Hourly weather<br/>Open-Meteo] --> E
  E -->|station habits| F[Empty-risk model<br/>notebook 03]
  C --> F
  C --> G[Live scorer<br/>model/predict.py]
  F --> G
  G --> H[docs/data/live.json]
  G --> I[RSS feed]
  G --> J[Discord alerts]
  H --> K[Web app<br/>GitHub Pages]
```

1. **Collector** (`collector/collect.py`, `.github/workflows/collect.yml`): saves the bikes and docks at every Divvy station every 15 minutes, plus dockless e-bikes near Loyola. Each run lasts about 5.5 hours and starts the next one, because GitHub's own 15-minute schedule fired only twice in 18 hours when we tested it.
2. **Demand model, Layer 1** (`notebooks/02_demand_model.ipynb`): gradient-boosted trees predict bikes taken out and returned per station per hour from 4.0 million trips (June to October 2026), calendar and weather.
3. **Empty-risk model, Layer 3** (`notebooks/03_empty_risk_model.ipynb`): a classifier that predicts whether a station will have 0 bikes 30 minutes later, from current counts, recent change, time, and Layer 1's station habits. Trained on our live snapshots.
4. **Live scorer** (`model/predict.py`): runs after every snapshot and writes what the app reads, the RSS feed, and Discord alerts. Features are built by the same code used in training (`model/features.py`).

## Results (held-out data the models never saw)

**Empty-risk model**, trained Nov 18 to 26, tested Nov 27 to 30, 2026 (396,096 station snapshots):

| | Our model | Rule: "empty now means empty later" | Rule: "fewer bikes, more risk" |
|---|---|---|---|
| ROC AUC, all stations | **0.997** | 0.962 | 0.992 |
| Average precision, all stations | **0.966** | 0.866 | 0.889 |
| Average precision, stations that **still have bikes** | **0.131** | n/a | 0.035 |

The last row is the hard case and the one riders care about: only 0.42% of stations with bikes run out within 30 minutes, and the model finds them about 3.7 times better than the simple rule.

<img src="docs/img/risk_model_results.png" alt="Average precision for stations with bikes now: model 0.131 vs fewer-bikes rule 0.035" width="640">

**Demand model**, trained June 1 to Oct 17, tested Oct 18 to 31 (927 stations): average error per station-hour 0.617 bikes taken out vs 0.635 for each station's usual average (2.9% better), 0.597 vs 0.618 for bikes returned (3.3% better).

Full numbers, calibration and limits are in the notebooks.

## How to run it

**Use the app:** open https://jthitemup.github.io/divvy-loyola/ on any phone or computer. Nothing to install.

**Run the notebooks (no setup):** open in Google Colab and choose *Runtime > Run all*. Each downloads what it needs.
- [01: Explore September 2026 trips (Check-in 2)](https://colab.research.google.com/github/jthitemup/divvy-loyola/blob/main/notebooks/01_explore_september.ipynb)
- [02: Demand model](https://colab.research.google.com/github/jthitemup/divvy-loyola/blob/main/notebooks/02_demand_model.ipynb)
- [03: Empty-risk model](https://colab.research.google.com/github/jthitemup/divvy-loyola/blob/main/notebooks/03_empty_risk_model.ipynb)

**Run locally:**
```bash
git clone https://github.com/jthitemup/divvy-loyola && cd divvy-loyola
pip install -r model/requirements.txt
python collector/collect.py   # take one live snapshot
python model/predict.py       # score stations, write docs/data/live.json and docs/feed.xml
python -m http.server -d docs # then open http://localhost:8000
```

**Retrain:** GitHub *Actions* tab > *Train demand model* > *Run workflow* (Layer 1). Layer 3: run notebook 03 and commit `model/artifacts/`.

## Data sources

| Source | What we use | Terms |
|---|---|---|
| [Divvy live feed (GBFS)](https://gbfs.divvybikes.com/gbfs/gbfs.json) | Station status, station information, dockless bikes; saved every 15 min since Nov 17, 2026 | [Divvy Data License Agreement](https://www.divvybikes.com/data-license-agreement) |
| [Divvy trip history](https://divvy-tripdata.s3.amazonaws.com/index.html) | Trips June to October 2026 (4.0 million) | [Divvy Data License Agreement](https://www.divvybikes.com/data-license-agreement) |
| [Open-Meteo historical weather](https://open-meteo.com/) | Hourly temperature, rain, wind for Chicago | [CC BY 4.0](https://open-meteo.com/en/license) |

## Repository layout

```
collector/collect.py          live snapshot collector
model/features.py             features shared by training and live scoring
model/predict.py              live scorer: app data, RSS, Discord
model/artifacts/              trained models and their test results (JSON)
notebooks/01-03               analysis and model training, with comments
docs/                         the web app (GitHub Pages), privacy policy, RSS feed
data/                         live snapshots (gzipped CSV, one file per day)
.github/workflows/            collector (every 15 min) and training workflows
```

## Limits

- About two weeks of November snapshots (including Thanksgiving), with two 5.5-hour collector gaps on Nov 22 and 23. Winter riding is lower than the June to October trip history, so Layer 1 over-predicts late-fall demand; Layer 3, trained on November, absorbs most of that.
- No live weather input in the empty-risk model yet. Public Racks (no docks) are excluded; dockless e-bikes are counted, not forecast.
- The model's probabilities are reasonably but not perfectly calibrated (see notebook 03).

## Privacy, AI use, extra credit

- [Privacy policy](https://jthitemup.github.io/divvy-loyola/privacy.html): no accounts, cookies or tracking.
- [AI usage disclosure](AI_DISCLOSURE.md)
- [Extra credit claims with proof](EXTRA_CREDIT.md)

## License

[MIT](LICENSE)
