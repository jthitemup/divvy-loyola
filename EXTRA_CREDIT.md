# Extra credit claims

Each item below is live and can be checked on Dec 1, 2026. Links go straight to the proof.

| # | Extra | Points | Proof | How to check in under a minute |
|---|---|---|---|---|
| 1 | **Host it live** | 25 | https://jthitemup.github.io/divvy-loyola/ | Open it on any phone or computer. No login. |
| 2 | **Live data** on a schedule | 100 | [Collector runs](https://github.com/jthitemup/divvy-loyola/actions/workflows/collect.yml) · [snapshot commits](https://github.com/jthitemup/divvy-loyola/commits/main) · [data folder](https://github.com/jthitemup/divvy-loyola/tree/main/data/station_status) | The app's "Updated" time is within 15 minutes of now. The commit list shows a new "Snapshot" every 15 minutes since Nov 18, 2026, pulled automatically from Divvy's live GBFS API by GitHub Actions (no laptop involved). |
| 3 | **RSS feed** | 25 | https://jthitemup.github.io/divvy-loyola/feed.xml | Open it, or add it to any RSS reader. A new item is written every 15 minutes listing stations near Loyola that are empty or at high risk. |
| 4 | **Notifications through another app: Discord** | 25 | [Join the alerts channel](https://discord.gg/QPs29s6hkc) · [screenshot of a live post](docs/img/discord_alert_proof.png) · code: [`send_discord` in model/predict.py](model/predict.py) | Alerts post automatically when a station within 1.5 km of campus that still has bikes newly reaches a 20%+ chance of being empty within 30 minutes (6 AM to 10 PM). |
| 5 | **Predictive model, binary classifier** | 50 | [notebooks/03_empty_risk_model.ipynb](notebooks/03_empty_risk_model.ipynb) · [test results JSON](model/artifacts/empty_risk_meta.json) | Trained gradient-boosted classifier (not hand-written rules) predicting "will this station have 0 bikes in 30 minutes?" Trained Nov 18 to 26, evaluated on held-out Nov 27 to 30 (396,096 rows): ROC AUC 0.997 vs 0.962 and 0.992 for two simple rules; on stations that still have bikes, average precision 0.131 vs 0.035 for the best rule. It powers the app's risk percentages live. |
| 6 | **Predictive model, multivariate / non-binary** | 100 | [notebooks/02_demand_model.ipynb](notebooks/02_demand_model.ipynb) · [test results JSON](model/artifacts/demand_meta.json) | Two trained Poisson gradient-boosting regressors that predict a **number** (bikes taken out, bikes returned per station per hour) from **9 input variables** (hour, day, weekend, holiday, temperature, rain, wind, station's usual departures and arrivals), trained on 3.1 million station-hours (June 1 to Oct 17, 2026) and evaluated on held-out Oct 18 to 31: average error 0.617 vs 0.635 for the station-average baseline (bikes out), 0.597 vs 0.618 (bikes returned). Its station habits feed the binary model. |
| 7 | **Professional GitHub repo** | 50 | https://github.com/jthitemup/divvy-loyola | README with screenshots, architecture diagram, results, setup steps and data sources; [MIT license](LICENSE); organized folders; notebooks open in Colab with one click. |

**Total claimed: 375 points.**

## Discord proof

![Divvy Loyola bot posting station risk alerts in our Discord channel, Nov 30, 2026](docs/img/discord_alert_proof.png)

## Not claimed
Back-end API service, database, real users, email, SMS, and app-store listings. We chose depth on the two models and live data instead.

## Privacy
A [privacy policy](https://jthitemup.github.io/divvy-loyola/privacy.html) is posted: the app has no accounts, cookies or tracking.
