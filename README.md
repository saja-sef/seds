---
title: Paris 2024 Analytics and Medal Predictor
emoji: 🏅
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
---

# Paris 2024: Analytics and Medal Predictor

A Gradio app over the [Paris 2024 Olympic Summer Games dataset](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games),
with a medal prediction model tracked in Weights & Biases.

## Run it
Python 3.11 or newer.

```bash
pip install -r requirements.txt
python download_data.py      # or copy the CSVs listed below into data/
wandb login                  # paste the key from https://wandb.ai/authorize
python train.py --sweep 20
python app.py
```

CSVs used: athletes, medals, medallists, events, schedules, venues, nocs.

Public link without hosting: `GRADIO_SHARE=1 python app.py`
(PowerShell: `$env:GRADIO_SHARE="1"; python app.py`). Keep the computer and terminal running.

## Features
| Tab | Content |
|---|---|
| Sidebar | Country, sport and medal type filters |
| Overview | KPIs, medal donut, top 10 standings |
| Global & Continental | Choropleth, continent/country/sport hierarchy, grouped bars |
| Athletes | Search, profile card, age violins, gender charts |
| Arena & Schedule | Gantt timeline, Paris venue map |
| AI Medal Predictor | Probability, per-feature explanation, feedback |
| Monitoring | Latency, drift and feedback for the current app session |

## Model
- **Task:** will an athlete win at least one medal?
- **Features:** age, height, weight, gender, sport, continent, events entered, delegation size, teammates in the sport, athletes in the sport.
- **No result leakage:** every feature is known before competing.
- **Split:** grouped by country and sport, so teammates never appear in both training and test.
- **Models:** logistic regression and random forest baselines, then gradient boosting with a Bayesian sweep and sigmoid calibration.
- **Explanation:** each value is replaced by a typical one and the change in probability is shown.

## MLOps
Project `paris2024-medal-predictor`: dataset artifact, baseline and sweep runs, loss curves, model artifact,
registry link, and an inference run with inputs, probability, latency, drift and feedback.

## Limitations
- One Olympic Games only, so it does not show how well the model works for other years.
- Height and weight have missing values; the model may learn from the fact that they are missing.
- Venue coordinates are approximate and typed in by hand (the dataset has none).
- Athlete photos come from a Wikipedia name match and can be missing or wrong.
- The dataset has no country column in the schedule; the country filter keeps sports where that country has athletes.
- The map uses Plotly's `scatter_map`, the replacement for `scatter_mapbox`.

## Hugging Face Spaces
Upload all files including `data/` and `model.joblib`. Add `WANDB_API_KEY` under the Space's secrets.
