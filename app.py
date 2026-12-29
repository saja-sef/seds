"""Paris 2024 analytics + medal prediction app (Gradio)."""
import html
import os
import time
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests

from common import CATEGORICAL, FEATURES, MEDAL_TYPES, NUMERIC, iso3, load_data
from monitoring import Monitor
from venues_geo import locate

ROOT = Path(__file__).parent
PROJECT = "paris2024-medal-predictor"
COLORS = {"Gold Medal": "#D4AF37", "Silver Medal": "#A8A9AD", "Bronze Medal": "#CD7F32"}


def load_bundle():
    path = ROOT / "model.joblib"
    if not path.exists() and os.getenv("WANDB_MODEL"):  # e.g. entity/project/medal-predictor:production
        import wandb
        path = Path(wandb.Api().artifact(os.environ["WANDB_MODEL"]).download()) / "model.joblib"
    if not path.exists():
        raise FileNotFoundError("model.joblib not found. Run `python train.py` first.")
    return joblib.load(path)


data = load_data()
athletes, medals, events = data["athletes"], data["medals"], data["events"]
schedules, venues = data["schedules"], data["venues"]
bundle = load_bundle()
monitor = Monitor(PROJECT, bundle["reference"], bundle["ref_score_mean"])

country_names = dict(zip(data["nocs"]["code"], data["nocs"]["country"]))


def label(noc):
    return f"{country_names.get(noc, noc)} ({noc})"


COUNTRY_CHOICES = sorted(((label(n), n) for n in athletes["country_code"].dropna().unique()))
SPORT_CHOICES = sorted(set(athletes["sport"]) | set(medals["discipline"].dropna()) | set(events["sport"].dropna()))
DAYS = sorted(schedules["start_date"].dt.strftime("%Y-%m-%d").unique())


def empty(message="No data for these filters"):
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font_size=15)
    fig.update_layout(xaxis_visible=False, yaxis_visible=False, height=320)
    return fig


def filtered(countries, sports, medal_types):
    a, m = athletes, medals[medals["medal_type"].isin(medal_types or [])]
    if countries:
        a, m = a[a["country_code"].isin(countries)], m[m["country_code"].isin(countries)]
    if sports:
        a = a[a["discipline_list"].apply(lambda d: bool(set(d) & set(sports)))]
        m = m[m["discipline"].isin(sports)]
    return a, m


# ---------- Tab 1: overview ----------
def overview(a, m, countries, sports):
    if countries:  # events the selected athletes entered
        n_events = len({(s, e) for s, es in zip(a["sport"], a["event_list"]) for e in es})
    else:
        n_events = len(events[events["sport"].isin(sports)] if sports else events)
    n_sports = len({s for d in a["discipline_list"] for s in d})
    cards = [("Athletes", len(a)), ("Countries", a["country_code"].nunique()), ("Sports", n_sports),
             ("Medals", len(m)), ("Events", n_events)]
    kpis = "<div class='kpis'>" + "".join(
        f"<div class='kpi'><b>{v:,}</b><span>{k}</span></div>" for k, v in cards) + "</div>"
    if m.empty:
        return kpis, empty(), empty()
    counts = m["medal_type"].value_counts().reset_index()
    donut = px.pie(counts, names="medal_type", values="count", hole=0.55, color="medal_type",
                   color_discrete_map=COLORS, title="Medal distribution")
    top = m["country_code"].value_counts().head(10).index
    t = m[m["country_code"].isin(top)].groupby(["country_code", "medal_type"]).size().reset_index(name="medals")
    bars = px.bar(t, y="country_code", x="medals", color="medal_type", orientation="h",
                  color_discrete_map=COLORS, title="Top 10 medal standings",
                  category_orders={"country_code": list(top), "medal_type": MEDAL_TYPES})
    return kpis, donut, bars


# ---------- Tab 2: global & continental ----------
def global_view(m):
    if m.empty:
        return empty(), empty(), empty(), empty()
    by_country = m.groupby("country_code").size().reset_index(name="medals")
    by_country["iso3"] = by_country["country_code"].map(iso3)
    by_country["country"] = by_country["country_code"].map(label)
    world = px.choropleth(by_country, locations="iso3", color="medals", hover_name="country",
                          color_continuous_scale="YlOrRd", title="Medals by country", height=500)
    h = m.groupby(["continent", "country_code", "discipline"]).size().reset_index(name="medals")
    tree = px.sunburst(h, path=["continent", "country_code", "discipline"], values="medals", height=600,
                       title="Continent → Country → Sport (click to drill down)")
    c = m.groupby(["continent", "medal_type"]).size().reset_index(name="medals")
    cont = px.bar(c, x="continent", y="medals", color="medal_type", barmode="group",
                  color_discrete_map=COLORS, category_orders={"medal_type": MEDAL_TYPES},
                  title="Continent comparison")
    top = m["country_code"].value_counts().head(20).index
    k = m[m["country_code"].isin(top)].groupby(["country_code", "medal_type"]).size().reset_index(name="medals")
    ctry = px.bar(k, x="country_code", y="medals", color="medal_type", barmode="group",
                  color_discrete_map=COLORS, title="Country comparison (top 20 in selection)",
                  category_orders={"country_code": list(top), "medal_type": MEDAL_TYPES})
    return world, tree, cont, ctry


# ---------- Tab 3: athletes ----------
def athlete_charts(a):
    if a.empty:
        return empty(), empty(), empty()
    ages = a.dropna(subset=["age"])
    top = ages["sport"].value_counts().head(10).index
    violin = px.violin(ages[ages["sport"].isin(top)], x="sport", y="age", color="gender", box=True,
                       title="Age distribution (10 largest sports in selection)", height=480)
    g = a["gender"].value_counts().reset_index()
    pie = px.pie(g, names="gender", values="count", hole=0.5, title="Gender distribution")
    gc = a.groupby(["continent", "gender"]).size().reset_index(name="athletes")
    bar = px.bar(gc, x="continent", y="athletes", color="gender", barmode="group",
                 title="Gender by continent")
    return violin, pie, bar


def search_athletes(query, countries, sports):
    a, _ = filtered(countries, sports, MEDAL_TYPES)
    if query:
        a = a[a["name"].str.contains(query.strip(), case=False, na=False, regex=False)]
    a = a.sort_values("name").head(100)
    choices = [(f"{r['name']} — {r['country_code']}, {r['sport']}", str(r["code"])) for _, r in a.iterrows()]
    return gr.update(choices=choices, value=choices[0][1] if choices else None)


@lru_cache(maxsize=512)
def wiki_photo(name):
    """Best-effort photo lookup by name. The dataset has no athlete images."""
    title = " ".join(w.capitalize() if w.isupper() else w for w in name.split())
    words = title.split()
    # dataset order is "SURNAME Given"; Wikipedia uses "Given Surname"
    surname = [w for w, raw in zip(words, name.split()) if raw.isupper()]
    given = [w for w, raw in zip(words, name.split()) if not raw.isupper()]
    title = " ".join(given + surname) or title
    try:
        r = requests.get("https://en.wikipedia.org/api/rest_v1/page/summary/" + quote(title, safe=""),
                         headers={"User-Agent": "paris2024-student-project/1.0"}, timeout=4)
        page = r.json() if r.ok else {}
        about = (page.get("description", "") + " " + page.get("extract", "")).lower()
        if page.get("type") == "standard" and any(k in about for k in ("olympi", "player", "athlete", "swimmer",
                                                                       "gymnast", "cyclist", "born")):
            return page.get("thumbnail", {}).get("source")
    except (requests.RequestException, ValueError):
        pass
    return None


def profile(code):
    if not code:
        return "<p>No athlete matches the search.</p>"
    rows = athletes[athletes["code"].astype(str) == str(code)]
    if rows.empty:
        return "<p>Athlete not found.</p>"
    r = rows.iloc[0]
    photo = wiki_photo(r["name"])
    if photo:
        image = f"<figure><img src='{html.escape(photo)}' alt=''><figcaption>Wikipedia name match</figcaption></figure>"
    else:
        image = f"<figure><div class='initials'>{html.escape(str(r['name'])[:1])}</div><figcaption>No photo</figcaption></figure>"
    fields = [("NOC", label(r["country_code"])),
              ("Gender", r["gender"]),
              ("Age at Games", "—" if pd.isna(r["age"]) else int(r["age"])),
              ("Height", "—" if pd.isna(r["height"]) else f"{r['height']:.0f} cm"),
              ("Weight", "—" if pd.isna(r["weight"]) else f"{r['weight']:.0f} kg"),
              ("Disciplines", ", ".join(r["discipline_list"]) or "—"),
              ("Events", ", ".join(r["event_list"]) or "—"),
              ("Coach", "—" if pd.isna(r["coach"]) else r["coach"])]
    items = "".join(f"<dt>{k}</dt><dd>{html.escape(str(v)).replace('&lt;br&gt;', '<br>')}</dd>" for k, v in fields)
    return f"<div class='profile'>{image}<div><h2>{html.escape(str(r['name']))}</h2><dl>{items}</dl></div></div>"


# ---------- Tab 4: schedule & venues ----------
def schedule_view(day, countries, sports):
    s = schedules
    if sports:
        s = s[s["discipline"].isin(sports)]
    if countries:  # the schedule has no country column: keep sports where those countries have athletes
        a, _ = filtered(countries, sports, MEDAL_TYPES)
        s = s[s["discipline"].isin({x for d in a["discipline_list"] for x in d})]
    if day and day != "All days":
        s = s[s["start_date"].dt.strftime("%Y-%m-%d") == day]
        if s.empty:
            return empty("Nothing scheduled for these filters on this day")
        s = s[s["end_date"] > s["start_date"]]
        fig = px.timeline(s, x_start="start_date", x_end="end_date", y="discipline", color="discipline",
                          hover_data=["event", "phase", "venue"], title=f"Sessions on {day} (Paris time)")
    else:
        if s.empty:
            return empty()
        span = s.groupby("discipline").agg(start=("start_date", "min"), end=("end_date", "max"),
                                           sessions=("event", "size")).reset_index()
        fig = px.timeline(span, x_start="start", x_end="end", y="discipline", color="sessions",
                          title="Competition window per sport (pick a day for sessions)")
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_layout(height=max(400, 22 * s["discipline"].nunique() + 150), showlegend=False)
    return fig


def venue_map(sports):
    v = venues.copy()
    v[["lat", "lon"]] = pd.DataFrame([locate(x) for x in v["venue"]], index=v.index, columns=["lat", "lon"])
    if sports:
        v = v[v["sports"].apply(lambda t: any(s.lower() in str(t).lower() for s in sports))]
    v = v.dropna(subset=["lat"])
    if v.empty:
        return empty("No mapped venue for these sports")
    fig = px.scatter_map(v, lat="lat", lon="lon", hover_name="venue", hover_data={"sports": True},
                         zoom=9.5, center={"lat": 48.86, "lon": 2.33}, height=550,
                         map_style="open-street-map", title="Venues (zoom out for sites outside Paris)")
    fig.update_traces(marker={"size": 13, "color": "#c0392b"})
    return fig


def refresh(countries, sports, medal_types, day):
    a, m = filtered(countries, sports, medal_types)
    return (*overview(a, m, countries, sports), *global_view(m), *athlete_charts(a),
            schedule_view(day, countries, sports), venue_map(sports))


# ---------- AI tab ----------
PRETTY = {"age": "Age", "height": "Height", "weight": "Weight", "n_events": "Events entered",
          "delegation_size": "Delegation size", "sport_delegation": "Teammates in sport",
          "sport_field": "Athletes in sport", "gender": "Gender", "sport": "Sport", "continent": "Continent"}


def build_row(noc, sport, gender, age, height, weight, n_events, delegation):
    info = bundle["countries"][noc]

    def num(x):
        return float(x) if x and x > 0 else np.nan

    size = num(delegation)
    size = float(info["delegation_size"]) if np.isnan(size) else size
    team = float(min(info["sports"].get(sport, 1), size))
    return {"age": num(age), "height": num(height), "weight": num(weight), "n_events": float(n_events),
            "delegation_size": size, "sport_delegation": team,
            "sport_field": float(bundle["sport_field"].get(sport, 1)),
            "gender": gender, "sport": sport, "continent": info["continent"]}


def predict(noc, sport, gender, age, height, weight, n_events, delegation):
    if not noc or not sport:
        raise gr.Error("Choose a country and a sport.")
    start = time.perf_counter()
    row = build_row(noc, sport, gender, age, height, weight, n_events, delegation)
    # Explanation: replace one feature at a time with a typical value and measure the change
    variants, used = [row], []
    for f in FEATURES:
        typical = bundle["reference"][f]["median" if f in NUMERIC else "mode"]
        variants.append({**row, f: typical})
        used.append(f)
    frame = pd.DataFrame(variants)[FEATURES]
    frame[CATEGORICAL] = frame[CATEGORICAL].astype(str)
    probs = bundle["model"].predict_proba(frame)[:, 1]
    p = float(probs[0])
    effect = pd.DataFrame({"feature": [f"{PRETTY[f]}: {'unknown' if pd.isna(row[f]) else row[f]}" for f in used],
                           "points": (p - probs[1:]) * 100})
    effect = effect.sort_values("points", key=np.abs)
    fig = px.bar(effect, x="points", y="feature", orientation="h", color=effect["points"] > 0,
                 color_discrete_map={True: "#2e7d32", False: "#c62828"}, height=420,
                 title="Effect of each value vs. a typical athlete (percentage points)")
    fig.update_layout(showlegend=False, yaxis_title=None)
    fig.update_yaxes(categoryorder="array", categoryarray=effect["feature"])
    latency = (time.perf_counter() - start) * 1000
    pid = monitor.prediction(row, p, latency)
    base = bundle["metrics"]["test/base_rate"]
    note = (f"**Estimated medal probability: {p:.1%}** (test-set average: {base:.1%}). "
            f"Model test ROC-AUC: {bundle['metrics']['test/roc_auc']:.2f}. Latency {latency:.0f} ms.\n\n"
            "The bars show model sensitivity, not causes, and they do not add up to the total.")
    return {"Medal": p, "No medal": 1 - p}, note, fig, pid


def feedback(pid, value):
    if not pid:
        return "Make a prediction first."
    monitor.rate(pid, value)
    return "Feedback logged, thank you."


def monitoring_summary():
    if not monitor.recent:
        return "No predictions in this session yet."
    lat = [r["latency_ms"] for r in monitor.recent]
    rows = "".join(f"| {k} | {v:+.2f} |\n" for k, v in monitor.drift().items())
    return (f"**Predictions:** {len(monitor.recent)} · **median latency:** {np.median(lat):.0f} ms · "
            f"**p95:** {np.percentile(lat, 95):.0f} ms · **feedback:** 👍 {monitor.feedback['up']} "
            f"👎 {monitor.feedback['down']}\n\n| Drift signal (input: std. devs, score: probability) | Shift |\n"
            f"|---|---|\n{rows}\n**W&B:** " + (f"[live run]({monitor.run.url})" if monitor.run and monitor.run.url
                                              else "not connected, logging to logs/inference.jsonl"))


CSS = """
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:12px}
.kpi{border:1px solid var(--border-color-primary);border-radius:12px;padding:14px;text-align:center}
.kpi b{display:block;font-size:28px}
.profile{display:flex;gap:24px;flex-wrap:wrap;border:1px solid var(--border-color-primary);border-radius:12px;padding:18px}
.profile figure{margin:0;width:170px;text-align:center;font-size:12px}
.profile img{width:170px;border-radius:10px}
.initials{width:170px;height:170px;border-radius:10px;background:#2a5d9f;color:#fff;font-size:70px;line-height:170px}
.profile dl{display:grid;grid-template-columns:auto 1fr;gap:4px 16px}.profile dt{font-weight:600}
"""

with gr.Blocks(title="Paris 2024 Analytics & Medal Predictor") as demo:
    gr.Markdown("# 🏅 Paris 2024: Analytics & Medal Predictor")
    with gr.Sidebar():
        gr.Markdown("### Global filters\nLeave a list empty to include everything.")
        f_country = gr.Dropdown(COUNTRY_CHOICES, multiselect=True, label="Country (NOC)", value=[])
        f_sport = gr.Dropdown(SPORT_CHOICES, multiselect=True, label="Sport", value=[])
        f_medal = gr.CheckboxGroup(MEDAL_TYPES, value=MEDAL_TYPES, label="Medal type (medal charts)")

    with gr.Tab("Overview"):
        kpis = gr.HTML()
        with gr.Row():
            donut, top10 = gr.Plot(), gr.Plot()
    with gr.Tab("Global & Continental"):
        world = gr.Plot()
        tree = gr.Plot()
        with gr.Row():
            cont_bar, country_bar = gr.Plot(), gr.Plot()
    with gr.Tab("Athletes"):
        with gr.Row():
            query = gr.Textbox(label="Search by name", placeholder="Type part of a name, then press Enter")
            chosen = gr.Dropdown([], label="Matching athletes (first 100)", interactive=True)
        card = gr.HTML()
        violin = gr.Plot()
        with gr.Row():
            gender_pie, gender_bar = gr.Plot(), gr.Plot()
    with gr.Tab("Arena & Schedule"):
        day = gr.Dropdown(["All days"] + DAYS, value="All days", label="Day")
        gantt = gr.Plot()
        vmap = gr.Plot()
    with gr.Tab("🤖 AI Medal Predictor"):
        gr.Markdown("Estimates whether an athlete wins at least one medal, using only information "
                    "known before competing. Use 0 for an unknown measurement.")
        with gr.Row():
            with gr.Column():
                noc = gr.Dropdown(COUNTRY_CHOICES, label="Country", value=COUNTRY_CHOICES[0][1])
                sport = gr.Dropdown(sorted(bundle["sport_field"]), label="Sport")
                gender = gr.Radio(["Female", "Male"], value="Female", label="Gender")
                age = gr.Slider(12, 70, 26, step=1, label="Age")
                height = gr.Number(175, label="Height (cm)")
                weight = gr.Number(0, label="Weight (kg)")
                n_events = gr.Slider(1, 8, 1, step=1, label="Events entered")
                delegation = gr.Number(0, label="Delegation size (0 = the country's real 2024 size)")
                run_btn = gr.Button("Predict", variant="primary")
            with gr.Column():
                result = gr.Label(label="Prediction and confidence")
                note = gr.Markdown()
                explain = gr.Plot(label="Explanation")
                pred_id = gr.State()
                with gr.Row():
                    up = gr.Button("👍 Plausible")
                    down = gr.Button("👎 Implausible")
                thanks = gr.Markdown()
    with gr.Tab("Monitoring") as monitoring_tab:
        summary = gr.Markdown()
        reload_btn = gr.Button("Refresh")

    filters = [f_country, f_sport, f_medal, day]
    outputs = [kpis, donut, top10, world, tree, cont_bar, country_bar, violin, gender_pie, gender_bar, gantt, vmap]
    for control in (f_country, f_sport, f_medal):
        control.change(refresh, filters, outputs)
    day.change(schedule_view, [day, f_country, f_sport], gantt)
    demo.load(refresh, filters, outputs)

    search_in = [query, f_country, f_sport]
    for trigger in (query.submit, f_country.change, f_sport.change, demo.load):
        trigger(search_athletes, search_in, chosen).then(profile, chosen, card)
    chosen.input(profile, chosen, card)

    run_btn.click(predict, [noc, sport, gender, age, height, weight, n_events, delegation],
                  [result, note, explain, pred_id])
    up.click(lambda p: feedback(p, "up"), pred_id, thanks)
    down.click(lambda p: feedback(p, "down"), pred_id, thanks)
    reload_btn.click(monitoring_summary, None, summary)
    monitoring_tab.select(monitoring_summary, None, summary)

if __name__ == "__main__":
    demo.launch(css=CSS, share=os.getenv("GRADIO_SHARE") == "1")
