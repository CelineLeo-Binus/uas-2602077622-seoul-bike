"""Smart Bike Rental Demand Forecasting - Streamlit dashboard.

Celine Leo - 2602077622 - LA 18 - Enterprise Analytics (ISYS6933003)

Run from the repository root:
    streamlit run dashboard/app.py

All figures are read from data/processed/*.csv, which the notebook writes.
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

TEAL, ORANGE, BLUE, GREY, NAVY = "#00998c", "#c4561a", "#4a6fc0", "#9aa8b1", "#122f46"
GRID = "#edf3f3"

# Report assumptions (Section 7)
BUSY = 1500       # an evening is busy if an actual hour reaches 1,500 rentals
MINUTES = 15      # one check takes one dispatcher 15 minutes
MISS_COST = 4     # a missed peak counts as four review units

# Split importance of the advance model (notebook, Step 4 output)
IMPORTANCE = {
    "7-day mean": 0.4229, "4-week median": 0.4098, "Yesterday": 0.0766, "Last week": 0.0502,
    "Hour": 0.0193, "Weekday": 0.0159, "Holiday": 0.0038, "Weekend": 0.0016,
}

LINE_CONFIG = {"displayModeBar": False, "scrollZoom": False, "doubleClick": False}
BAR_CONFIG = {"staticPlot": True}

st.set_page_config(page_title="Smart Bike Rental Demand Forecasting", page_icon="🚲", layout="wide")


@st.cache_data
def load():
    hourly = pd.read_csv(DATA / "hourly.csv", parse_dates=["Timestamp"])
    metrics = pd.read_csv(DATA / "metrics.csv")
    preds = pd.read_csv(DATA / "predictions.csv", parse_dates=["Timestamp"])
    evenings = pd.read_csv(DATA / "evenings.csv")
    quality = pd.read_csv(DATA / "quality.csv")
    return hourly, metrics, preds, evenings, quality


hourly, metrics, preds, evenings, quality = load()


def layout(fig, height=360, **kw):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", paper_bgcolor="white",
        legend=dict(orientation="h", x=0, y=1.12), dragmode=False, **kw,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=GRID, tickformat=",", zeroline=False)
    return fig


def kpi(col, label, value, note=None):
    """A metric tile with a small grey note underneath (no up/down arrow)."""
    col.metric(label, value, note, delta_color="off", delta_arrow="off", border=True)


def simulate(trigger):
    o = evenings[evenings["Open"]]
    call = o["Forecast"] >= trigger
    busy = o["Actual"] >= BUSY
    checks, hits = int(call.sum()), int((call & busy).sum())
    misses = int(busy.sum()) - hits
    return {
        "Checks": checks, "Hits": hits, "False alerts": checks - hits, "Misses": misses, "Busy": int(busy.sum()),
        "Recall": hits / busy.sum() if busy.sum() else float("nan"),
        "Precision": hits / checks if checks else float("nan"),
        "Minutes saved": (len(o) - checks) * MINUTES, "Review units": checks + MISS_COST * misses,
    }


def decide(row, trigger):
    if not row["Open"]:
        return "Closed"
    call, busy = row["Forecast"] >= trigger, row["Actual"] >= BUSY
    if call and busy:
        return "Hit"
    if call:
        return "False alert"
    return "Miss" if busy else "Quiet, no check"


# ---------------------------------------------------------------- header
st.title("🚲 Smart Bike Rental Demand Forecasting")
st.caption(
    "Planning the evening shift in Seoul's bike-sharing system · Celine Leo · 2602077622 · LA 18 · "
    "Enterprise Analytics (ISYS6933003)"
)
st.info(
    "The proposed policy uses the forecast available at 16:00 to decide whether an extra check is warranted "
    "before 17:00. · 8,760 hourly records, 1 December 2017 through 30 November 2018"
)

profile = hourly.groupby("Hour")["Rented Bike Count"].mean()
adv = metrics.query("Window == 'All hours' and Method == 'Advance'").iloc[0]
hm = metrics.query("Window == 'All hours' and Method == 'Hour mean'").iloc[0]
closed = int((hourly["Functioning Day"] == "No").sum())

k = st.columns(5)
kpi(k[0], "Total rentals", f"{hourly['Rented Bike Count'].sum():,}",
    f"{len(hourly):,} hourly records · {hourly['Date'].nunique()} days")
kpi(k[1], "Closed hours", f"{closed:,}", "All zero-rental hours")
kpi(k[2], "Peak hour 18:00 avg", f"{profile.max():,.0f}", f"04:00 low: {profile.min():,.0f}")
kpi(k[3], "Advance model MAE", f"{adv.MAE:,.1f}",
    f"{(1 - adv.MAE / hm.MAE) * 100:.1f}% below hour mean")
kpi(k[4], "Recommended trigger", "1,200", "66 / 66 busy evenings caught")

tab_desc, tab_pred, tab_presc, tab_data = st.tabs(["Descriptive", "Predictive", "Prescriptive", "Data & pipeline"])

# ---------------------------------------------------------------- descriptive
with tab_desc:
    st.subheader("Which hours and seasons carry the most rentals, and how do weekday, weekend and wet-hour patterns differ?")
    st.caption("Select a season and day type to compare hourly and monthly averages. "
               "Shaded band: the hours beginning at 17:00, 18:00 and 19:00.")

    c1, c2 = st.columns(2)
    season = c1.selectbox("Season", ["All seasons", "Winter", "Spring", "Summer", "Autumn"])
    day = c2.selectbox("Day type", ["All days", "Weekday", "Weekend"])

    sel = hourly if season == "All seasons" else hourly[hourly["Seasons"] == season]
    sel_day = sel if day == "All days" else sel[sel["IsWeekend"] == (1 if day == "Weekend" else 0)]

    prof = sel_day.groupby("Hour")["Rented Bike Count"].mean()
    m = st.columns(4)
    kpi(m[0], "Hours in selection", f"{len(sel_day):,}")
    kpi(m[1], "Rentals in selection", f"{sel_day['Rented Bike Count'].sum():,}")
    kpi(m[2], "Mean rentals / hour", f"{sel_day['Rented Bike Count'].mean():,.0f}")
    kpi(m[3], "Busiest hour", f"{prof.idxmax():02d}:00", f"{prof.max():,.0f} average rentals")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Mean rentals per hour by day type**")
        fig = go.Figure()
        for flag, name, color, dash in [(0, "Weekday", TEAL, "solid"), (1, "Weekend", ORANGE, "dash")]:
            if day != "All days" and day != name:
                continue
            p = sel[sel["IsWeekend"] == flag].groupby("Hour")["Rented Bike Count"].mean()
            fig.add_scatter(x=p.index, y=p.values, name=name, mode="lines", line=dict(color=color, width=2.5, dash=dash),
                            hovertemplate=f"{name} %{{x}}:00 · %{{y:,.0f}}<extra></extra>")
        fig.add_vrect(x0=16.7, x1=19.3, fillcolor=GRID, line_width=0, layer="below")
        layout(fig, 380, hovermode="x")
        fig.update_xaxes(dtick=2, range=[0, 23], title="Hour beginning (Seoul time)")
        fig.update_yaxes(title="Mean rentals / hour", rangemode="tozero")
        st.plotly_chart(fig, width="stretch", config=LINE_CONFIG)
    with right:
        st.markdown("**Hourly average by month**")
        monthly = sel_day.groupby(sel_day["Timestamp"].dt.to_period("M"))["Rented Bike Count"].mean()
        labels = [p.strftime("%b %y") for p in monthly.index]
        fig = go.Figure(go.Bar(x=labels, y=monthly.values, marker_color=TEAL,
                               text=[f"{v:,.0f}" for v in monthly.values], textposition="outside", cliponaxis=False))
        layout(fig, 380)
        fig.update_yaxes(title="Mean rentals / hour", range=[0, monthly.max() * 1.15])
        st.plotly_chart(fig, width="stretch", config=BAR_CONFIG)

    left, right = st.columns(2)
    order = ["Winter", "Spring", "Summer", "Autumn"]
    with left:
        st.markdown("**Season · all hours**")
        s = hourly.groupby("Seasons")["Rented Bike Count"].mean().reindex(order)
        fig = go.Figure(go.Bar(x=s.index, y=s.values, marker_color=TEAL,
                               text=[f"{v:,.0f}" for v in s.values], textposition="outside", cliponaxis=False))
        layout(fig, 300)
        fig.update_yaxes(title="Mean rentals / hour")
        st.plotly_chart(fig, width="stretch", config=BAR_CONFIG)
    with right:
        st.markdown("**Rain · open hours**")
        opened = hourly[hourly["Functioning Day"] == "Yes"]
        r = opened.groupby(opened["Rainfall(mm)"] > 0)["Rented Bike Count"].mean()
        fig = go.Figure(go.Bar(x=["No rain", "Rain"], y=[r[False], r[True]], marker_color=[TEAL, BLUE],
                               text=[f"{r[False]:,.0f}", f"{r[True]:,.0f}"], textposition="outside", cliponaxis=False))
        layout(fig, 300)
        fig.update_yaxes(title="Mean rentals / open hour")
        st.plotly_chart(fig, width="stretch", config=BAR_CONFIG)

    st.success(
        "**Findings**\n\n"
        "- At 08:00, weekdays averaged 1,256 rentals compared with 413 on weekends. By 17:00, the profiles nearly "
        "coincided at about 1,139. An hour later they diverged sharply, with 1,658 weekday rentals against 1,114 on weekends.\n"
        "- The annual 18:00 mean was 1,503, compared with 133 at 04:00. The shift lead can protect preparation time "
        "before the evening peak and consider the quieter hours for work that can safely move.\n"
        "- Summer averaged 1,034 rentals per hour, 4.58 times the winter mean of 226. Summer weekends shifted the peak "
        "to 20:00, with an average of 1,761.\n"
        "- The rain chart compares 516 rainy operating hours with 7,949 dry ones. Their means were 167 and 766 rentals. "
        "A supervisor should revisit a planned transfer when rain is expected. These comparisons combine different "
        "seasons and times of day, so they cannot identify how many trips rain alone prevented."
    )

# ---------------------------------------------------------------- predictive
with tab_pred:
    st.subheader("How accurately can the team estimate rentals on later dates from information available before the shift?")
    st.caption(
        "The first 6,576 observations run through 31 August 2018. The remaining 2,184 cover September to November and "
        "average 819.6 rentals per hour. Each advance prediction combines hour, weekday, weekend and holiday status with "
        "the same hour yesterday, the same hour last week, a seven-day mean and a median over four matching weekdays."
    )

    window = st.selectbox("Error window", metrics["Window"].unique())
    w = metrics[metrics["Window"] == window]

    left, right = st.columns(2)
    with left:
        st.markdown(f"**Mean absolute error by method · {window}**")
        wb = w.sort_values("MAE", ascending=False)
        fig = go.Figure(go.Bar(y=wb["Method"], x=wb["MAE"], orientation="h",
                               marker_color=[TEAL if mth == "Advance" else GREY for mth in wb["Method"]],
                               text=[f"{v:,.1f}" for v in wb["MAE"]], textposition="outside", cliponaxis=False))
        layout(fig, 340)
        fig.update_xaxes(title="Rentals per hour")
        fig.update_yaxes(gridcolor="white")
        st.plotly_chart(fig, width="stretch", config=BAR_CONFIG)
    with right:
        st.markdown("**Errors in rentals per hour, September to November 2018**")
        st.dataframe(
            w[["Method", "Hours", "MAE", "RMSE", "R2", "Bias", "P90"]].rename(columns={"R2": "R²"})
            .style.format({"Hours": "{:,}", "MAE": "{:,.1f}", "RMSE": "{:,.1f}", "R²": "{:.3f}", "Bias": "{:+,.1f}", "P90": "{:,.1f}"}),
            hide_index=True, width="stretch",
        )
        st.caption("Mean absolute error (MAE) measures the average size of a miss. Root mean squared error (RMSE) gives "
                   "large misses more weight. Bias is the forecast minus the recorded count. P90 is the 90th percentile "
                   "of absolute error.")

    st.markdown("**Actual and advance estimates**")
    c1, c2, c3 = st.columns([1, 1, 2])
    start = c1.date_input("From", pd.Timestamp("2018-09-01"), min_value=pd.Timestamp("2018-09-01"), max_value=pd.Timestamp("2018-11-30"))
    end = c2.date_input("To", pd.Timestamp("2018-09-07"), min_value=pd.Timestamp("2018-09-01"), max_value=pd.Timestamp("2018-11-30"))
    extra = c3.multiselect("Compare with", ["Weather + schedule", "Hour mean", "Last week"])
    start, end = sorted([pd.Timestamp(start), pd.Timestamp(end)])
    seg = preds[(preds["Timestamp"] >= start) & (preds["Timestamp"] < end + pd.Timedelta(days=1))]

    fig = go.Figure()
    fig.add_scatter(x=seg["Timestamp"], y=seg["Actual"], name="Actual", mode="lines", line=dict(color=NAVY, width=2))
    fig.add_scatter(x=seg["Timestamp"], y=seg["Advance"], name="Advance forecast", mode="lines",
                    line=dict(color=ORANGE, width=2, dash="dash"))
    colors = {"Weather + schedule": TEAL, "Hour mean": BLUE, "Last week": GREY}
    for col in extra:
        fig.add_scatter(x=seg["Timestamp"], y=seg[col], name=col, mode="lines", line=dict(color=colors[col], width=1.6, dash="dot"))
    fig.update_traces(hovertemplate="%{y:,.0f}")
    layout(fig, 380, hovermode="x unified")
    fig.update_yaxes(title="Rentals / hour", rangemode="tozero")
    st.plotly_chart(fig, width="stretch", config=LINE_CONFIG)
    if len(seg):
        err = seg["Advance"] - seg["Actual"]
        st.caption(f"{len(seg):,} hours shown · advance MAE **{err.abs().mean():,.1f}** · bias **{err.mean():+,.1f}** rentals/hour")

    st.markdown("**Relative feature importance in the advance model**")
    imp = pd.Series(IMPORTANCE).sort_values()
    fig = go.Figure(go.Bar(y=imp.index, x=imp.values, orientation="h",
                           marker_color=[TEAL if v > 0.3 else GREY for v in imp.values],
                           text=[f"{v * 100:.1f}%" for v in imp.values], textposition="outside", cliponaxis=False))
    layout(fig, 340)
    fig.update_xaxes(tickformat=".0%", range=[0, 0.5], title="Share of split improvement")
    fig.update_yaxes(gridcolor="white")
    st.plotly_chart(fig, width="stretch", config=BAR_CONFIG)

    st.success(
        "**Findings**\n\n"
        "- The advance forecast reduced MAE by 43.7% against the hourly mean and 42.7% against last week. The weather "
        "model with a closure rule had the lowest RMSE, but it uses observations unavailable at 16:00.\n"
        "- The mean for the same hour over seven days contributed 42.3% and the median for four matching weekdays "
        "contributed 41.0%. These are properties of the fitted models, so they cannot establish what causes people to ride.\n"
        "- At 18:00, the average absolute error was more than twice the open-hour MAE. The small overall bias hides "
        "errors in both directions.\n"
        "- Use the advance model for the 16:00 decision. The larger 364.4 error in open evening hours makes a staff "
        "review worthwhile. The weather model remains useful for explaining deviations after observations arrive."
    )

# ---------------------------------------------------------------- prescriptive
with tab_presc:
    st.subheader("Compared with checking every open evening, how many checks would a forecast trigger avoid, "
                 "and how many busy evenings would it miss?")
    st.caption(
        "At 16:00, compare the largest predicted hourly count for 17:00, 18:00 and 19:00 with the review trigger. "
        "If it reaches the trigger, ask the dispatcher to check live station balances and available crews. A planned "
        "closure suspends the review. An evening counts as busy if at least one actual hour reaches 1,500 rentals. "
        "Assume one check takes one dispatcher 15 minutes; assign one review unit to each check and four units to "
        "each missed peak."
    )

    trigger = st.slider("Review trigger (predicted rentals / hour)", 0, 2000, 1200, 50,
                        help="0 = check every open evening. 1,200 is the pilot; 1,350 is the comparison.")
    cur, base = simulate(trigger), simulate(0)

    k = st.columns(6)
    kpi(k[0], "Checks", cur["Checks"], f"{cur['Checks'] - base['Checks']} vs check-all ({base['Checks']})")
    kpi(k[1], "Busy evenings caught", f"{cur['Hits']} / {cur['Busy']}", f"recall {cur['Recall'] * 100:.1f}%")
    kpi(k[2], "Missed peaks", cur["Misses"], "busy, no check")
    prec = "–" if pd.isna(cur["Precision"]) else f"{cur['Precision'] * 100:.1f}%"
    kpi(k[3], "False alerts", cur["False alerts"], f"precision {prec}")
    kpi(k[4], "Minutes saved / quarter", f"{cur['Minutes saved']:,}", f"at {MINUTES} min per check")
    kpi(k[5], "Review units", cur["Review units"], f"{cur['Review units'] - base['Review units']:+d} vs check-all")

    st.markdown("**Fewer reviews come with more missed busy evenings**")
    xs = list(range(0, 2001, 50))
    sims = [simulate(t) for t in xs]
    fig = go.Figure()
    fig.add_scatter(x=xs, y=[s["Checks"] for s in sims], name="Checks", mode="lines",
                    line=dict(color=TEAL, width=2.5, shape="hv"), hovertemplate="Checks %{y}<extra></extra>")
    fig.add_scatter(x=xs, y=[s["Misses"] for s in sims], name="Missed busy evenings", mode="lines",
                    line=dict(color=ORANGE, width=2.5, shape="hv", dash="dash"), hovertemplate="Misses %{y}<extra></extra>")
    fig.add_vline(x=trigger, line=dict(color=NAVY, width=1.5, dash="dot"),
                  annotation_text=f"selected {trigger:,}", annotation_position="top left")
    layout(fig, 380, hovermode="x unified")
    fig.update_xaxes(title="Review trigger (predicted rentals / hour)", tickformat=",")
    fig.update_yaxes(title="Evenings", rangemode="tozero")
    st.plotly_chart(fig, width="stretch", config=LINE_CONFIG)

    st.markdown("**Retrospective decisions at alternative hourly triggers**")
    rows = []
    for t in sorted({0, 1200, 1350, 1500, 1650, 1800, trigger}):
        s = simulate(t)
        rows.append({
            "Policy": "Check all" if t == 0 else f"{t:,}",
            "Checks": s["Checks"], "Hits": s["Hits"], "False alerts": s["False alerts"], "Misses": s["Misses"],
            "Recall": f"{s['Recall'] * 100:.1f}%",
            "Precision": "–" if pd.isna(s["Precision"]) else f"{s['Precision'] * 100:.1f}%",
            "Minutes saved": s["Minutes saved"], "Review units": s["Review units"],
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    left, right = st.columns([1, 2])
    dates = sorted(preds["Date"].unique())
    with left:
        st.markdown("**Inspect one evening**")
        date = st.selectbox("Date", dates, index=dates.index("2018-11-04"),
                            format_func=lambda d: pd.Timestamp(d).strftime("%a %d %b %Y"))
        ev = evenings[evenings["Date"] == date].iloc[0]
        st.markdown(f"Decision at trigger {trigger:,}: **{decide(ev, trigger)}**")
        d1, d2 = st.columns(2)
        kpi(d1, "Max forecast 17–19h", f"{ev['Forecast']:,.0f}")
        kpi(d2, "Max actual 17–19h", f"{ev['Actual']:,.0f}")
        kpi(d1, "Evening rainfall", f"{ev['RainMM']:.1f} mm")
        kpi(d2, "Service", "Open" if ev["Open"] else "Closed")
        st.caption("On Monday, 3 September, the largest prediction was 1,794. Actual rentals reached only 113 in the "
                   "window. On Sunday, 4 November, the model expected a peak of 1,267; a trigger of 1,350 missed the "
                   "event, while 1,200 would have prompted a check.")
    with right:
        st.markdown(f"**{pd.Timestamp(date).strftime('%A %d %B %Y')}**")
        day_rows = preds[preds["Date"] == date]
        fig = go.Figure()
        fig.add_scatter(x=day_rows["Hour"], y=day_rows["Actual"], name="Actual", mode="lines+markers",
                        line=dict(color=NAVY, width=2.5), hovertemplate="Actual %{y:,.0f}<extra></extra>")
        fig.add_scatter(x=day_rows["Hour"], y=day_rows["Advance"], name="Advance forecast", mode="lines+markers",
                        line=dict(color=ORANGE, width=2.5, dash="dash"), marker=dict(symbol="diamond"),
                        hovertemplate="Forecast %{y:,.0f}<extra></extra>")
        fig.add_vrect(x0=16.5, x1=19.5, fillcolor=GRID, line_width=0, layer="below")
        fig.add_hline(y=trigger, line=dict(color=TEAL, width=1.5, dash="dot"),
                      annotation_text=f"trigger {trigger:,}", annotation_position="top right")
        fig.add_hline(y=BUSY, line=dict(color=BLUE, width=1.5, dash="dot"),
                      annotation_text=f"busy {BUSY:,}", annotation_position="bottom left")
        layout(fig, 400, hovermode="x unified")
        fig.update_xaxes(dtick=2, range=[-0.3, 23.3], title="Hour")
        fig.update_yaxes(title="Rentals / hour", rangemode="tozero")
        st.plotly_chart(fig, width="stretch", config=LINE_CONFIG)

    st.success(
        "**Recommendation.** Start a monitored trial at a forecast peak of 1,200 rentals per hour. In the historical "
        "comparison, this rule called for 78 checks across 81 open evenings and caught all 66 evenings that reached "
        "1,500 rentals in an hour. At 15 minutes per check, it saved 45 minutes over the quarter. A higher trigger of "
        "1,350 saved another 45 minutes but missed a busy Sunday. For four weeks, log the 16:00 prediction, the "
        "recommendation at both thresholds and the action actually taken; record check duration and station "
        "availability before and after intervention. A forecast should trigger inspection before a supervisor commits "
        "vehicles or staff."
    )
    st.warning(
        "**Limitations**\n\n"
        "- **Recorded trips and unmet demand.** A bicycle that was unavailable cannot generate a rental record. To "
        "evaluate customer service, the operator would need station inventories, return capacity and evidence of "
        "unsuccessful rental attempts.\n"
        "- **Weather and closure information.** The weather comparison uses measurements taken during the target hour; "
        "applying it prospectively would require archived forecasts with issue times. The advance model avoids that "
        "timing problem, but it can miss sudden weather changes. Both the advance model and the schedule-adjusted "
        "comparisons assume known service status.\n"
        "- **One test quarter.** The file covers a single year, and autumn occurs entirely after the training cutoff.\n"
        "- **What the simulation can establish.** The thresholds were explored retrospectively. The 15-minute duration "
        "and the relative cost of a missed peak are assumptions."
    )

# ---------------------------------------------------------------- data & pipeline
with tab_data:
    st.subheader("Data pipeline and preprocessing")
    st.caption("Six stages from the UCI file to the shift review.")
    left, right = st.columns(2)
    with left:
        st.markdown("**Audit of the hourly series before lag construction**")
        st.dataframe(quality, hide_index=True, width="stretch")
        st.markdown(
            "- All 295 zero counts occur during closures. The annual profile retains them, while the advance model "
            "learns from open hours and assigns zero when a scheduled closure applies.\n"
            "- On 6 October the service was closed for the first seven hours and then reopened. Treating the whole "
            "date as closed would erase 17 operating hours. The hourly service flag therefore takes precedence over "
            "its column name.\n"
            "- The upper rental fence equals the third quartile plus 1.5 times the interquartile range, or 2,376.625 "
            "rentals. Of the 158 observations above it, 87 occurred at 18:00. Capping these hours would suppress the "
            "peaks the team needs to anticipate.\n"
            "- Seventeen humidity readings of zero remain flagged for review. The advance model does not use them."
        )
    with right:
        st.markdown("**Data pipeline**")
        st.image(str(ROOT / "pipeline" / "data_pipeline.png"), width="stretch")
        st.caption("For live use, load completed hours overnight and reconcile planned closures before the 16:00 "
                   "decision. Keep each forecast as issued. Review errors weekly and test a replacement model monthly "
                   "on a later validation window.")

st.caption("Data: Easwaramoorthy (2020), *Seoul Bike Sharing Demand*, UCI Machine Learning Repository, "
           "doi:10.24432/C5F62R, CC BY 4.0. Figures come from `data/processed/*.csv` written by "
           "`notebook/2602077622_analysis.ipynb`.")
