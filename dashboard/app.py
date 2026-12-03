# Finance & Economics forecasting dashboard
# run from the repo root:  streamlit run dashboard/app.py
# owner: Joe
#
# what the brief asks for: explore the data and the forecasts, with filters for
# variables, time periods and forecast horizons. that's what's here.

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

st.set_page_config(page_title="Finance & Economics Forecasting", layout="wide")


# ---------------------------------------------------------------- look & feel
# base ~90% of the screen, text for everything you read, accent only for the
# one thing that should pop. no gradients. fonts + theme in .streamlit/config.toml
# every color below was checked for contrast: text >= 4.5:1, lines >= 3:1

def is_dark():
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


if is_dark():
    BG2, TEXT, MUTED, FAINT, GRID, ACCENT = "#1D1B18", "#EEE9E1", "#A39D94", "#8C867D", "#34312C", "#E0643A"
    BAND = 0.20
else:
    BG2, TEXT, MUTED, FAINT, GRID, ACCENT = "#EAE5DC", "#151412", "#6B665E", "#8A8378", "#DDD6CB", "#B23A1E"
    BAND = 0.14

MONO = "JetBrains Mono, ui-monospace, Menlo, Consolas, monospace"
DISPLAY = "'Inter Tight', 'Arial Black', sans-serif"
PLOT_CONFIG = {"displayModeBar": False}

# everything that isn't "actual" or the highlighted model: greys + different dashes
OTHER = [(MUTED, "dash"), (FAINT, "dot"), (MUTED, "dashdot"), (FAINT, "longdash"), (MUTED, "dot"), (FAINT, "dash")]


def rgba(hex_color, a):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def style(fig, height=440, title=None, x=None, y=None):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=MONO, size=14, color=TEXT),
        margin=dict(l=8, r=8, t=88 if title else 48, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(size=14, color=TEXT)),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=BG2, bordercolor=GRID, font=dict(family=MONO, size=14, color=TEXT)),
    )
    if title:
        fig.update_layout(title=dict(text=title, x=0, xanchor="left", y=0.98, yanchor="top",
                                     font=dict(family=DISPLAY, size=24, color=TEXT)))
    # every chart names both axes
    fig.update_xaxes(gridcolor=GRID, linecolor=GRID, zeroline=False, tickfont=dict(color=MUTED),
                     title=dict(text=x, font=dict(family=MONO, size=14, color=MUTED)))
    fig.update_yaxes(gridcolor=GRID, linecolor=GRID, zerolinecolor=GRID, tickfont=dict(color=MUTED),
                     title=dict(text=y, font=dict(family=MONO, size=14, color=MUTED)))
    return fig


def line_style(i):
    # 1st series = accent, the rest = greys with different dashes
    if i == 0:
        return dict(color=ACCENT, width=2.5)
    c, dash = OTHER[(i - 1) % len(OTHER)]
    return dict(color=c, width=2, dash=dash)


def page_title(word, note):
    st.title(word)
    st.markdown(f'<p class="note">{note}</p>', unsafe_allow_html=True)


def callout(text, label="Note"):
    st.markdown(f'<p class="callout"><span class="pop">{label}</span> {text}</p>', unsafe_allow_html=True)


st.markdown(f"""
<style>
/* 8 point spacing: every gap / padding below is a multiple of 8 */
.block-container {{ padding: 48px 48px 64px 48px; max-width: 1200px; }}
[data-testid="stVerticalBlock"] {{ gap: 16px; }}
[data-testid="stHorizontalBlock"] {{ gap: 24px; }}
[data-testid="stSidebarContent"] {{ padding: 32px 24px; }}
h1 {{ text-transform: uppercase; letter-spacing: -0.02em; line-height: 1; padding: 0 !important; margin: 0 0 8px 0 !important; }}
h2, h3 {{ letter-spacing: -0.01em; margin: 24px 0 8px 0 !important; padding: 0 !important; }}
p, li, label {{ font-size: 16px; line-height: 24px; }}
.note {{ color: {MUTED}; margin: 0 0 24px 0; }}
.callout {{ color: {MUTED}; border-left: 2px solid {ACCENT}; padding: 0 0 0 16px; margin: 8px 0; }}
.pop {{ color: {ACCENT}; font-weight: 700; }}
.side-title {{ font-family: {DISPLAY}; font-weight: 900; font-size: 24px; line-height: 24px;
               text-transform: uppercase; letter-spacing: -0.02em; color: {TEXT}; margin: 0 0 8px 0; }}
.side-note {{ color: {MUTED}; line-height: 24px; margin: 0 0 32px 0; }}
.finding {{ border-top: 1px solid {GRID}; padding: 24px 0 8px 0; margin: 0; }}
.finding h3 {{ margin: 0 0 8px 0 !important; }}
.big {{ font-family: {DISPLAY} !important; font-weight: 900; font-size: 40px !important; line-height: 48px !important;
        color: {ACCENT}; margin: 0 0 8px 0; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data
@st.cache_data
def load():
    daily = pd.read_csv(PROC / "daily_clean.csv", parse_dates=["date"])
    monthly = pd.read_csv(PROC / "monthly_clean.csv", parse_dates=["date"])
    files = sorted(RESULTS.glob("preds_*.csv"))
    preds = pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in files], ignore_index=True)
    metrics = pd.read_csv(RESULTS / "metrics.csv")
    outlook = pd.read_csv(RESULTS / "outlook_arima.csv", parse_dates=["date"])
    return daily, monthly, preds, metrics, outlook


daily, monthly, preds, metrics, outlook = load()

NICE = {
    "inflation": "Inflation (CPI YoY %)", "unemployment": "Unemployment rate (%)", "fed_funds": "Fed funds rate (%)",
    "oil": "WTI oil ($/bbl)", "sentiment": "Consumer sentiment", "usd_eur": "USD per EUR", "usd_jpy": "JPY per USD",
    "real_estate": "Real estate index", "retail_sales": "Retail sales ($bn)", "consumer_spending": "Consumer spending ($bn)",
    "gdp_growth_lag1q": "GDP growth % (lagged 1q)", "loan_delinquency_lag1q": "Loan delinquency % (lagged 1q)",
    "sp500_close": "S&P 500", "nasdaq_close": "NASDAQ", "dow_close": "Dow Jones",
    "return": "Next-day return", "volatility": "Next-20-day volatility",
}


def short(key):
    return NICE.get(key, key).split(" (")[0]


def date_window(dates, key):
    # time period filter: quick presets, then a slider for anything else
    last = dates.max()
    preset = st.segmented_control("Range", ["1Y", "3Y", "5Y", "Max"], default="Max", key=f"{key}_preset") or "Max"
    years = {"1Y": 1, "3Y": 3, "5Y": 5}.get(preset)
    first = max(dates.min(), last - pd.DateOffset(years=years)) if years else dates.min()
    rng = st.slider("Period", min_value=dates.min().date(), max_value=last.date(),
                    value=(first.date(), last.date()), key=f"{key}_slider_{preset}")
    return pd.Timestamp(rng[0]), pd.Timestamp(rng[1])


st.sidebar.markdown('<p class="side-title">Finance &amp;<br>Economics</p>'
                    '<p class="side-note">TCH Bootcamp<br>Data Science<br><br>Danny, Mohit,<br>Riya, Joe</p>',
                    unsafe_allow_html=True)
page = st.sidebar.radio("Page", ["Insights", "Explore", "Forecasts", "Scoreboard", "Outlook"])

# ---------------------------------------------------------------- insights
if page == "Insights":
    page_title("Insights", "what 6 years of data and 17 models told us")

    vol = metrics[metrics["target"] == "volatility"]
    gru_skill = vol[vol["model"] == "GRU"]["skill vs naive %"]
    ridge_skill = vol[vol["model"] == "Ridge"]["skill vs naive %"]
    ret = metrics[metrics["target"] == "return"].pivot_table(index="model", columns="series", values="RMSE")
    vs_zero = ((ret / ret.loc["Zero (random walk)"]) - 1) * 100
    best_ret_gap = vs_zero.drop(index="Zero (random walk)").min(axis=0).abs().max()
    fed = metrics[metrics["target"] == "fed_funds"].set_index("model")["skill vs naive %"]

    findings = [
        ("Daily returns can't be predicted",
         f"within {best_ret_gap:.1f}%",
         "The best return model is within that much of just predicting 0. AIC picked ARIMA(0,0,0) for all three "
         "indices. Copying yesterday's return is about 45% worse than predicting 0."),
        ("Volatility can",
         f"{gru_skill.min():.0f}-{gru_skill.max():.0f}% better than naive",
         f"The GRU wins on all 3 indices. A plain Ridge model on past volatility (the HAR model) gets "
         f"{ridge_skill.min():.0f}-{ridge_skill.max():.0f}% better and every coefficient can be explained. "
         "Calm follows calm, stress follows stress."),
        ("The Fed is the most predictable macro series",
         f"{max(fed['VAR'], fed['ARIMA']):.0f}% better than naive",
         "VAR and ARIMA both pick up the momentum of the rate cycle. For inflation and unemployment, "
         "\"same as last month\" was best or close to it, because the 2026 jump came from oil."),
        ("Rate hikes do cool inflation",
         "about -0.5 pts in 12 months",
         "The VAR impulse response to a surprise rate hike (notebook 05, borderline significant). Rate changes "
         "Granger-cause both inflation (p = 0.027) and S&P 500 returns (p = 0.043)."),
        ("Complexity has to match the data",
         "81 months is not a lot",
         "Deep learning won only where there was both signal and data (daily volatility). On monthly macro the "
         "neural nets lost to simple models on 2 of 3 targets, and their one small win (GRU on inflation) didn't "
         "hold for the LSTM. Their 95% bands were also too narrow."),
    ]
    for title, big, body in findings:
        st.markdown(f'<div class="finding"><h3>{title}</h3><p class="big">{big}</p><p>{body}</p></div>',
                    unsafe_allow_html=True)

    st.subheader("How we tested")
    st.markdown("""
- **Data:** our own dataset, Jan 2020 to Oct 2026. Daily S&P 500, NASDAQ, Dow Jones (Yahoo Finance) and daily, monthly and quarterly macro series (FRED)
- **No look-ahead:** macro numbers are only used after they were published (1 day / 1 month / 1 quarter lag)
- **Split:** train on 2020-2023, test on Jan 2024 to Oct 2026, never random
- **Walk-forward:** every forecast only uses data from before the day or month it predicts
- **Metrics:** MAE, RMSE, MAPE, direction accuracy for returns, and % better than naive
""")

# ---------------------------------------------------------------- explore
elif page == "Explore":
    page_title("Explore", "six years of markets and the US economy, 2020 to 2026")
    freq = st.segmented_control("Frequency", ["Monthly macro", "Daily markets"], default="Monthly macro") or "Monthly macro"

    if freq == "Monthly macro":
        m = monthly.set_index("date")
        options = [c for c in NICE if c in m.columns]
        chosen = st.multiselect("Variables (the first one is highlighted)", options,
                                default=["inflation", "fed_funds", "unemployment"], format_func=lambda c: NICE.get(c, c))
        start, end = date_window(monthly["date"], "m")
        rescale = st.checkbox("Rescale each series to 0-1 (to compare shapes)")

        if chosen:
            plot = m.loc[start:end, chosen]
            if rescale:
                plot = (plot - plot.min()) / (plot.max() - plot.min())
            fig = go.Figure()
            for i, c in enumerate(chosen):
                fig.add_trace(go.Scatter(x=plot.index, y=plot[c], name=NICE.get(c, c), mode="lines", line=line_style(i)))
            peak = plot[chosen[0]].idxmax()
            if rescale:
                ylab = "Rescaled value (0 = lowest, 1 = highest)"
            elif len(chosen) == 1:
                ylab = NICE.get(chosen[0], chosen[0])
            else:
                ylab = "Value (units in legend)"
            st.plotly_chart(style(fig, 480, f"{short(chosen[0])} peaked in {peak:%b %Y}", x="Month", y=ylab),
                            config=PLOT_CONFIG)

            if len(chosen) > 1:
                st.subheader("Correlation of monthly changes")
                st.markdown('<p class="note">changes, not levels. two series that both trend up always look correlated.</p>',
                            unsafe_allow_html=True)
                corr = m.loc[start:end, chosen].diff().corr().rename(index=NICE, columns=NICE).round(2)
                strong = lambda v: f"color: {ACCENT}; font-weight: 700" if 0.5 <= abs(v) < 1 else ""
                st.dataframe(corr.style.map(strong).format("{:.2f}"))
                callout("values of 0.5 or more (either sign) are highlighted.")
    else:
        idx = st.multiselect("Index (the first one is highlighted)", ["S&P 500", "NASDAQ", "Dow Jones"],
                             default=["S&P 500", "NASDAQ", "Dow Jones"])
        show = st.segmented_control("Show", ["Growth of $100", "Daily log return", "30-day volatility (annualized)"],
                                    default="Growth of $100") or "Growth of $100"
        start, end = date_window(daily["date"], "d")

        d = daily[daily["index"].isin(idx) & (daily["date"] >= start) & (daily["date"] <= end)].copy()
        if show == "Growth of $100":
            d["y"] = d.groupby("index")["close"].transform(lambda s: s / s.iloc[0] * 100)
        elif show == "Daily log return":
            d["y"] = d["log_ret"] * 100
        else:
            d["y"] = d.groupby("index")["log_ret"].transform(lambda s: s.rolling(30).std() * np.sqrt(252) * 100)
        fig = go.Figure()
        for i, name in enumerate(idx):
            s = d[d["index"] == name]
            fig.add_trace(go.Scatter(x=s["date"], y=s["y"], name=name, mode="lines", line=line_style(i)))
        title = None
        if idx and show == "Growth of $100":
            final = d[d["date"] == d["date"].max()].set_index("index")["y"]
            first_day = d["date"].min()
            title = f"$100 in the {final.idxmax()} on {first_day:%b} {first_day.day}, {first_day.year} became ${final.max():,.0f}"
        elif idx and show.startswith("30-day") and d["y"].notna().any():
            top = d.loc[d["y"].idxmax()]
            title = f"Volatility peaked in {top['date']:%b %Y}"
        elif idx:
            worst = d.loc[d["y"].idxmin()]
            title = f"Worst day: {worst['date']:%b} {worst['date'].day}, {worst['date'].year}, {worst['index']} {worst['y']:.1f}%"
        ylab = {"Growth of $100": "Value of $100 invested ($)", "Daily log return": "Daily log return (%)",
                "30-day volatility (annualized)": "30-day volatility, annualized (%)"}[show]
        st.plotly_chart(style(fig, 480, title, x="Date", y=ylab), config=PLOT_CONFIG)

# ---------------------------------------------------------------- forecasts
elif page == "Forecasts":
    page_title("Forecasts", "every model was tested on jan 2024 onward, one step ahead, never seeing the future")
    c1, c2 = st.columns(2)
    target = c1.selectbox("Target", ["volatility", "return", "fed_funds", "inflation", "unemployment"],
                          format_func=lambda t: NICE.get(t, t))
    series_opts = sorted(preds.loc[preds["target"] == target, "series"].unique())
    if len(series_opts) > 1:
        series = c2.selectbox("Index", series_opts, index=series_opts.index("S&P 500") if "S&P 500" in series_opts else 0)
    else:
        series = series_opts[0]

    d = preds[(preds["target"] == target) & (preds["series"] == series)]
    all_models = sorted(d["model"].unique())

    # best model (lowest RMSE on the test period) goes first, so it gets the accent color
    mt = metrics[(metrics["target"] == target) & (metrics["series"] == series)].set_index("model")
    best = mt["RMSE"].idxmin()
    default = [best] + [m for m in ["Naive (last value)", "Ridge", "ARIMA", "VAR", "GRU"] if m in all_models and m != best]
    models = st.multiselect("Models (the first one is highlighted)", all_models, default=default[:3])
    show_ci = st.checkbox("Show 95% interval for the highlighted model", value=True)

    start, end = date_window(d["date"], "f")
    d = d[(d["date"] >= start) & (d["date"] <= end)]

    fig = go.Figure()
    act = d.drop_duplicates("date").sort_values("date")
    for i, m in enumerate(models):
        s = d[d["model"] == m].sort_values("date")
        if i == 0 and show_ci and s["lower"].notna().all():
            fig.add_trace(go.Scatter(x=pd.concat([s["date"], s["date"][::-1]]),
                                     y=pd.concat([s["upper"], s["lower"][::-1]]),
                                     fill="toself", fillcolor=rgba(ACCENT, BAND), line=dict(width=0), mode="lines",
                                     name=f"{m} 95%", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=s["date"], y=s["pred"], name=m, mode="lines", line=line_style(i)))
    fig.add_trace(go.Scatter(x=act["date"], y=act["actual"], name="actual", mode="lines", line=dict(color=TEXT, width=1.8)))

    skill = mt.loc[best, "skill vs naive %"]
    if target == "return":
        title = f"Nothing beats predicting zero. {best} is the closest."
    elif best == "Naive (last value)":
        title = f"\"Same as last month\" is the hardest model to beat for {short(target).lower()}"
    else:
        title = f"{best} beats naive by {skill:.0f}% on {short(target).lower()}"
    ylab = {"volatility": "Volatility, annualized (0.10 = 10%)",
            "return": "Log return (0.01 = 1%)"}.get(target, NICE.get(target, target))
    st.plotly_chart(style(fig, 480, title, x="Date" if target in ["volatility", "return"] else "Month", y=ylab),
                    config=PLOT_CONFIG)

    if models and show_ci and "95% coverage %" in mt and pd.notna(mt.loc[models[0], "95% coverage %"]):
        cov = mt.loc[models[0], "95% coverage %"]
        if cov < 85:
            callout(f"the {models[0]} band only held {cov:.0f}% of actual values, not 95%. It was sized on errors from "
                    "calm 2023, so it's too narrow.", "Careful")

    if models:
        rows = []
        for m in models:
            s = d[d["model"] == m]
            err = s["actual"] - s["pred"]
            rows.append({"model": m, "MAE": err.abs().mean(), "RMSE": np.sqrt((err ** 2).mean()),
                         "MAPE %": (err / s["actual"]).abs().replace(np.inf, np.nan).mean() * 100})
        st.dataframe(pd.DataFrame(rows).sort_values("RMSE").round(4), hide_index=True)
        if target == "return":
            callout("MAPE means nothing for daily returns (the actual values sit near 0). Read RMSE and MAE.")

# ---------------------------------------------------------------- scoreboard
elif page == "Scoreboard":
    page_title("Scoreboard", "every model, same test period, same metrics")
    c1, c2 = st.columns(2)
    target = c1.selectbox("Target", ["volatility", "return", "fed_funds", "inflation", "unemployment"],
                          format_func=lambda t: NICE.get(t, t))
    d = metrics[metrics["target"] == target].copy()
    series_list = [s for s in ["S&P 500", "NASDAQ", "Dow Jones", "US"] if s in d["series"].unique()]
    which = c2.selectbox("Index", ["Average of all 3"] + series_list) if len(series_list) > 1 else series_list[0]
    metric = st.segmented_control("Metric", ["RMSE", "MAE", "MAPE", "skill vs naive %"], default="RMSE") or "RMSE"
    if target == "return" and metric == "MAPE":
        callout("MAPE means nothing for daily returns (the actual values sit near 0). Read RMSE and MAE.")

    sel = d if which == "Average of all 3" else d[d["series"] == which]
    avg = sel.groupby("model")[metric].mean()
    avg = avg.sort_values(ascending=(metric != "skill vs naive %"))
    winner = avg.index[0]
    colors = [ACCENT if m == winner else FAINT for m in avg.index]
    fig = go.Figure(go.Bar(x=avg.values, y=avg.index, orientation="h", marker_color=colors,
                           text=avg.round(4).values, textposition="outside",
                           textfont=dict(family=MONO, size=14, color=TEXT)))
    fig.update_yaxes(autorange="reversed", tickfont=dict(color=TEXT))
    fig.update_traces(cliponaxis=False)
    xlab = metric + (" (average of 3 indices)" if which == "Average of all 3" else "")
    xlab += "  (higher is better)" if metric == "skill vs naive %" else "  (lower is better)"
    style(fig, 120 + 40 * len(avg), f"{winner} wins on {short(target).lower()}", x=xlab, y="Model")
    fig.update_layout(hovermode=False, showlegend=False, margin=dict(l=8, r=80, t=64, b=8))
    st.plotly_chart(fig, config=PLOT_CONFIG)

    st.subheader("Full table")
    cols = ["series", "model", "MAE", "RMSE", "MAPE", "skill vs naive %"]
    if target == "return":
        cols.insert(5, "Dir. acc %")
    table = d.sort_values(["series", "RMSE"])[cols].reset_index(drop=True)
    col_cfg = {c: st.column_config.NumberColumn(format="%.4f") for c in ["MAE", "RMSE", "MAPE", "skill vs naive %"]}
    if "Dir. acc %" in table:
        # the zero model has no direction, show n/a instead of an empty cell
        table["Dir. acc %"] = table["Dir. acc %"].map(lambda v: "n/a" if pd.isna(v) else f"{v:.1f}")
        col_cfg["Dir. acc %"] = st.column_config.TextColumn(alignment="right")
    st.dataframe(table, hide_index=True, column_config=col_cfg)
    dl_cov = d[d["model"].isin(["LSTM", "GRU"])]["95% coverage %"].dropna()
    if len(dl_cov):
        callout(f"95% bands: the LSTM/GRU bands held only "
                f"{dl_cov.min():.0f}-{dl_cov.max():.0f}% of actual values here, not 95%. They were sized on calm 2023, "
                "so read them as a rough guide only.", "Careful")

# ---------------------------------------------------------------- outlook
else:
    page_title("Outlook", "arima, fit on everything through the latest month, 1 to 12 months ahead")
    c1, c2 = st.columns(2)
    var = c1.selectbox("Variable", ["fed_funds", "inflation", "unemployment", "oil", "sentiment"],
                       format_func=lambda c: NICE.get(c, c))
    horizon = c2.slider("Forecast horizon (months)", 1, 12, 6)

    # fitted once in notebook 07 (section 8) so the dashboard doesn't need statsmodels
    o = outlook[outlook["variable"] == var].sort_values("step").head(horizon)
    order = o["order"].iloc[0]
    y = monthly.set_index("date")[var].loc["2020-08-01":]
    future = pd.DatetimeIndex(o["date"])
    mean = o["forecast"].to_numpy()
    ci95 = o[["low95", "high95"]].to_numpy()
    ci80 = o[["low80", "high80"]].to_numpy()

    fig = go.Figure()
    for ci, a, lab in [(ci95, BAND * 0.7, "95% interval"), (ci80, BAND * 1.4, "80% interval")]:
        fig.add_trace(go.Scatter(x=list(future) + list(future[::-1]), y=list(ci[:, 1]) + list(ci[::-1, 0]),
                                 fill="toself", fillcolor=rgba(ACCENT, a), line=dict(width=0), mode="lines", name=lab,
                                 hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=y.index, y=y.values, name="actual", mode="lines", line=dict(color=TEXT, width=1.8)))
    fig.add_trace(go.Scatter(x=future, y=mean, name=f"forecast, ARIMA{order}", mode="lines+markers",
                             line=dict(color=ACCENT, width=2.5), marker=dict(size=8)))
    direction = "up" if mean[-1] > y.iloc[-1] else "down"
    st.plotly_chart(style(fig, 480, f"{short(var)}: ARIMA points {direction} over the next {horizon} months",
                          x="Month", y=NICE[var]), config=PLOT_CONFIG)

    out = pd.DataFrame({"month": future.strftime("%Y-%m"), "forecast": mean,
                        "low 95%": ci95[:, 0], "high 95%": ci95[:, 1]}).round(2)
    st.dataframe(out, hide_index=True)
    callout("intervals get wide fast. past about 3 months, read these as scenarios, not predictions.")
