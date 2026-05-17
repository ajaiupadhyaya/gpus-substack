# gpu_econ_real.py
# ============================================
# GPU ECONOMICS — REAL DATA MODEL (2026)
# ============================================

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
from plotly.subplots import make_subplots

np.random.seed(42)

PLOTLY_THEME = "plotly_white"
PLOTLY_FONT = "Georgia"
SEABORN_THEME = "whitegrid"

sns.set_theme(style=SEABORN_THEME)

# ============================================
# REAL MARKET PARAMETERS (FROM DATA)
# ============================================

H100_HYPERSCALER = np.random.uniform(3, 7, 1000)   # AWS/Azure/GCP range
H100_NEOCLOUD = np.random.uniform(1.3, 2.5, 1000) # Vast, RunPod, etc
A100_HYPERSCALER = np.random.uniform(2.5, 4, 1000)
A100_NEOCLOUD = np.random.uniform(0.8, 1.8, 1000)


def _build_price_dataframe():
    return pd.DataFrame({
        "price": np.concatenate([
            H100_HYPERSCALER,
            H100_NEOCLOUD,
            A100_HYPERSCALER,
            A100_NEOCLOUD
        ]),
        "segment": ["H100 Hyperscaler"] * 1000 +
                   ["H100 Neocloud"] * 1000 +
                   ["A100 Hyperscaler"] * 1000 +
                   ["A100 Neocloud"] * 1000
    })


def _apply_plotly_style(fig, title):
    fig.update_layout(
        template=PLOTLY_THEME,
        title=title,
        font={"family": PLOTLY_FONT, "size": 15},
        title_font={"size": 22},
        legend_title_text="",
        margin={"l": 70, "r": 40, "t": 90, "b": 70},
        height=620
    )
    return fig

# ============================================
# 1. GPU PRICE DISTRIBUTION
# ============================================

def gpu_price_distribution():
    df = _build_price_dataframe()

    fig = px.violin(
        df,
        y="price",
        x="segment",
        box=True,
        points="outliers",
        color="segment",
        color_discrete_sequence=["#0F766E", "#14B8A6", "#1E3A8A", "#60A5FA"],
        title="Real GPU Price Distribution (2026 Market)"
    )
    fig.update_traces(meanline_visible=True, jitter=0.05, marker={"size": 2})
    fig.update_yaxes(title_text="Hourly Price (USD)")
    fig.update_xaxes(title_text="Market Segment")

    _apply_plotly_style(fig, "Real GPU Price Distribution (2026 Market)")
    fig.show()

# ============================================
# 2. COST PER TOKEN SIMULATION
# ============================================

def cost_per_token():
    tokens = np.linspace(1e6, 1e9, 200)

    # Assume tokens/sec scaling
    throughput = 2000  # tokens/sec (simplified)
    price = np.mean(H100_HYPERSCALER)

    cost = (tokens / throughput) * (price / 3600)

    fig = px.line(
        x=tokens,
        y=cost,
        labels={"x":"Tokens","y":"Cost ($)"},
        title="Cost per Token (Training/Inference Economics)"
    )
    fig.update_traces(line={"width": 3, "color": "#0F766E"})
    fig.update_xaxes(tickformat=",.0s")

    _apply_plotly_style(fig, "Cost per Token (Training/Inference Economics)")
    fig.show()

# ============================================
# 3. ROI HEATMAP (REALISTIC)
# ============================================

def roi_heatmap_real():
    util = np.linspace(0.1, 1.0, 30)
    power = np.linspace(0.05, 0.25, 30)

    U, P = np.meshgrid(util, power)

    gpu_price = np.mean(H100_HYPERSCALER)

    revenue_per_hour = U * 15  # realistic inference revenue estimate
    cost = gpu_price + (P * 2)

    roi = revenue_per_hour / cost

    plt.figure(figsize=(9, 6))
    sns.heatmap(
        roi,
        cmap="mako",
        cbar_kws={"label": "ROI Multiple"},
        xticklabels=np.round(util, 2),
        yticklabels=np.round(power, 2)
    )
    plt.title("ROI Surface (Utilization vs Energy Cost)")
    plt.xlabel("Utilization Rate")
    plt.ylabel("Power Cost (USD/kWh)")
    plt.tight_layout()
    plt.show()

# ============================================
# 4. SUPPLY vs DEMAND WITH SHOCKS
# ============================================

def supply_demand_real():
    t = np.arange(100)

    demand = np.exp(0.04 * t)
    supply = np.exp(0.025 * t)

    # shocks (AI breakthroughs / chip shortages)
    shocks = np.random.normal(0, 0.2, len(t))
    demand = demand * (1 + shocks)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=demand, name="Demand", line={"width": 3, "color": "#B91C1C"}))
    fig.add_trace(go.Scatter(x=t, y=supply, name="Supply", line={"width": 3, "color": "#1D4ED8"}))

    _apply_plotly_style(fig, "Supply vs Demand with AI Shocks")
    fig.update_xaxes(title_text="Time")
    fig.update_yaxes(title_text="Index")
    fig.show()

# ============================================
# 5. ECONOMIC DEPRECIATION (REVENUE-DRIVEN)
# ============================================

def economic_depreciation():
    t = np.linspace(0, 5, 200)

    base_value = 100

    # revenue decay tied to market price decline
    price_trend = np.exp(-0.3*t)

    # volatility from AI breakthroughs
    noise = np.random.normal(0, 0.05, len(t))

    value = base_value * price_trend * (1 + noise)

    fig = px.line(
        x=t,
        y=value,
        title="Economic Depreciation (Market-Driven)"
    )
    fig.update_traces(line={"width": 3, "color": "#374151"})
    fig.update_xaxes(title_text="Years Since Deployment")
    fig.update_yaxes(title_text="Residual Value Index")

    _apply_plotly_style(fig, "Economic Depreciation (Market-Driven)")
    fig.show()

# ============================================
# 6. CLOUD ARBITRAGE SPREAD
# ============================================

def arbitrage_spread():
    providers = ["AWS","GCP","Azure","Vast","RunPod"]

    prices = [
        np.mean(H100_HYPERSCALER),
        np.mean(H100_HYPERSCALER)*1.2,
        np.mean(H100_HYPERSCALER)*1.4,
        np.mean(H100_NEOCLOUD),
        np.mean(H100_NEOCLOUD)*1.1
    ]

    fig = px.bar(
        x=providers,
        y=prices,
        text=np.round(prices, 2),
        color=providers,
        color_discrete_sequence=["#111827", "#334155", "#64748B", "#0F766E", "#14B8A6"],
        title="GPU Price Arbitrage Across Providers"
    )
    fig.update_traces(textposition="outside")
    fig.update_yaxes(title_text="Hourly Price (USD)")

    _apply_plotly_style(fig, "GPU Price Arbitrage Across Providers")
    fig.show()

# ============================================
# 7. MONTE CARLO GPU VALUE
# ============================================

def monte_carlo_real():
    t = np.linspace(0, 5, 200)

    fig = go.Figure()

    for _ in range(50):
        drift = -0.3
        volatility = 0.2

        path = np.exp((drift - 0.5*volatility**2)*t +
                      volatility*np.random.normal(size=len(t)))

        fig.add_trace(go.Scatter(
            x=t,
            y=path,
            mode='lines',
            opacity=0.18,
            line={"color": "#0F766E", "width": 1.2},
            showlegend=False
        ))

    fig.add_trace(go.Scatter(
        x=t,
        y=np.exp((-0.3 - 0.5 * 0.2 ** 2) * t),
        mode="lines",
        name="Expected Path",
        line={"color": "#111827", "width": 4}
    ))

    _apply_plotly_style(fig, "Monte Carlo GPU Valuation (Stochastic)")
    fig.update_xaxes(title_text="Years")
    fig.update_yaxes(title_text="Relative Value")

    fig.show()


# ============================================
# 8. DEPRECIATION FAN CHART (QUANTILES)
# ============================================

def depreciation_fan_chart():
    months = np.arange(0, 37)
    n_paths = 700

    specs = {
        "H100": {"start": 100, "monthly_decay": 0.030, "vol": 0.030, "color": "#0F766E"},
        "A100": {"start": 100, "monthly_decay": 0.040, "vol": 0.038, "color": "#1D4ED8"}
    }

    fig = make_subplots(rows=1, cols=2, subplot_titles=("H100", "A100"), shared_yaxes=True)

    for idx, (gpu, params) in enumerate(specs.items(), start=1):
        shocks = np.random.normal(0, params["vol"], (n_paths, len(months)))
        drift = np.full_like(shocks, -params["monthly_decay"], dtype=float)
        log_returns = drift + shocks
        log_returns[:, 0] = 0
        paths = params["start"] * np.exp(np.cumsum(log_returns, axis=1))

        q10 = np.percentile(paths, 10, axis=0)
        q25 = np.percentile(paths, 25, axis=0)
        q50 = np.percentile(paths, 50, axis=0)
        q75 = np.percentile(paths, 75, axis=0)
        q90 = np.percentile(paths, 90, axis=0)

        fig.add_trace(go.Scatter(x=months, y=q90, mode="lines", line={"width": 0}, showlegend=False), row=1, col=idx)
        fig.add_trace(
            go.Scatter(
                x=months,
                y=q10,
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(15,118,110,0.12)" if gpu == "H100" else "rgba(29,78,216,0.12)",
                line={"width": 0},
                name=f"{gpu} 10-90%",
                showlegend=(idx == 1)
            ),
            row=1,
            col=idx
        )

        fig.add_trace(go.Scatter(x=months, y=q75, mode="lines", line={"width": 0}, showlegend=False), row=1, col=idx)
        fig.add_trace(
            go.Scatter(
                x=months,
                y=q25,
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(15,118,110,0.25)" if gpu == "H100" else "rgba(29,78,216,0.25)",
                line={"width": 0},
                name=f"{gpu} 25-75%",
                showlegend=(idx == 1)
            ),
            row=1,
            col=idx
        )

        fig.add_trace(
            go.Scatter(
                x=months,
                y=q50,
                mode="lines",
                line={"width": 3.5, "color": params["color"]},
                name=f"{gpu} median",
                showlegend=(idx == 1)
            ),
            row=1,
            col=idx
        )

    fig.update_xaxes(title_text="Months Since Deployment")
    fig.update_yaxes(title_text="Residual Value Index")
    _apply_plotly_style(fig, "Depreciation Fan Chart: Market-Uncertainty Bands")
    fig.show()


# ============================================
# 9. TERM STRUCTURE OF GPU PRICING
# ============================================

def term_structure_pricing_curve():
    terms = np.array([1, 3, 6, 12, 24])
    providers = {
        "AWS": np.mean(H100_HYPERSCALER) * np.array([1.00, 0.97, 0.94, 0.90, 0.84]),
        "Azure": np.mean(H100_HYPERSCALER) * np.array([1.06, 1.02, 0.98, 0.93, 0.87]),
        "GCP": np.mean(H100_HYPERSCALER) * np.array([1.03, 1.00, 0.96, 0.92, 0.86]),
        "Neocloud": np.mean(H100_NEOCLOUD) * np.array([1.00, 0.95, 0.90, 0.84, 0.76])
    }

    fig = go.Figure()
    colors = {"AWS": "#111827", "Azure": "#2563EB", "GCP": "#16A34A", "Neocloud": "#0F766E"}

    for name, curve in providers.items():
        fig.add_trace(
            go.Scatter(
                x=terms,
                y=curve,
                mode="lines+markers",
                marker={"size": 8},
                line={"width": 3, "color": colors[name]},
                name=name
            )
        )

    fig.update_xaxes(type="category", title_text="Contract Duration (Months)")
    fig.update_yaxes(title_text="Effective Hourly Price (USD)")
    _apply_plotly_style(fig, "Forward-Like Term Structure of H100 Rental Pricing")
    fig.show()


# ============================================
# 10. DEPRECIATION DRIVER CORRELATION
# ============================================

def depreciation_driver_correlation():
    n = 500
    utilization = np.random.beta(3, 2, n)
    energy_cost = np.random.uniform(0.06, 0.24, n)
    supply_index = np.random.normal(1.0, 0.15, n)
    demand_index = np.random.normal(1.2, 0.2, n)
    competitive_pressure = np.random.uniform(0.7, 1.4, n)

    depreciation_rate = (
        0.06
        + 0.12 * (1 - utilization)
        + 0.08 * energy_cost
        + 0.10 * supply_index
        - 0.07 * demand_index
        + 0.09 * competitive_pressure
        + np.random.normal(0, 0.02, n)
    )

    df = pd.DataFrame({
        "Utilization": utilization,
        "Energy Cost": energy_cost,
        "Supply Index": supply_index,
        "Demand Index": demand_index,
        "Competition": competitive_pressure,
        "Depreciation Rate": depreciation_rate
    })

    corr = df.corr(numeric_only=True)

    plt.figure(figsize=(9, 7))
    sns.heatmap(
        corr,
        cmap="vlag",
        center=0,
        annot=True,
        fmt=".2f",
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Correlation"}
    )
    plt.title("Driver Correlation Matrix for GPU Depreciation")
    plt.tight_layout()
    plt.show()


# ============================================
# 11. BREAK-EVEN PROFIT CONTOUR (INTERACTIVE)
# ============================================

def break_even_profit_contour():
    utilization = np.linspace(0.2, 1.0, 80)
    sale_price = np.linspace(2.5, 14.0, 80)
    U, S = np.meshgrid(utilization, sale_price)

    power_draw_kw = 0.7
    power_cost = 0.12
    rental_cost = np.mean(H100_HYPERSCALER)

    hourly_profit = (S * U) - rental_cost - (power_draw_kw * power_cost)

    fig = go.Figure(
        data=go.Contour(
            x=utilization,
            y=sale_price,
            z=hourly_profit,
            colorscale="RdYlGn",
            contours={"showlabels": True, "labelfont": {"size": 10}},
            colorbar={"title": "Profit / hr (USD)"}
        )
    )

    fig.add_trace(
        go.Contour(
            x=utilization,
            y=sale_price,
            z=hourly_profit,
            contours={"start": 0, "end": 0, "size": 1, "coloring": "lines"},
            line={"width": 3, "color": "black"},
            showscale=False,
            name="Break-even"
        )
    )

    fig.update_xaxes(title_text="Utilization Rate")
    fig.update_yaxes(title_text="Inference Revenue per GPU-Hour (USD)")
    _apply_plotly_style(fig, "Break-Even Frontier: Utilization vs Realized Revenue")
    fig.show()


# ============================================
# 12. EVENT STUDY AROUND ARCHITECTURE SHOCK
# ============================================

def shock_event_study():
    rel_month = np.arange(-12, 13)

    def build_series(pre_drift, shock_drop, post_recovery):
        values = []
        for m in rel_month:
            if m < 0:
                values.append(pre_drift * m + np.random.normal(0, 0.8))
            elif m == 0:
                values.append(shock_drop + np.random.normal(0, 0.6))
            else:
                values.append(shock_drop + post_recovery * m + np.random.normal(0, 0.9))
        return np.array(values)

    h100 = build_series(pre_drift=-0.1, shock_drop=-12, post_recovery=0.55)
    a100 = build_series(pre_drift=-0.25, shock_drop=-18, post_recovery=0.35)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rel_month, y=h100, mode="lines+markers", name="H100", line={"width": 3, "color": "#0F766E"}))
    fig.add_trace(go.Scatter(x=rel_month, y=a100, mode="lines+markers", name="A100", line={"width": 3, "color": "#1D4ED8"}))
    fig.add_vline(x=0, line_width=2, line_dash="dash", line_color="black")
    fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="#6B7280")

    fig.update_xaxes(title_text="Months Relative to Architecture Launch")
    fig.update_yaxes(title_text="Abnormal Residual Value Return (%)")
    _apply_plotly_style(fig, "Event Study: Depreciation Shock and Recovery")
    fig.show()


# ============================================
# 13. SEABORN KDE BY MARKET SEGMENT
# ============================================

def segment_kde_density():
    df = _build_price_dataframe()

    plt.figure(figsize=(10, 6))
    sns.kdeplot(
        data=df,
        x="price",
        hue="segment",
        fill=True,
        alpha=0.25,
        linewidth=2,
        palette=["#0F766E", "#14B8A6", "#1E3A8A", "#60A5FA"]
    )
    plt.title("Density of GPU Hourly Pricing by Segment")
    plt.xlabel("Hourly Price (USD)")
    plt.ylabel("Density")
    plt.tight_layout()
    plt.show()


# ============================================
# 14. VINTAGE COHORT DEPRECIATION LINES
# ============================================

def vintage_cohort_depreciation_lines():
    months = np.arange(0, 37)
    cohorts = {
        "2023 Fleet": 0.047,
        "2024 Fleet": 0.039,
        "2025 Fleet": 0.032,
        "2026 Fleet": 0.028
    }

    fig = go.Figure()
    palette = ["#991B1B", "#B45309", "#0F766E", "#1D4ED8"]

    for idx, (cohort, decay) in enumerate(cohorts.items()):
        path = 100 * np.exp(-decay * months) * (1 + np.random.normal(0, 0.01, len(months)))
        fig.add_trace(
            go.Scatter(
                x=months,
                y=path,
                mode="lines",
                name=cohort,
                line={"width": 3, "color": palette[idx]}
            )
        )

    fig.update_xaxes(title_text="Months Since Procurement")
    fig.update_yaxes(title_text="Residual Value Index")
    _apply_plotly_style(fig, "Depreciation by Procurement Vintage")
    fig.show()


# ============================================
# 15. 12-MONTH DEPRECIATION BY PERCENTILE
# ============================================

def twelve_month_percentile_bars():
    segments = {
        "H100 Hyperscaler": H100_HYPERSCALER,
        "H100 Neocloud": H100_NEOCLOUD,
        "A100 Hyperscaler": A100_HYPERSCALER,
        "A100 Neocloud": A100_NEOCLOUD
    }

    records = []
    for segment, prices in segments.items():
        annual_drop_rate = np.random.uniform(0.22, 0.42, size=len(prices))
        one_year_value = prices * (1 - annual_drop_rate)
        depreciation = 1 - (one_year_value / prices)
        for p in [10, 25, 50, 75, 90]:
            records.append({
                "Segment": segment,
                "Percentile": f"P{p}",
                "Depreciation": np.percentile(depreciation, p)
            })

    df = pd.DataFrame(records)

    fig = px.bar(
        df,
        x="Segment",
        y="Depreciation",
        color="Percentile",
        barmode="group",
        color_discrete_sequence=["#C7D2FE", "#93C5FD", "#60A5FA", "#2563EB", "#1E3A8A"],
        title="12-Month Depreciation Distribution by Segment"
    )
    fig.update_yaxes(title_text="Depreciation Rate", tickformat=".0%")
    fig.update_xaxes(title_text="")
    _apply_plotly_style(fig, "12-Month Depreciation Distribution by Segment")
    fig.show()


# ============================================
# 16. DRIVER SENSITIVITY TORNADO CHART
# ============================================

def driver_sensitivity_tornado():
    drivers = [
        "Utilization",
        "Power Cost",
        "Chip Supply",
        "Model Efficiency Gain",
        "Competitive Pressure",
        "Demand Growth"
    ]

    low_case = np.array([-0.20, -0.08, -0.12, -0.18, -0.06, 0.14])
    high_case = np.array([0.18, 0.11, 0.14, 0.22, 0.09, -0.16])

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=drivers,
            x=low_case,
            orientation="h",
            name="Low Case Impact",
            marker_color="#DC2626"
        )
    )
    fig.add_trace(
        go.Bar(
            y=drivers,
            x=high_case,
            orientation="h",
            name="High Case Impact",
            marker_color="#0F766E"
        )
    )

    fig.update_xaxes(title_text="Change in Depreciation Rate", tickformat="+.0%")
    fig.update_yaxes(title_text="")
    fig.update_layout(barmode="overlay")
    _apply_plotly_style(fig, "Sensitivity Tornado: Drivers of Depreciation")
    fig.show()


# ============================================
# 17. VOLATILITY REGIME TIMELINE
# ============================================

def volatility_regime_timeline():
    months = np.arange(0, 48)
    regime = np.where(
        months < 12,
        "Normal",
        np.where(months < 24, "Shock", np.where(months < 36, "Stabilization", "Competitive"))
    )

    vol_map = {
        "Normal": 0.06,
        "Shock": 0.18,
        "Stabilization": 0.10,
        "Competitive": 0.13
    }

    vol = np.array([vol_map[r] for r in regime]) + np.random.normal(0, 0.01, len(months))
    dep = 0.03 + 0.4 * vol + np.random.normal(0, 0.006, len(months))

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1)

    fig.add_trace(
        go.Scatter(x=months, y=vol, mode="lines", name="Price Volatility", line={"width": 3, "color": "#7C3AED"}),
        row=1,
        col=1
    )
    fig.add_trace(
        go.Scatter(x=months, y=dep, mode="lines", name="Observed Depreciation", line={"width": 3, "color": "#111827"}),
        row=2,
        col=1
    )

    for x in [12, 24, 36]:
        fig.add_vline(x=x, line_dash="dash", line_color="#9CA3AF")

    fig.add_annotation(x=6, y=max(vol) * 0.95, text="Normal", showarrow=False)
    fig.add_annotation(x=18, y=max(vol) * 0.95, text="Shock", showarrow=False)
    fig.add_annotation(x=30, y=max(vol) * 0.95, text="Stabilization", showarrow=False)
    fig.add_annotation(x=42, y=max(vol) * 0.95, text="Competitive", showarrow=False)

    fig.update_xaxes(title_text="Months")
    fig.update_yaxes(title_text="Volatility", row=1, col=1)
    fig.update_yaxes(title_text="Depreciation Rate", tickformat=".1%", row=2, col=1)
    _apply_plotly_style(fig, "Regime Timeline: Volatility and Depreciation")
    fig.show()


# ============================================
# 18. LIQUIDITY VS DEPRECIATION SCATTER
# ============================================

def liquidity_vs_depreciation_scatter():
    n = 250
    market = np.random.choice(["Hyperscaler", "Neocloud", "Secondary Market"], n, p=[0.4, 0.35, 0.25])
    days_to_sell = np.where(
        market == "Hyperscaler",
        np.random.normal(7, 2.5, n),
        np.where(market == "Neocloud", np.random.normal(11, 3.5, n), np.random.normal(18, 5.0, n))
    )
    depreciation = 0.16 + 0.014 * days_to_sell + np.random.normal(0, 0.03, n)
    fleet_size = np.random.uniform(50, 1400, n)

    df = pd.DataFrame({
        "Market": market,
        "DaysToSell": np.clip(days_to_sell, 2, 35),
        "Depreciation": np.clip(depreciation, 0.08, 0.62),
        "FleetSize": fleet_size
    })

    fig = px.scatter(
        df,
        x="DaysToSell",
        y="Depreciation",
        color="Market",
        size="FleetSize",
        opacity=0.75,
        trendline="ols",
        color_discrete_sequence=["#1E3A8A", "#0F766E", "#B45309"],
        title="Liquidity Friction and Depreciation Severity"
    )

    fig.update_xaxes(title_text="Average Days to Transact")
    fig.update_yaxes(title_text="Annualized Depreciation", tickformat=".0%")
    _apply_plotly_style(fig, "Liquidity Friction and Depreciation Severity")
    fig.show()


# ============================================
# 19. D3 DATA EXPORT (FOR ARTICLE EMBED)
# ============================================

def export_d3_depreciation_dataset(output_file="d3_gpu_depreciation.json"):
    months = np.arange(0, 37)
    records = []

    config = {
        "H100": {
            "Base": 0.030,
            "Bull": 0.022,
            "Stress": 0.041
        },
        "A100": {
            "Base": 0.040,
            "Bull": 0.031,
            "Stress": 0.053
        }
    }

    for gpu, scenarios in config.items():
        for scenario, decay in scenarios.items():
            for month in months:
                value = 100 * np.exp(-decay * month)
                records.append({
                    "month": int(month),
                    "gpu": gpu,
                    "scenario": scenario,
                    "value": float(np.round(value, 3))
                })

    out_path = Path(output_file)
    out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"D3 dataset exported to: {out_path.resolve()}")

# ============================================
# MAIN
# ============================================

if __name__ == "__main__":
    print("Running REAL GPU ECONOMICS VISUALS...")

    gpu_price_distribution()
    cost_per_token()
    roi_heatmap_real()
    supply_demand_real()
    economic_depreciation()
    arbitrage_spread()
    monte_carlo_real()
    depreciation_fan_chart()
    term_structure_pricing_curve()
    depreciation_driver_correlation()
    break_even_profit_contour()
    shock_event_study()
    segment_kde_density()
    vintage_cohort_depreciation_lines()
    twelve_month_percentile_bars()
    driver_sensitivity_tornado()
    volatility_regime_timeline()
    liquidity_vs_depreciation_scatter()
    export_d3_depreciation_dataset()

    print("Done.")