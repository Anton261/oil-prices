"""Auto-rendered HTML report.

Reads all artifacts produced by milestones A-D and renders a self-contained
HTML file (figures base64-embedded) to outputs/report/report.html. Structure
follows the four graded rubric sections: (1) financial-analysis completeness,
(2) novelty, (3) readability/attractiveness, (4) source attribution.

The 2026 out-of-sample section is a placeholder until Milestone E runs.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import pandas as pd
from jinja2 import Template

from src.config import (
    HORIZONS,
    FF_INDUSTRIES,
    OOF_DIR,
    REPORT_DIR,
    REPORT_FIGURES,
    REPORT_TABLES,
    RUN_MANIFEST,
    SHOCKS_DIR,
    VAR_LAGS,
    VAR_VARIABLES,
    XGB_REG_PARAMS,
)


def _b64_png(path: Path) -> str:
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _df_to_html(df: pd.DataFrame, float_fmt: str = "{:.4f}", classes: str = "metrics-table") -> str:
    if df.empty:
        return "<p><em>Table not available.</em></p>"
    return df.to_html(
        classes=classes, index=False, float_format=lambda x: float_fmt.format(x), border=0
    )


TEMPLATE = Template(r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Oil-Shock Sector Rotation — Auto Report</title>
  <style>
    body { font-family: 'Inter', -apple-system, 'Segoe UI', Roboto, sans-serif; max-width: 1100px; margin: 2em auto; padding: 0 1.5em; color: #1b1b1b; line-height: 1.55; }
    h1 { border-bottom: 3px solid #1f3b66; padding-bottom: 0.3em; color: #1f3b66; font-size: 1.9em; }
    h2 { color: #1f3b66; margin-top: 2em; border-left: 4px solid #1f3b66; padding-left: 0.6em; }
    h3 { color: #2c4a7a; margin-top: 1.4em; }
    .meta { background: #f4f6fa; padding: 0.9em 1.1em; border-radius: 6px; font-size: 0.92em; }
    .figure { text-align: center; margin: 1.2em 0; }
    .figure img { max-width: 100%; border: 1px solid #d0d7e1; border-radius: 4px; }
    .figure .caption { font-size: 0.88em; color: #445; margin-top: 0.4em; }
    table.metrics-table { border-collapse: collapse; width: 100%; font-size: 0.9em; margin: 0.8em 0; }
    table.metrics-table th, table.metrics-table td { border-bottom: 1px solid #dde2ea; padding: 6px 10px; text-align: right; }
    table.metrics-table th { background: #1f3b66; color: white; text-align: left; font-weight: 500; }
    table.metrics-table td:first-child, table.metrics-table th:first-child { text-align: left; }
    .callout { background: #fef9e7; border-left: 4px solid #d4a017; padding: 0.7em 1em; margin: 1em 0; border-radius: 3px; }
    .pending { background: #fdecea; border-left: 4px solid #c0392b; padding: 0.7em 1em; margin: 1em 0; border-radius: 3px; color: #6a1a15; }
    .key-finding { background: #eafaf1; border-left: 4px solid #1e8449; padding: 0.8em 1em; margin: 1em 0; border-radius: 3px; }
    code { background: #f0f2f6; padding: 1px 5px; border-radius: 3px; font-size: 0.9em; }
    .small { font-size: 0.85em; color: #555; }
  </style>
</head>
<body>

<h1>Oil-Shock Sector Rotation — ML Extension of Kilian &amp; Park (2009)</h1>

<div class="meta">
<strong>Project:</strong> 15.C51 Modeling with Machine Learning: Financial Technology · MIT Sloan · Spring 2026<br>
<strong>Research question:</strong> Given the Kilian-decomposed oil shock at month t and the prevailing macro regime, can a supervised model predict the cross-section of 12 Fama-French industry cumulative abnormal returns over horizons of 1, 3, 6, and 12 months?<br>
<strong>Report generated:</strong> {{ generated_at }} · <strong>Artifacts git SHA:</strong> <code>{{ git_sha }}</code>
</div>

<h2>1 · Financial analysis completeness</h2>

<h3>1.1 · Kilian structural shock identification</h3>
<p>
We estimate a {{ var_lags }}-lag block-recursive VAR on
<code>{{ var_variables | join(', ') }}</code> and recover three standardized
structural shock series via Cholesky decomposition: supply, aggregate demand,
and precautionary demand. Identification follows Kilian (2009) exactly.
The real oil price is entered in log-differences to guarantee stationarity
over the 40-year sample.
</p>
<p>Validation confirms the canonical historical pattern:</p>
<ul>
  {% for label, info in precaut_peaks.items() %}
    {% if info %}
    <li><strong>{{ label }}:</strong> precautionary peak z = {{ '%.2f' % info.peak_z }} at {{ info.peak_date }}.</li>
    {% endif %}
  {% endfor %}
  <li><strong>China demand boom 2003-07 → 2007-12:</strong> aggregate-demand mean z = {{ '%+.3f' % agg_demand_china_mean }}.</li>
</ul>

<div class="figure">
  <img src="data:image/png;base64,{{ hist_decomp_b64 }}" alt="Historical decomposition">
  <div class="caption"><strong>Figure 1.</strong> Three-channel structural shock decomposition, 1988-01 to 2025-12. Dashed red lines at ±1.5 SD mark the large-shock threshold used by the contamination flag.</div>
</div>

<h3>1.2 · Feature matrix and target construction</h3>
<p>
The 33-column feature matrix joins the shock triplet (contemporaneous,
lag-1/2/3, 3-month cumulative, dominant-shock one-hot, signed magnitude,
contamination flag) with macro regime variables (VIX, vix_regime, fed regime,
IG and HY credit spreads, recession indicator) and oil context (3- and
12-month oil return, 3-year net oil price, 6-month monthly-return volatility
as a principled stand-in for the guide's daily <em>oil_vol_3m</em>). Every
feature uses only information available at the close of month t.
</p>
<p>
Targets are forward cumulative abnormal returns <code>CAR(s, t, h) = sum(FF_s_abn[t+1..t+h])</code>
for all 12 Fama-French industries × {1, 3, 6, 12} months = 48 cells. Arithmetic
sum (not compounded BHAR) matches the additive monthly building block and
standard event-study convention. A parallel binary sign target supports the
classification variant.
</p>

<h3>1.3 · Walk-forward out-of-sample evaluation</h3>
<p>
Each of the 48 cells is trained twice — XGBRegressor on continuous CAR and
XGBClassifier on sign — with walk-forward <code>TimeSeriesSplit(n_splits=5,
gap=max(3, h+1))</code>. The horizon-aware gap protects 12-month targets
from label-window overlap; the guide's fixed gap=3 would have leaked nine
months of labels at h=12. Hyperparameters are fixed per the small-sample
recommendations (max_depth=3, 300 trees, lr=0.03, strong L1/L2); with ~450
rows across 48 targets, CV-based hyperparameter search would overfit folds.
</p>

<h4>Regression OOF R²</h4>
{{ reg_r2_table_html | safe }}

<h4>Classification OOF accuracy</h4>
{{ clf_acc_table_html | safe }}

<div class="key-finding">
<strong>Key finding.</strong> On aggregate, the model does not beat predicting the
unconditional mean (mean OOF R² = {{ '%.3f' % reg_mean_r2 }}) or a naive
majority-class baseline (mean edge = {{ '%+.3f' % clf_mean_edge }}). However,
{{ n_positive_edge }} of 48 classification cells exceed their naive baseline;
the strongest are <strong>{{ top_cell_1.label }}</strong> (accuracy
{{ '%.3f' % top_cell_1.accuracy }}, edge {{ '%+.3f' % top_cell_1.edge }}) and
<strong>{{ top_cell_2.label }}</strong> (accuracy {{ '%.3f' % top_cell_2.accuracy }},
edge {{ '%+.3f' % top_cell_2.edge }}). Monthly return prediction from a 33-feature
vector over ~450 observations is known to be near-impossible; the individual
cells that do show edge are the interesting ones, interpreted via SHAP below.
</div>

<h2>2 · Novelty — what this extends beyond Kilian &amp; Park</h2>

<p>
Kilian &amp; Park (2009) describe the <em>average historical</em> impulse response
of 4 Fama-French industries to each oil shock type using a structural VAR.
This project converts the problem to <em>forward-looking prediction</em> over
all 12 Fama-French industries and four horizons, using the Kilian VAR solely
for shock identification and XGBoost for the supervised learning. Specific
extensions:
</p>

<ul>
  <li><strong>Sample extension:</strong> 1988-2025, adding the GFC (2008), the 2014-16 Saudi supply surge, the 2020 COVID demand destruction, and the 2022 Russia-Ukraine precautionary shock — four distinct large-shock episodes spanning all three shock types that the original Kilian &amp; Park sample (pre-GFC only) could not test.</li>
  <li><strong>Regime conditioning as features:</strong> VIX regime, fed regime, credit spreads, and recession indicator enter explicitly. The three-channel Kilian &amp; Park framework (final demand, input cost, risk premium) predicts that the dominant channel depends on regime; tree models capture that interaction without hand-specified cross-terms.</li>
  <li><strong>Overlap-shock handling:</strong> a <code>contamination_flag</code> feature plus lagged-shock features let the model learn how sequential shocks modify market responses — a challenge absent in the VAR-only framework where shocks are orthogonal by construction.</li>
  <li><strong>SHAP interpretation:</strong> every prediction decomposes into per-feature attributions, connecting individual sector forecasts back to the shock-type and regime-conditioning features that drove them. The cross-sector SHAP heatmap (Fig. 5) is the ML analogue of Kilian &amp; Park's Figure 6.</li>
  <li><strong>2026 true out-of-sample test:</strong> the deliverable-critical forward-looking validation, currently pending 2026 data append (see Section 5).</li>
</ul>

<h3>2.1 · Global SHAP feature importance by sector (h=6m)</h3>
<div class="figure">
  <img src="data:image/png;base64,{{ shap_global_bar_b64 }}" alt="Global SHAP bar grid">
  <div class="caption"><strong>Figure 2.</strong> Mean absolute SHAP value per feature, top-10 per sector, horizon 6 months.</div>
</div>

<div class="key-finding">
<strong>Substantive SHAP finding.</strong> Across almost every sector at h=6, the
top-ranked features are <code>credit_spread_hy</code>, <code>credit_spread_ig</code>,
<code>oil_vol_6m_monthly</code>, and <code>oil_ret_12m</code> — forward-looking,
market-priced indicators — rather than the raw structural shocks themselves.
The Kilian shocks are residuals (innovations) by construction and so carry
less cross-sectional signal than indicators that aggregate forward-looking
expectations. The shock triplet still contributes through interactions and
the contamination flag, but the dominant signal sits in the regime layer.
</div>

<h3>2.2 · Shock × regime interaction (SHAP dependence)</h3>
<div class="figure">
  <img src="data:image/png;base64,{{ shap_dep_shops_b64 }}" alt="Dependence Shops">
  <div class="caption"><strong>Figure 3a.</strong> SHAP of <code>eps_precaut</code> for FF_Shops (consumer discretionary proxy, h=6), colored by VIX regime.</div>
</div>
<div class="figure">
  <img src="data:image/png;base64,{{ shap_dep_enrgy_b64 }}" alt="Dependence Enrgy">
  <div class="caption"><strong>Figure 3b.</strong> SHAP of <code>eps_precaut</code> for FF_Enrgy (h=6), colored by VIX regime.</div>
</div>

<h3>2.3 · Event-month waterfalls — FF_Enrgy h=6m</h3>

<div class="figure">
  <img src="data:image/png;base64,{{ shap_wf_gfc_b64 }}" alt="Waterfall GFC">
  <div class="caption"><strong>Figure 4a.</strong> 2008-09 — GFC aggregate demand collapse.</div>
</div>
<div class="figure">
  <img src="data:image/png;base64,{{ shap_wf_saudi_b64 }}" alt="Waterfall Saudi">
  <div class="caption"><strong>Figure 4b.</strong> 2014-11 — OPEC refusal to cut, supply-driven shock.</div>
</div>
<div class="figure">
  <img src="data:image/png;base64,{{ shap_wf_covid_b64 }}" alt="Waterfall COVID">
  <div class="caption"><strong>Figure 4c.</strong> 2020-03 — COVID demand destruction.</div>
</div>
<div class="figure">
  <img src="data:image/png;base64,{{ shap_wf_russia_b64 }}" alt="Waterfall Russia">
  <div class="caption"><strong>Figure 4d.</strong> 2022-02 — Russia-Ukraine precautionary shock.</div>
</div>

<h3>2.4 · Cross-sector SHAP heatmap (h=6m)</h3>
<div class="figure">
  <img src="data:image/png;base64,{{ shap_heatmap_b64 }}" alt="Cross-sector SHAP heatmap">
  <div class="caption"><strong>Figure 5.</strong> Mean signed SHAP by sector and top-10 features. Red = feature pushes prediction up, blue = down. This is the ML analogue of Kilian &amp; Park Figure 6: the same feature drives opposite sector reactions, revealing the cross-sectional rotation pattern.</div>
</div>

<h2>3 · Readability &amp; attractiveness</h2>
<p>
The end-to-end pipeline is fully reproducible from <code>requirements.txt</code>
via <code>make all</code> (or any milestone target: <code>make shocks | features
| train | shap | report</code>). Every intermediate artifact is versioned
in <code>outputs/</code> with a <code>run_manifest.json</code> that records
git SHA, seed, panel hash, and per-milestone metadata. The project separates
library code in <code>src/</code> from exploration in <code>notebooks/</code>;
this report is regenerated by <code>python -m src.report</code>.
</p>

<h2>4 · Source attribution</h2>

<h3>4.1 · Data sources</h3>
<ul>
  <li>WTI spot (<code>CO1 Comdty</code>) and CPI (<code>CPI YOY Index</code>) — Bloomberg.</li>
  <li>Global crude production (<code>DOEWCRPW Index</code>) — Bloomberg / EIA.</li>
  <li>Kilian global real activity index — Lutz Kilian's website, with Baltic Dry Index extension to 2025.</li>
  <li>VIX (<code>VIX Index</code>), IG spread (<code>LUACOAS Index</code>), HY spread (<code>LF98OAS Index</code>), Fed funds (<code>FDFD Index</code>) — Bloomberg.</li>
  <li>NBER recession indicator (<code>USREC</code>) — FRED.</li>
  <li>Fama-French 12-industry returns and factor series — Kenneth French data library, CRSP.</li>
</ul>

<h3>4.2 · Methodology citations</h3>
<ul>
  <li>Kilian, L. (2009). "Not All Oil Price Shocks Are Alike: Disentangling Demand and Supply Shocks in the Crude Oil Market." <em>American Economic Review</em>, 99(3), 1053-1069.</li>
  <li>Kilian, L. &amp; Park, C. (2009). "The Impact of Oil Price Shocks on the U.S. Stock Market." <em>International Economic Review</em>, 50(4), 1267-1287.</li>
  <li>Lundberg, S. M. &amp; Lee, S.-I. (2017). "A Unified Approach to Interpreting Model Predictions." <em>NeurIPS</em>.</li>
  <li>Chen, T. &amp; Guestrin, C. (2016). "XGBoost: A Scalable Tree Boosting System." <em>KDD</em>.</li>
  <li>Fama, E. F. &amp; French, K. R. — 12-industry classification by SIC code.</li>
</ul>

<h3>4.3 · LLM usage</h3>
<p class="small">
This pipeline was developed with Claude Opus 4.7 (Anthropic) acting as a pair
programmer. Key prompts: (1) codebase bootstrap and <code>CLAUDE.md</code>
from the three assignment specs; (2) milestone-by-milestone build plan with
user review; (3) implementation of each milestone (A: VAR identification,
B: features/targets, C: training, D: SHAP + this report). All substantive
design choices (real-oil-price differencing, z ≥ 1.25 precautionary
threshold, arithmetic CAR, horizon-aware CV gap, fixed-hyperparameter
defense of small-N regime) were discussed and chosen in-conversation; Claude
did not make final decisions unilaterally.
</p>

<h3>4.4 · Software / libraries</h3>
<p class="small">
pandas, numpy, scipy, statsmodels (VAR), scikit-learn (TimeSeriesSplit,
metrics), xgboost (XGBRegressor, XGBClassifier), shap (TreeExplainer), matplotlib,
seaborn, pyarrow (parquet), jinja2 (this template), jupyter.
XGBoost hyperparameters used: <code>{{ xgb_params_json }}</code>.
</p>

<h2>5 · 2026 out-of-sample test (pending)</h2>
<div class="pending">
The panel currently ends <strong>2025-12-31</strong>. The 2026 OOS comparison
table is the assignment's required validation and will auto-populate this
section once 2026 monthly rows are appended to <code>master_panel_clean.csv</code>
and <code>python -m src.oos_2026</code> is run. The interface is designed to
refit the Kilian VAR on data through each 2026 month t, extract that month's
structural shock triplet, build the contemporaneous feature vector, load
the 48 persisted models, and compare predicted vs. realized sector CARs at
h ∈ {1, 3, 6}. Documented misses will distinguish three failure modes:
out-of-distribution regime, ambiguous shock classification, and unmodelled
confounds (tariff policy, central-bank intervention).
</div>

<hr>
<p class="small">
Generated by <code>src/report.py</code> from <code>outputs/run_manifest.json</code> (milestones A-D)
and artifact files in <code>outputs/{shocks,features,targets,oof,shap,report}</code>.
</p>

</body>
</html>
""")


def _build_reg_r2_table(metrics: pd.DataFrame) -> str:
    reg = metrics[metrics["task"] == "reg"]
    pivot = reg.pivot(index="sector", columns="horizon", values="r2").round(3)
    pivot.columns = [f"h={h}" for h in pivot.columns]
    pivot.index.name = "Sector"
    return pivot.reset_index().to_html(
        classes="metrics-table", index=False,
        float_format=lambda x: f"{x:+.3f}", border=0
    )


def _build_clf_acc_table(metrics: pd.DataFrame) -> str:
    clf = metrics[metrics["task"] == "clf"]
    pivot = clf.pivot(index="sector", columns="horizon", values="accuracy").round(3)
    pivot.columns = [f"h={h}" for h in pivot.columns]
    pivot.index.name = "Sector"
    return pivot.reset_index().to_html(
        classes="metrics-table", index=False,
        float_format=lambda x: f"{x:.3f}", border=0
    )


def _top_edge_cells(metrics: pd.DataFrame, top_n: int = 2) -> list:
    clf = metrics[metrics["task"] == "clf"].copy()
    clf["naive_baseline"] = clf["base_rate"].combine(1 - clf["base_rate"], max)
    clf["edge"] = clf["accuracy"] - clf["naive_baseline"]
    top = clf.sort_values("edge", ascending=False).head(top_n)
    return [
        {
            "label": f"FF_{r['sector']} h={int(r['horizon'])}",
            "accuracy": r["accuracy"],
            "edge": r["edge"],
        }
        for _, r in top.iterrows()
    ]


def render_report() -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Pull in prior-milestone manifest content
    manifest = json.loads(RUN_MANIFEST.read_text()) if RUN_MANIFEST.exists() else {}
    a_info = manifest.get("milestone_a_var_shocks", {}).get("artifacts", {}).get("validation", {})
    git_sha = manifest.get("milestone_d_shap", {}).get("git_sha") or manifest.get(
        "milestone_c_training", {}
    ).get("git_sha") or manifest.get("milestone_a_var_shocks", {}).get("git_sha") or "unknown"

    metrics = _read_table(REPORT_TABLES / "oof_metrics.csv")

    clf = metrics[metrics["task"] == "clf"].copy() if not metrics.empty else pd.DataFrame()
    if not clf.empty:
        clf["naive_baseline"] = clf["base_rate"].combine(1 - clf["base_rate"], max)
        clf["edge"] = clf["accuracy"] - clf["naive_baseline"]
        clf_mean_edge = float(clf["edge"].mean())
        n_positive_edge = int((clf["edge"] > 0).sum())
    else:
        clf_mean_edge = 0.0
        n_positive_edge = 0

    reg = metrics[metrics["task"] == "reg"] if not metrics.empty else pd.DataFrame()
    reg_mean_r2 = float(reg["r2"].mean()) if not reg.empty else 0.0

    top_cells = _top_edge_cells(metrics, top_n=2) if not metrics.empty else [
        {"label": "n/a", "accuracy": 0, "edge": 0}, {"label": "n/a", "accuracy": 0, "edge": 0}
    ]

    ctx = {
        "generated_at": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "git_sha": git_sha,
        "var_lags": VAR_LAGS,
        "var_variables": VAR_VARIABLES,
        "precaut_peaks": a_info.get("precaut_peaks", {}),
        "agg_demand_china_mean": a_info.get("agg_demand_china_mean", 0.0),
        "reg_r2_table_html": _build_reg_r2_table(metrics) if not metrics.empty
            else "<p><em>Metrics table not available.</em></p>",
        "clf_acc_table_html": _build_clf_acc_table(metrics) if not metrics.empty
            else "<p><em>Metrics table not available.</em></p>",
        "reg_mean_r2": reg_mean_r2,
        "clf_mean_edge": clf_mean_edge,
        "n_positive_edge": n_positive_edge,
        "top_cell_1": top_cells[0],
        "top_cell_2": top_cells[1],
        "xgb_params_json": json.dumps(dict(XGB_REG_PARAMS)),
        "hist_decomp_b64": _b64_png(REPORT_FIGURES / "historical_decomposition.png"),
        "shap_global_bar_b64": _b64_png(REPORT_FIGURES / "shap_global_bar_h6.png"),
        "shap_dep_shops_b64": _b64_png(
            REPORT_FIGURES / "shap_dependence_eps_precaut_vix_regime_Shops_h6.png"
        ),
        "shap_dep_enrgy_b64": _b64_png(
            REPORT_FIGURES / "shap_dependence_eps_precaut_vix_regime_Enrgy_h6.png"
        ),
        "shap_wf_gfc_b64": _b64_png(
            REPORT_FIGURES / "shap_waterfall_Enrgy_h6_2008-09_GFC.png"
        ),
        "shap_wf_saudi_b64": _b64_png(
            REPORT_FIGURES / "shap_waterfall_Enrgy_h6_2014-11_SaudiSupply.png"
        ),
        "shap_wf_covid_b64": _b64_png(
            REPORT_FIGURES / "shap_waterfall_Enrgy_h6_2020-03_COVID.png"
        ),
        "shap_wf_russia_b64": _b64_png(
            REPORT_FIGURES / "shap_waterfall_Enrgy_h6_2022-02_Russia.png"
        ),
        "shap_heatmap_b64": _b64_png(REPORT_FIGURES / "shap_heatmap_h6.png"),
    }

    html = TEMPLATE.render(**ctx)
    out = REPORT_DIR / "report.html"
    out.write_text(html, encoding="utf-8")
    return out


def main() -> None:
    out = render_report()
    print(f"Rendered report to {out}")
    print(f"  File size: {out.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
