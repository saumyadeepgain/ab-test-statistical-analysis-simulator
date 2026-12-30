"""
A/B Test Design & Statistical Analysis Simulator
Interactive Streamlit Application for End-to-End Product Experimentation.
"""

import math
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.power_analysis import (
    calculate_sample_size_proportion,
    calculate_sample_size_continuous,
    generate_mde_curve,
    generate_power_curve,
    calculate_test_duration,
    benchmark_power_implementations,
)
from src.data_generator import ExperimentDataGenerator, SyntheticExperiment
from src.srm_check import check_srm
from src.frequentist import (
    two_proportion_z_test,
    welch_t_test,
    bootstrap_ci,
    multiple_testing_correction,
    simulate_aa_test,
)
from src.bayesian import (
    beta_binomial_test,
    get_posterior_curves,
)
from src.sequential import (
    simulate_peeking_problem,
    compute_msprt_p_value,
)
from src.cuped import apply_cuped
from src.reporting import (
    generate_decision_verdict,
    calculate_financial_impact,
    generate_experiment_report_markdown,
)
from src.assumption_checks import check_normality_and_variance
from src.outlier_handling import detect_and_winsorize
from src.novelty_decay import simulate_novelty_decay
from src.expected_value_sizing import calculate_expected_value_tradeoff
from src.real_data_loader import load_or_generate_cookie_cats, analyze_cookie_cats_experiment

# Page configuration
st.set_page_config(
    page_title="A/B Test Design & Statistical Analysis Simulator",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="auto",
)

# Custom Styling
st.markdown("""
<style>
    @media (max-width: 640px) {
        [data-testid="stMainBlockContainer"] { padding-top: 4.5rem; }
        [data-testid="stMain"] h1 { font-size: 1.75rem; line-height: 1.18; }
        [data-testid="stMain"] h2 { font-size: 1.45rem; }
    }

    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .metric-title {
        font-size: 0.82rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 4px;
    }
    .metric-sub {
        font-size: 0.82rem;
        color: #475569;
        margin-top: 2px;
    }
    .verdict-box {
        border-radius: 12px;
        padding: 20px 24px;
        margin: 15px 0 25px 0;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- SIDEBAR CONTROLS -----------------
with st.sidebar:
    st.title("⚙️ Experiment Config")
    st.caption("Research and simulation workspace")

    preset_choice = st.selectbox(
        "Industry Preset Scenario",
        [
            "Custom Parameters",
            "E-commerce Checkout CTA (Conversion)",
            "Mobile Game Day-1 Retention",
            "SaaS Pricing Tier ARPU (Continuous)",
            "Broken Traffic Redirect (SRM Failure)",
        ],
        index=1,
    )

    st.markdown("---")
    st.subheader("1. Metric & Hypotheses")

    if preset_choice == "E-commerce Checkout CTA (Conversion)":
        default_baseline = 0.12
        default_mde = 0.15
        default_traffic = 5000
        default_srm_actual = 0.50
    elif preset_choice == "Mobile Game Day-1 Retention":
        default_baseline = 0.38
        default_mde = 0.04
        default_traffic = 12000
        default_srm_actual = 0.50
    elif preset_choice == "SaaS Pricing Tier ARPU (Continuous)":
        default_baseline = 0.08
        default_mde = 0.10
        default_traffic = 8000
        default_srm_actual = 0.50
    elif preset_choice == "Broken Traffic Redirect (SRM Failure)":
        default_baseline = 0.10
        default_mde = 0.12
        default_traffic = 6000
        default_srm_actual = 0.468  # Triggers SRM
    else:
        default_baseline = 0.10
        default_mde = 0.15
        default_traffic = 5000
        default_srm_actual = 0.50

    baseline_rate = st.slider(
        "Baseline Conversion Rate (p₁)",
        min_value=0.01,
        max_value=0.50,
        value=float(default_baseline),
        step=0.01,
        format="%.2f",
    )

    mde_pct = st.slider(
        "Minimum Detectable Effect (Relative Lift %)",
        min_value=1.0,
        max_value=50.0,
        value=float(default_mde * 100),
        step=1.0,
    )
    mde_rel = mde_pct / 100.0

    col_a, col_b = st.columns(2)
    with col_a:
        alpha = st.selectbox("Significance (α)", [0.01, 0.05, 0.10], index=1)
    with col_b:
        power = st.selectbox("Power (1-β)", [0.70, 0.80, 0.90, 0.95], index=1)

    st.markdown("---")
    st.subheader("2. Traffic & Assignment")
    daily_traffic = st.number_input(
        "Daily Eligible Traffic",
        min_value=500,
        max_value=500000,
        value=int(default_traffic),
        step=500,
    )

    traffic_allocation = st.slider(
        "Traffic Allocation to Experiment",
        min_value=0.10,
        max_value=1.00,
        value=1.00,
        step=0.05,
    )

    srm_slider = st.slider(
        "Actual Delivery Split to Treatment (50% = Healthy)",
        min_value=0.40,
        max_value=0.60,
        value=float(default_srm_actual),
        step=0.005,
        help="Simulate broken routing/bot drops. Deviations from 0.50 will trigger SRM warnings.",
    )

    st.markdown("---")
    st.subheader("3. Business Valuation")
    annual_visitors = st.number_input("Annual Eligible Visitors", value=1_000_000, step=100_000)
    aov = st.number_input("Average Order Value ($)", value=65.0, step=5.0)

# Calculate Sizing
sizing = calculate_sample_size_proportion(
    baseline_p=baseline_rate,
    mde=mde_rel,
    alpha=alpha,
    power=power,
    is_relative=True,
)
duration_info = calculate_test_duration(
    sample_size_per_arm=sizing["sample_size_per_arm"],
    daily_traffic=daily_traffic,
    traffic_allocation=traffic_allocation,
)

# ----------------- MAIN CONTENT HEADER -----------------
st.title("📊 A/B Test Design & Statistical Analysis Simulator")
st.caption("[← Portfolio](https://saumyadeep-gain.onrender.com/#work) · Open the sidebar to change the scenario, traffic and target lift.")
st.markdown(
    "Use this educational product experimentation simulator to size an A/B test and compare methods. "
    "This simulated analysis does not authorize a production launch."
)

# Top KPI Summary Row
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Sample Size per Arm</div>
        <div class="metric-value">{sizing['sample_size_per_arm']:,}</div>
        <div class="metric-sub">Total: {sizing['total_sample_size']:,} users</div>
    </div>
    """, unsafe_allow_html=True)
with kpi2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Target Treatment Rate</div>
        <div class="metric-value">{sizing['treatment_rate']*100:.2f}%</div>
        <div class="metric-sub">Lift: +{sizing['absolute_lift']*100:.2f}pp (+{mde_pct:.1f}%)</div>
    </div>
    """, unsafe_allow_html=True)
with kpi3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Runtime Needed</div>
        <div class="metric-value">{duration_info['calendar_days']} Days</div>
        <div class="metric-sub">Daily Per Arm: {duration_info['daily_traffic_per_arm']:,.0f}</div>
    </div>
    """, unsafe_allow_html=True)
with kpi4:
    rec_days = duration_info['recommended_days']
    has_warn = duration_info['seasonality_warning']
    color = "#b45309" if has_warn else "#15803d"
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Recommended Duration</div>
        <div class="metric-value" style="color: {color};">{rec_days} Days</div>
        <div class="metric-sub">{'⚠️ Seasonality Guardrail Applied' if has_warn else '✅ Full Cycle Satisfied'}</div>
    </div>
    """, unsafe_allow_html=True)

# ----------------- TAB NAVIGATION -----------------
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9, tab10 = st.tabs([
    "📐 1. Designer & Sizing",
    "🧪 2. Live Simulation & SRM",
    "⚖️ 3. Frequentist vs. Bayesian",
    "⏱️ 4. Peeking & Robustness",
    "⚡ 5. CUPED Variance Reduction",
    "🔬 6. Assumptions & Outliers",
    "📉 7. Novelty Decay",
    "🎮 8. Game retention simulation",
    "📋 9. Executive Readout",
    "🔐 10. Fixed-horizon review",
])

# ----------------- TAB 1: DESIGNER & SIZING -----------------
with tab1:
    st.subheader("Pre-Experiment Sizing, MDE Curves & Code Proof")
    st.markdown(
        "Design experiments by quantifying the trade-off between **Minimum Detectable Effect (MDE)**, "
        "**Statistical Power (1-β)**, and **Calendar Duration**."
    )

    c1, c2 = st.columns(2)

    with c1:
        mde_df = generate_mde_curve(baseline_p=baseline_rate, alpha=alpha, power=power, is_relative=True)
        fig_mde = px.line(
            mde_df,
            x="mde_pct",
            y="sample_size_per_arm",
            labels={"mde_pct": "Minimum Detectable Effect (Relative Lift %)", "sample_size_per_arm": "Sample Size Required per Arm"},
            title="<b>Headline Visual 1: Sample Size vs. MDE Curve</b>",
            color_discrete_sequence=["#4f46e5"],
        )
        fig_mde.add_trace(go.Scatter(
            x=[mde_pct],
            y=[sizing["sample_size_per_arm"]],
            mode="markers+text",
            name="Selected Target",
            text=[f"  N={sizing['sample_size_per_arm']:,}"],
            textposition="top right",
            marker=dict(color="#ef4444", size=12, symbol="diamond"),
        ))
        fig_mde.update_layout(template="plotly_white", hovermode="x unified")
        st.plotly_chart(fig_mde, use_container_width=True)

    with c2:
        power_df = generate_power_curve(baseline_p=baseline_rate, mde=mde_rel, alpha=alpha, is_relative=True)
        fig_pwr = px.line(
            power_df,
            x="sample_size_per_arm",
            y="power_pct",
            labels={"sample_size_per_arm": "Sample Size per Arm", "power_pct": "Statistical Power (%)"},
            title="<b>Statistical Power Curve (at Target MDE)</b>",
            color_discrete_sequence=["#059669"],
        )
        fig_pwr.add_hline(y=80, line_dash="dash", line_color="#dc2626", annotation_text="Standard 80% Power Threshold")
        fig_pwr.add_vline(x=sizing["sample_size_per_arm"], line_dash="dot", line_color="#4f46e5", annotation_text="Target Sample Size")
        fig_pwr.update_layout(template="plotly_white", hovermode="x unified")
        st.plotly_chart(fig_pwr, use_container_width=True)

    st.markdown("---")
    st.subheader("Prove Code Correctness: Hand-Rolled Formula vs. Statsmodels Benchmark")
    st.caption("Validates our analytical closed-form implementation side-by-side against statsmodels.stats.power.NormalIndPower.")
    df_bench = benchmark_power_implementations(alpha=alpha, power=power)
    st.dataframe(df_bench, use_container_width=True)

# ----------------- TAB 2: LIVE SIMULATION & SRM -----------------
with tab2:
    st.subheader("Simulated Experiment Execution & Data Integrity")

    sim_seed = st.number_input("Random Seed for Cohort Simulation", value=42, step=1)
    gen = ExperimentDataGenerator(seed=sim_seed)

    capped_sim_users = min(max(sizing["total_sample_size"], 2000), 50000)
    exp_sim = gen.generate_experiment(
        n_users=capped_sim_users,
        baseline_p=baseline_rate,
        mde_relative=mde_rel,
        traffic_split=0.50,
        srm_actual_split=srm_slider,
        revenue_baseline_mean=aov,
        covariate_correlation=0.72,
        guardrail_latency_diff_ms=18.0 if preset_choice != "Broken Traffic Redirect (SRM Failure)" else 420.0,
    )
    df_exp = exp_sim.df

    n_ctrl = int((df_exp["group"] == "control").sum())
    n_trt = int((df_exp["group"] == "treatment").sum())
    conv_ctrl = int(df_exp[df_exp["group"] == "control"]["converted"].sum())
    conv_trt = int(df_exp[df_exp["group"] == "treatment"]["converted"].sum())

    srm_result = check_srm(n_ctrl, n_trt, expected_split_treatment=0.50)

    if srm_result["is_srm"]:
        st.error(f"🚨 **SAMPLE RATIO MISMATCH (SRM) DETECTED** (p = {srm_result['p_value']:.2e})\n\n{srm_result['guidance']}")
    else:
        st.success(f"✅ **Pre-Flight SRM Check Passed** (p = {srm_result['p_value']:.4f}). Observed split: {srm_result['observed_pct_control']}% Control vs {srm_result['observed_pct_treatment']}% Treatment.")

    freq_res = two_proportion_z_test(conv_ctrl, n_ctrl, conv_trt, n_trt, alpha=alpha)

    col_res1, col_res2, col_res3, col_res4 = st.columns(4)
    with col_res1:
        st.metric("Control Conversion", f"{freq_res['control_rate']*100:.2f}%", f"{conv_ctrl:,} / {n_ctrl:,}")
    with col_res2:
        st.metric("Treatment Conversion", f"{freq_res['treatment_rate']*100:.2f}%", f"{conv_trt:,} / {n_trt:,}")
    with col_res3:
        st.metric(
            "Observed Lift",
            f"{'+' if freq_res['relative_lift']>=0 else ''}{freq_res['relative_lift']*100:.2f}%",
            f"{freq_res['absolute_lift']*100:+.2f} percentage points",
        )
    with col_res4:
        st.metric("Two-sided p-value", f"{freq_res['p_value']:.4f}")
        st.caption("Statistically significant." if freq_res["is_significant"] else "Not statistically significant.")

    st.markdown("---")
    s_col1, s_col2 = st.columns(2)

    with s_col1:
        p_c = freq_res['control_rate']
        p_t = freq_res['treatment_rate']
        se_c = math.sqrt(p_c * (1 - p_c) / n_ctrl)
        se_t = math.sqrt(p_t * (1 - p_t) / n_trt)
        
        x_axis = np.linspace(min(p_c - 4*se_c, p_t - 4*se_t), max(p_c + 4*se_c, p_t + 4*se_t), 300)
        pdf_c = (1 / (se_c * math.sqrt(2 * math.pi))) * np.exp(-0.5 * ((x_axis - p_c) / se_c) ** 2)
        pdf_t = (1 / (se_t * math.sqrt(2 * math.pi))) * np.exp(-0.5 * ((x_axis - p_t) / se_t) ** 2)

        fig_dist = go.Figure()
        fig_dist.add_trace(go.Scatter(x=x_axis * 100, y=pdf_c, mode="lines", name=f"Control ({p_c*100:.2f}%)", line=dict(color="#64748b", width=2.5), fill="tozeroy", fillcolor="rgba(100, 116, 139, 0.15)"))
        fig_dist.add_trace(go.Scatter(x=x_axis * 100, y=pdf_t, mode="lines", name=f"Treatment ({p_t*100:.2f}%)", line=dict(color="#4f46e5", width=2.5), fill="tozeroy", fillcolor="rgba(79, 70, 229, 0.20)"))
        fig_dist.update_layout(
            title="<b>Headline Visual 2: Control vs. Treatment Sampling Distribution</b>",
            xaxis_title="Conversion Rate (%)",
            yaxis_title="Probability Density",
            template="plotly_white",
            hovermode="x unified",
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    with s_col2:
        fig_forest = go.Figure()
        fig_forest.add_trace(go.Scatter(
            x=[freq_res["relative_lift"] * 100],
            y=["Relative Lift (%)"],
            error_x=dict(
                type="data",
                symmetric=False,
                array=[(freq_res["ci_rel_upper"] - freq_res["relative_lift"]) * 100],
                arrayminus=[(freq_res["relative_lift"] - freq_res["ci_rel_lower"]) * 100],
                color="#0f172a",
                thickness=3,
                width=10,
            ),
            mode="markers",
            marker=dict(color="#4f46e5", size=14, symbol="square"),
            name="Observed Effect",
        ))
        fig_forest.add_vline(x=0, line_dash="dash", line_color="#94a3b8", annotation_text="Zero Lift (Null)")
        fig_forest.add_vline(x=mde_pct, line_dash="dot", line_color="#059669", annotation_text="Target MDE")
        fig_forest.update_layout(
            title=f"<b>Forest Plot: Observed Lift with {1-alpha:.0%} Confidence Interval</b>",
            xaxis_title="Relative Lift (%)",
            template="plotly_white",
            height=370,
        )
        st.plotly_chart(fig_forest, use_container_width=True)

# ----------------- TAB 3: FREQUENTIST VS. BAYESIAN -----------------
with tab3:
    st.subheader("Dual-Engine Hypothesis Testing: Frequentist vs. Bayesian")
    bayes_res = beta_binomial_test(
        count_control=conv_ctrl,
        nobs_control=n_ctrl,
        count_treatment=conv_trt,
        nobs_treatment=n_trt,
        n_samples=40000,
    )

    b_col1, b_col2 = st.columns(2)
    with b_col1:
        st.markdown(f"""
        <div class="metric-card" style="border-left: 5px solid #4f46e5;">
            <div class="metric-title">Frequentist Inference</div>
            <div class="metric-value">{freq_res['p_value']:.4f} <span style="font-size:1rem;">(p-value)</span></div>
            <div class="metric-sub">
                • <b>Z-Statistic:</b> {freq_res['z_statistic']:.3f}<br>
                • <b>{1-alpha:.0%} CI (Abs):</b> [{freq_res['ci_abs_lower']*100:.2f}pp, {freq_res['ci_abs_upper']*100:.2f}pp]<br>
                • <b>Conclusion:</b> {'Reject Null (Stat-Sig)' if freq_res['is_significant'] else 'Fail to Reject Null'}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with b_col2:
        st.markdown(f"""
        <div class="metric-card" style="border-left: 5px solid #059669;">
            <div class="metric-title">Bayesian Decision Framework</div>
            <div class="metric-value">{bayes_res.prob_b_beats_a*100:.1f}% <span style="font-size:1rem;">(P(B > A))</span></div>
            <div class="metric-sub">
                • <b>Expected Loss (Risk):</b> {bayes_res.expected_loss_b*100:.3f} percentage points<br>
                • <b>95% Credible Interval (Abs):</b> [{bayes_res.ci_abs_lower*100:.2f}pp, {bayes_res.ci_abs_upper*100:.2f}pp]<br>
                • <b>Verdict:</b> {bayes_res.verdict}
            </div>
        </div>
        """, unsafe_allow_html=True)

    df_post = get_posterior_curves(bayes_res)
    fig_bayes = go.Figure()
    fig_bayes.add_trace(go.Scatter(
        x=df_post["conversion_rate"] * 100,
        y=df_post["control_density"],
        mode="lines",
        name=f"Control Posterior (mean={bayes_res.control_posterior_mean*100:.2f}%)",
        line=dict(color="#64748b", width=2),
        fill="tozeroy",
        fillcolor="rgba(100,116,139,0.12)",
    ))
    fig_bayes.add_trace(go.Scatter(
        x=df_post["conversion_rate"] * 100,
        y=df_post["treatment_density"],
        mode="lines",
        name=f"Treatment Posterior (mean={bayes_res.treatment_posterior_mean*100:.2f}%)",
        line=dict(color="#059669", width=2),
        fill="tozeroy",
        fillcolor="rgba(5,150,105,0.15)",
    ))
    fig_bayes.update_layout(
        title="<b>Bayesian Beta-Binomial Posterior Distributions</b>",
        xaxis_title="True Underlying Conversion Rate (%)",
        yaxis_title="Posterior Density",
        template="plotly_white",
    )
    st.plotly_chart(fig_bayes, use_container_width=True)

# ----------------- TAB 4: PEEKING & ROBUSTNESS -----------------
with tab4:
    st.subheader("The Peeking Problem: Continuous Monitoring & False Positives")
    p_col1, p_col2 = st.columns([1, 2])
    with p_col1:
        n_peek_sims = st.slider("Monte Carlo Runs (A/A Tests)", min_value=100, max_value=800, value=300, step=50)
        run_peek_btn = st.button("🚀 Run Peeking Simulation", type="primary")

    peek_key = (n_peek_sims, baseline_rate, alpha)
    if run_peek_btn or st.session_state.get("peek_sim_key") != peek_key:
        with st.spinner("Running Monte Carlo null-effect simulations..."):
            sim_peek_res = simulate_peeking_problem(
                n_simulations=n_peek_sims,
                n_users_per_arm=2000,
                baseline_p=baseline_rate,
                peek_frequencies=[1, 3, 5, 10, 20, 40],
                alpha=alpha,
            )
            st.session_state["peek_sim_cache"] = sim_peek_res
            st.session_state["peek_sim_key"] = peek_key
    else:
        sim_peek_res = st.session_state["peek_sim_cache"]

    df_peek_summary = sim_peek_res["summary"]
    df_trajectories = sim_peek_res["trajectories"]

    with p_col2:
        fig_fpr = px.bar(
            df_peek_summary,
            x="peeks_count",
            y="false_positive_rate_pct",
            text="false_positive_rate_pct",
            labels={"peeks_count": "Number of Times You Checked (Peeks)", "false_positive_rate_pct": "False Positive Rate (%)"},
            title=f"<b>False Positive Rate Inflation under Continuous Peeking (Nominal α = {alpha:.0%})</b>",
            color="false_positive_rate_pct",
            color_continuous_scale="Reds",
        )
        fig_fpr.add_hline(y=alpha * 100, line_dash="dash", line_color="#059669", annotation_text=f"Nominal {alpha:.0%} error budget")
        fig_fpr.update_layout(template="plotly_white", coloraxis_showscale=False)
        st.plotly_chart(fig_fpr, use_container_width=True)

    st.subheader("Sequential Testing Illustration (plug-in variance; unvalidated)")
    msprt_res = compute_msprt_p_value(conv_ctrl, n_ctrl, conv_trt, n_trt)
    st.markdown(f"""
    - **Standard P-Value:** `{freq_res['p_value']:.4f}` *(Fixed-horizon inference requires a pre-specified stopping rule and valid test assumptions)*
    - **Plug-in mSPRT-style diagnostic:** `{msprt_res['always_valid_p_value']:.4f}` *(Not an always-valid p-value; this adaptive variance illustration has no demonstrated optional-stopping guarantee. Do not use as a stopping or launch rule.)*
    """)

    st.markdown("---")
    st.subheader(f"🧪 A/A Simulation: Nominal {alpha:.0%} False Positive Rate & Uniformity")
    st.markdown(
        "A rigorous A/A test runs two identical cohorts through the pipeline under the null ($H_0$). "
        f"Under a calibrated continuous null model, p-values are approximately uniform; about {alpha:.0%} of tests are expected to "
        "fall in the false-positive rejection region."
    )
    aa_col1, aa_col2 = st.columns([1, 2])
    with aa_col1:
        n_aa_sims = st.slider("A/A Simulation Runs", 500, 3000, 1500, 250, key="aa_runs_slider")
        run_aa_btn = st.button("▶️ Run A/A Calibration Test", key="btn_run_aa")

    aa_key = (n_aa_sims, baseline_rate, alpha)
    if run_aa_btn or st.session_state.get("aa_sim_key") != aa_key:
        aa_sim_out = simulate_aa_test(
            n_simulations=n_aa_sims,
            n_users_per_arm=2000,
            baseline_p=baseline_rate,
            alpha=alpha,
        )
        st.session_state["aa_cache"] = aa_sim_out
        st.session_state["aa_sim_key"] = aa_key
    else:
        aa_sim_out = st.session_state["aa_cache"]

    with aa_col2:
        fig_aa = px.histogram(
            x=aa_sim_out["p_values"],
            nbins=20,
            range_x=[0, 1],
            title=f"<b>A/A Test p-Value Histogram (FPR = {aa_sim_out['empirical_fpr_pct']}%, KS p = {aa_sim_out['ks_p_value']:.3f})</b>",
            labels={"x": "Observed p-value", "count": "Frequency"},
            color_discrete_sequence=["#4f46e5"],
        )
        fig_aa.add_vline(x=alpha, line_dash="dash", line_color="#dc2626", annotation_text=f"Rejection Zone α={alpha}")
        fig_aa.update_layout(template="plotly_white", bargap=0.08)
        st.plotly_chart(fig_aa, use_container_width=True)

    st.dataframe(aa_sim_out["calibration_table"], use_container_width=True)

# ----------------- TAB 5: CUPED VARIANCE REDUCTION -----------------
with tab5:
    st.subheader("CUPED: Slashing Experiment Duration with Pre-Experiment Covariates")
    cuped_results = apply_cuped(
        df_exp,
        target_metric="activity_score",
        covariate_metric="pre_experiment_activity",
    )

    c_col1, c_col2, c_col3, c_col4 = st.columns(4)
    with c_col1:
        st.metric("Correlation (ρ)", f"{cuped_results['correlation_rho']:.3f}")
    with c_col2:
        st.metric("Variance Reduction", f"{cuped_results['variance_reduction_pct']:.1f}%")
    with c_col3:
        st.metric("Sample Size Savings", f"{cuped_results['sample_size_savings_pct']:.1f}%")
    with c_col4:
        saved_days = round(duration_info['calendar_days'] * (cuped_results['sample_size_savings_pct'] / 100.0), 1)
        st.metric("Days Saved", f"{saved_days} Days")

    df_adj = cuped_results["df_adjusted"]
    fig_cuped = make_subplots(rows=1, cols=2, subplot_titles=("Raw Metric Variance", "CUPED-Adjusted Variance (Narrowed)"))
    fig_cuped.add_trace(go.Box(y=df_adj[df_adj["group"]=="control"]["activity_score"], name="Control (Raw)", marker_color="#64748b"), row=1, col=1)
    fig_cuped.add_trace(go.Box(y=df_adj[df_adj["group"]=="treatment"]["activity_score"], name="Treatment (Raw)", marker_color="#4f46e5"), row=1, col=1)
    fig_cuped.add_trace(go.Box(y=df_adj[df_adj["group"]=="control"]["activity_score_cuped"], name="Control (CUPED)", marker_color="#64748b"), row=1, col=2)
    fig_cuped.add_trace(go.Box(y=df_adj[df_adj["group"]=="treatment"]["activity_score_cuped"], name="Treatment (CUPED)", marker_color="#059669"), row=1, col=2)
    fig_cuped.update_layout(template="plotly_white", showlegend=False, height=380)
    st.plotly_chart(fig_cuped, use_container_width=True)

# ----------------- TAB 6: ASSUMPTIONS & OUTLIERS -----------------
with tab6:
    st.subheader("Pre-Test Assumption Checks & Outlier Winsorization Lab")
    st.markdown("Verify statistical distribution assumptions and protect metrics from distortion by revenue 'whales'.")

    # Assumption checks on revenue
    c_rev = df_exp[df_exp["group"]=="control"]["revenue"].values
    t_rev = df_exp[df_exp["group"]=="treatment"]["revenue"].values
    assumptions = check_normality_and_variance(c_rev, t_rev)

    a1, a2, a3 = st.columns(3)
    with a1:
        st.metric("Normality Check", "Departed (Skewed)" if not assumptions["is_both_normal"] else "Normal", f"Skew: {assumptions['control_skewness']}")
    with a2:
        st.metric("Levene's Variance Test", "Unequal Variances" if not assumptions["is_equal_variance"] else "Equal Variances", f"p = {assumptions['levene_p_value']:.4f}")
    with a3:
        st.metric("Recommended Test", "Welch's t-test", "Robust to unequal variance")

    st.info(f"💡 **Method Justification**: {assumptions['justification']}")

    st.markdown("---")
    st.subheader("Outlier Capping & Winsorization Demo")
    cap_pct = st.slider("Winsorization Percentile Threshold", min_value=90.0, max_value=99.9, value=99.0, step=0.5)

    win_results = detect_and_winsorize(df_exp, metric_col="revenue", percentile_cap=cap_pct)
    w1, w2, w3, w4 = st.columns(4)
    with w1:
        st.metric("Outliers Capped", f"{win_results['outliers_count']} users", f"{win_results['outliers_pct']}% of total cohort")
    with w2:
        st.metric("Cap Threshold", f"${win_results['cap_threshold']:,.2f}")
    with w3:
        st.metric("Variance Reduction", f"{win_results['variance_reduction_pct']:.1f}%")
    with w4:
        st.metric("CI Width Narrowed", f"-{win_results['ci_shrinkage_pct']:.1f}%", f"From {win_results['raw_ci_width']:.2f} to {win_results['winsorized_ci_width']:.2f}")

# ----------------- TAB 7: NOVELTY DECAY -----------------
with tab7:
    st.subheader("Novelty & Primacy Effect Decay Simulator")
    st.markdown("Simulates initial curiosity clicks eroding toward true steady-state lift across 14–21 days.")

    n_col1, n_col2 = st.columns(2)
    with n_col1:
        init_spike = st.slider("Initial Novelty Boost on Day 1 (+%)", min_value=0.05, max_value=0.50, value=0.25, step=0.05)
    with n_col2:
        half_life = st.slider("Decay Half-Life (Days)", min_value=1.0, max_value=7.0, value=3.0, step=0.5)

    nov_data = simulate_novelty_decay(
        n_days=14,
        daily_traffic_per_arm=1200,
        baseline_rate=baseline_rate,
        steady_state_lift=0.03,
        initial_novelty_boost=init_spike,
        decay_half_life_days=half_life,
    )
    df_n = nov_data["df_timeline"]

    fig_nov = go.Figure()
    fig_nov.add_trace(go.Scatter(x=df_n["day"], y=df_n["daily_true_lift_pct"], mode="lines", name="Instantaneous Daily Lift (%)", line=dict(color="#94a3b8", dash="dot")))
    fig_nov.add_trace(go.Scatter(x=df_n["day"], y=df_n["cum_observed_lift_pct"], mode="lines+markers", name="Cumulative Observed Lift (%)", line=dict(color="#4f46e5", width=2.5)))
    fig_nov.add_hline(y=nov_data["steady_state_lift_pct"], line_dash="dash", line_color="#059669", annotation_text="True Long-Term Steady State")
    fig_nov.update_layout(title="<b>Cumulative Lift Trajectory Eroding Across Experiment Lifetime</b>", xaxis_title="Days Since Launch", yaxis_title="Lift (%)", template="plotly_white")
    st.plotly_chart(fig_nov, use_container_width=True)

    st.warning(
        f"⚠️ **Premature Victory Trap**: On Day 2, observed lift was **+{nov_data['day2_cumulative_lift']:.1f}%**. "
        f"By Day 14, it eroded to **+{nov_data['final_cumulative_lift']:.1f}%** (-{nov_data['decay_percentage']:.1f}% drop). "
        f"Never stop early based on first 48 hours of enthusiastic user testing!"
    )

# ----------------- TAB 8: GAME RETENTION SIMULATION -----------------
with tab8:
    st.subheader("Game retention experiment")
    st.markdown("The bundled sample contains 90,189 simulated players. The generator adds one extreme game-round count to demonstrate sensitivity to outliers.")

    df_cookie = load_or_generate_cookie_cats()
    cookie_analysis = analyze_cookie_cats_experiment(df_cookie)

    cc1, cc2, cc3 = st.columns(3)
    with cc1:
        st.metric("Total Players", f"{len(df_cookie):,}", f"Control: {cookie_analysis['n_control']:,} | Treatment: {cookie_analysis['n_treatment']:,}")
    with cc2:
        srm_stat = cookie_analysis["srm_result"]
        st.metric("Pre-Flight SRM Status", srm_stat["status"])
        st.caption(f"p = {srm_stat['p_value']:.4f}")
    with cc3:
        t_r7 = cookie_analysis["test_retention_7"]
        st.metric("Day 7 Retention Relative Change", f"{t_r7['relative_lift']*100:+.2f}%")
        significance = "statistically significant" if t_r7["is_significant"] else "not statistically significant"
        st.caption(f"Two-sided p = {t_r7['p_value']:.4f} ({significance}). Significance does not imply an improvement.")

    st.write(
        f"Day 7 retention moved from {t_r7['control_rate']:.2%} to {t_r7['treatment_rate']:.2%} "
        f"({100*t_r7['absolute_lift']:+.2f} percentage points). "
        f"The 95% interval for the difference is {100*t_r7['ci_abs_lower']:+.2f} "
        f"to {100*t_r7['ci_abs_upper']:+.2f} points."
    )
    st.markdown("#### Game Rounds Outlier Analysis")
    out_cc = cookie_analysis["outlier_analysis_rounds"]
    st.write(f"• **Extreme Whale Outlier**: Max raw game rounds = **{df_cookie['sum_gamerounds'].max():,}** rounds!")
    st.write(f"• **99th Percentile Cap**: Capped at **{out_cc['cap_threshold']:.0f}** rounds.")
    st.write(f"• **Confidence Interval Narrowing**: 95% CI width shrunk by **{out_cc['ci_shrinkage_pct']:.1f}%** after capping!")

# ----------------- TAB 9: EXECUTIVE READOUT -----------------
with tab9:
    st.subheader("Executive Decision Card & Readout Generator")
    st.caption("Legacy illustrative simulator verdict only; no production approval. Use the fixed-horizon review for a separate worthwhile-effect and adverse-guardrail exercise.")

    fin_impact = calculate_financial_impact(
        baseline_conversions=conv_ctrl,
        observed_abs_lift=freq_res["absolute_lift"],
        ci_abs_lower=freq_res["ci_abs_lower"],
        ci_abs_upper=freq_res["ci_abs_upper"],
        annual_eligible_visitors=annual_visitors,
        average_order_value=aov,
    )

    mean_latency_c = df_exp[df_exp["group"]=="control"]["page_latency_ms"].mean()
    mean_latency_t = df_exp[df_exp["group"]=="treatment"]["page_latency_ms"].mean()
    guardrail_regressed = (mean_latency_t - mean_latency_c) > 100.0

    verdict = generate_decision_verdict(
        is_stat_sig=freq_res["is_significant"],
        observed_lift=freq_res["relative_lift"],
        mde_target=mde_rel,
        ci_lower=freq_res["ci_rel_lower"],
        ci_upper=freq_res["ci_rel_upper"],
        p_value=freq_res["p_value"],
        has_srm=srm_result["is_srm"],
        guardrail_regressed=guardrail_regressed,
        guardrail_metric_name="Page Latency",
    )

    box_bg = "#fef2f2" if "DO NOT SHIP" in verdict["action"] else "#fffbeb"
    box_border = "#ef4444" if "DO NOT SHIP" in verdict["action"] else "#f59e0b"
    st.markdown(f"""
    <div class="verdict-box" style="background-color: {box_bg}; border: 2px solid {box_border};">
        <h2 style="margin: 0; color: #0f172a;">{verdict['verdict_icon']} VERDICT: {verdict['verdict']}</h2>
        <p style="font-size: 1.1rem; font-weight: 600; margin-top: 8px; color: #334155;">{verdict['summary']}</p>
        <p style="margin-top: 6px; color: #475569;">{verdict['recommendation']}</p>
    </div>
    """, unsafe_allow_html=True)

    st.caption("Synthetic scenario, not observed revenue, profit or a forecast. Assumes fixed annual traffic, order value and conversion effect; excludes cost and uncertainty in those assumptions.")
    f1, f2, f3 = st.columns(3)
    with f1:
        st.metric("Illustrative annual gross revenue change", f"${fin_impact['point_incremental_revenue']:,.2f}")
    with f2:
        st.metric(f"{1-alpha:.0%} effect-CI scenario lower", f"${fin_impact['ci_lower_revenue']:,.2f}")
    with f3:
        st.metric(f"{1-alpha:.0%} effect-CI scenario upper", f"${fin_impact['ci_upper_revenue']:,.2f}")

    design_dict = {
        "baseline_rate": baseline_rate,
        "mde_pct": mde_pct,
        "alpha": alpha,
        "power": power,
        "sample_size_per_arm": sizing["sample_size_per_arm"],
    }
    report_md = generate_experiment_report_markdown(
        experiment_title=f"{preset_choice}",
        hypothesis="Modifying the user flow will lift primary conversion without regressing guardrail latency.",
        design_params=design_dict,
        frequentist_results=freq_res,
        bayesian_results=bayes_res,
        srm_result=srm_result,
        financial_impact=fin_impact,
        verdict_info=verdict,
    )

    st.markdown("---")
    st.subheader("📄 Exportable Executive Test Report")
    st.download_button(
        label="📥 Download Experiment Readout (.md)",
        data=report_md,
        file_name="experiment_readout_report.md",
        mime="text/markdown",
    )
    with st.expander("Preview Full Markdown Report"):
        st.markdown(report_md)


# ----------------- TAB 10: FIXED-HORIZON REVIEW (synthetic aggregate) -----------------
with tab10:
    from experiment_review.ui import render_fixed_horizon
    render_fixed_horizon(st)
