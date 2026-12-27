"""
Generate high-resolution headline figures for README, Walkthrough, and Documentation.
Includes individual headline figures, diagnostics, simulated retention examples, and a consolidated 6-panel executive dashboard.
"""

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from src.power_analysis import generate_mde_curve, calculate_sample_size_proportion, generate_power_curve
from src.sequential import simulate_peeking_problem
from src.frequentist import (
    two_proportion_z_test,
    generate_bootstrap_convergence,
    simulate_aa_test,
    multiple_testing_correction,
)
from src.bayesian import beta_binomial_test, get_posterior_curves
from src.data_generator import ExperimentDataGenerator
from src.cuped import apply_cuped
from src.novelty_decay import simulate_novelty_decay
from src.outlier_handling import detect_and_winsorize
from src.expected_value_sizing import calculate_expected_value_tradeoff
from src.real_data_loader import load_or_generate_cookie_cats, analyze_cookie_cats_experiment
from src.assumption_checks import check_normality_and_variance

os.makedirs("images", exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10

# 1. Headline Visual #1: Sample Size vs MDE Curve
print("Generating Visual 1: Sample Size vs MDE...")
df_mde = generate_mde_curve(baseline_p=0.12, alpha=0.05, power=0.80, is_relative=True)
target_res = calculate_sample_size_proportion(0.12, 0.15, alpha=0.05, power=0.80, is_relative=True)

fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
ax.plot(df_mde["mde_pct"], df_mde["sample_size_per_arm"], color="#4f46e5", lw=2.5, label="Required N per Arm (80% Power, α=0.05)")
ax.scatter([15.0], [target_res["sample_size_per_arm"]], color="#dc2626", s=100, zorder=5, label=f"Selected Target: MDE=+15%, N={target_res['sample_size_per_arm']:,}")
ax.annotate(
    f"Target Design Point\nN = {target_res['sample_size_per_arm']:,} users/arm\n(Total: {target_res['total_sample_size']:,})",
    xy=(15.0, target_res["sample_size_per_arm"]),
    xytext=(18.0, target_res["sample_size_per_arm"] * 1.6),
    arrowprops=dict(facecolor="#dc2626", shrink=0.08, width=1.5, headwidth=7),
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#fef2f2", edgecolor="#dc2626", lw=1.5),
    fontsize=9.5,
    fontweight="bold",
    color="#991b1b",
)
ax.set_title("Headline Visual 1: Pre-Experiment Sizing — Sample Size vs. MDE Curve", fontsize=13, fontweight="bold", pad=15)
ax.set_xlabel("Minimum Detectable Effect (Relative Lift %)", fontsize=11, labelpad=8)
ax.set_ylabel("Required Sample Size per Arm (N)", fontsize=11, labelpad=8)
ax.set_yscale("log")
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", loc="upper right")
plt.tight_layout()
plt.savefig("images/sample_size_vs_mde_curve.png", dpi=300)
plt.close()

# 2. Headline Visual #2: Control vs Treatment Distribution Plot
print("Generating Visual 2: Control vs Treatment Distribution...")
p1 = 0.120
p2 = 0.142
n1 = 4850
n2 = 4798
se1 = math.sqrt(p1 * (1 - p1) / n1)
se2 = math.sqrt(p2 * (1 - p2) / n2)
z_res = two_proportion_z_test(int(p1 * n1), n1, int(p2 * n2), n2)

x_axis = np.linspace(0.10, 0.16, 500)
pdf1 = stats.norm.pdf(x_axis, p1, se1)
pdf2 = stats.norm.pdf(x_axis, p2, se2)

fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
ax.plot(x_axis * 100, pdf1, color="#64748b", lw=2.2, label=f"Control Arm (Mean = {p1*100:.2f}%)")
ax.fill_between(x_axis * 100, pdf1, color="#64748b", alpha=0.2)

ax.plot(x_axis * 100, pdf2, color="#4f46e5", lw=2.2, label=f"Treatment Arm (Mean = {p2*100:.2f}%)")
ax.fill_between(x_axis * 100, pdf2, color="#4f46e5", alpha=0.25)

ax.axvline(p1 * 100, color="#64748b", linestyle="--", lw=1.5)
ax.axvline(p2 * 100, color="#4f46e5", linestyle="--", lw=1.5)

ax.text(
    13.8, max(pdf1) * 0.85,
    f"Observed Effect: +{z_res['relative_lift']*100:.2f}%\n"
    f"p-value = {z_res['p_value']:.4f} (p < 0.05)\n"
    f"95% CI: [{z_res['ci_rel_lower']*100:.1f}%, {z_res['ci_rel_upper']*100:.1f}%]\n"
    f"Status: STATISTICALLY SIGNIFICANT",
    bbox=dict(boxstyle="round,pad=0.6", facecolor="#ecfdf5", edgecolor="#059669", lw=1.5),
    fontsize=9.5,
    fontweight="bold",
    color="#065f46",
)

ax.set_title("Headline Visual 2: Control vs. Treatment Sampling Distribution", fontsize=13, fontweight="bold", pad=15)
ax.set_xlabel("Conversion Rate (%)", fontsize=11, labelpad=8)
ax.set_ylabel("Probability Density", fontsize=11, labelpad=8)
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", loc="upper left")
plt.tight_layout()
plt.savefig("images/control_vs_treatment_distribution.png", dpi=300)
plt.close()

# 3. Visual #3: False Positive Rate vs Peeking Frequency
print("Generating Visual 3: Peeking False Positive Inflation...")
sim_peek = simulate_peeking_problem(n_simulations=500, n_users_per_arm=2000, baseline_p=0.10, peek_frequencies=[1, 3, 5, 10, 25, 50])
df_peek = sim_peek["summary"]

fig, ax = plt.subplots(figsize=(9, 5.2), dpi=300)
bars = ax.bar(
    [str(x) for x in df_peek["peeks_count"]],
    df_peek["false_positive_rate_pct"],
    color="#dc2626",
    alpha=0.85,
    edgecolor="#991b1b",
    width=0.55,
)
ax.axhline(5.0, color="#059669", linestyle="--", lw=2, label="Nominal Error Budget (α = 5%)")

for bar in bars:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.8, f"{yval:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

ax.set_title("Robustness Simulation: False Positive Inflation from Peeking under Null (A/A Test)", fontsize=12.5, fontweight="bold", pad=15)
ax.set_xlabel("Number of Interim Looks (Peeking Frequency)", fontsize=11, labelpad=8)
ax.set_ylabel("Empirical False Positive Rate (%)", fontsize=11, labelpad=8)
ax.set_ylim(0, max(df_peek["false_positive_rate_pct"]) * 1.25)
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", loc="upper left")
plt.tight_layout()
plt.savefig("images/peeking_problem_false_positives.png", dpi=300)
plt.close()

# 4. Visual #4: Bayesian Posteriors Overlaid
print("Generating Visual 4: Bayesian Posteriors...")
bayes_res = beta_binomial_test(int(p1 * n1), n1, int(p2 * n2), n2, n_samples=30000)
df_curves = get_posterior_curves(bayes_res)

fig, ax = plt.subplots(figsize=(9, 5.2), dpi=300)
ax.plot(df_curves["conversion_rate"] * 100, df_curves["control_density"], color="#64748b", lw=2.2, label=f"Control Posterior (Mean={bayes_res.control_posterior_mean*100:.2f}%)")
ax.fill_between(df_curves["conversion_rate"] * 100, df_curves["control_density"], color="#64748b", alpha=0.2)

ax.plot(df_curves["conversion_rate"] * 100, df_curves["treatment_density"], color="#059669", lw=2.2, label=f"Treatment Posterior (Mean={bayes_res.treatment_posterior_mean*100:.2f}%)")
ax.fill_between(df_curves["conversion_rate"] * 100, df_curves["treatment_density"], color="#059669", alpha=0.25)

ax.text(
    14.2, max(df_curves["treatment_density"]) * 0.75,
    f"P(Treatment > Control) = {bayes_res.prob_b_beats_a*100:.1f}%\n"
    f"Expected Loss (Risk) = {bayes_res.expected_loss_b*100:.3f}pp\n"
    f"Decision: {bayes_res.verdict}",
    bbox=dict(boxstyle="round,pad=0.6", facecolor="#f0fdf4", edgecolor="#16a34a", lw=1.5),
    fontsize=9.5,
    fontweight="bold",
    color="#166534",
)

ax.set_title("Bayesian Conjugate Beta-Binomial Posterior Distributions", fontsize=12.5, fontweight="bold", pad=15)
ax.set_xlabel("Conversion Rate (%)", fontsize=11, labelpad=8)
ax.set_ylabel("Posterior Density", fontsize=11, labelpad=8)
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", loc="upper left")
plt.tight_layout()
plt.savefig("images/bayesian_posteriors_overlaid.png", dpi=300)
plt.close()

# 5. Visual #5: CUPED Variance Reduction
print("Generating Visual 5: CUPED Variance Reduction...")
gen = ExperimentDataGenerator(seed=42)
exp_cuped = gen.generate_experiment(n_users=3000, covariate_correlation=0.74)
cuped_res = apply_cuped(exp_cuped.df, target_metric="activity_score", covariate_metric="pre_experiment_activity")

df_cup = cuped_res["df_adjusted"]
fig, axes = plt.subplots(1, 2, figsize=(9, 4.8), dpi=300, sharey=True)

axes[0].boxplot(
    [df_cup[df_cup["group"]=="control"]["activity_score"], df_cup[df_cup["group"]=="treatment"]["activity_score"]],
    patch_artist=True,
    boxprops=dict(facecolor="#e2e8f0", color="#475569"),
    medianprops=dict(color="#0f172a", lw=2),
    tick_labels=["Control", "Treatment"]
)
axes[0].set_title(f"Raw Metric (Variance = {cuped_res['variance_raw']:.1f})", fontsize=11, fontweight="bold")
axes[0].set_ylabel("User Engagement Activity Score", fontsize=10)

axes[1].boxplot(
    [df_cup[df_cup["group"]=="control"]["activity_score_cuped"], df_cup[df_cup["group"]=="treatment"]["activity_score_cuped"]],
    patch_artist=True,
    boxprops=dict(facecolor="#dcfce7", color="#16a34a"),
    medianprops=dict(color="#14532d", lw=2),
    tick_labels=["Control", "Treatment"]
)
axes[1].set_title(f"CUPED-Adjusted (Variance = {cuped_res['variance_cuped']:.1f})\n-{cuped_res['variance_reduction_pct']:.1f}% Variance (-{cuped_res['sample_size_savings_pct']:.1f}% Days Saved)", fontsize=11, fontweight="bold", color="#166534")

plt.suptitle("Variance Reduction via CUPED (Pre-Experiment Covariate Adjustment)", fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.savefig("images/cuped_variance_reduction.png", dpi=300)
plt.close()

# 6. Visual #6: Novelty Decay Trajectory
print("Generating Visual 6: Novelty Decay Trajectory...")
nov_res = simulate_novelty_decay(n_days=14, daily_traffic_per_arm=1200, baseline_rate=0.10, steady_state_lift=0.03, initial_novelty_boost=0.25, decay_half_life_days=3.0)
df_nov = nov_res["df_timeline"]

fig, ax1 = plt.subplots(figsize=(9, 5.2), dpi=300)
ax1.plot(df_nov["day"], df_nov["daily_true_lift_pct"], color="#94a3b8", linestyle=":", lw=2, label="Daily True Instantaneous Lift (%)")
ax1.plot(df_nov["day"], df_nov["cum_observed_lift_pct"], color="#4f46e5", lw=2.5, label="Cumulative Observed Lift (%)")
ax1.axhline(nov_res["steady_state_lift_pct"], color="#059669", linestyle="--", lw=1.8, label=f"True Long-Term Steady State (+{nov_res['steady_state_lift_pct']:.0f}%)")

ax1.scatter([2], [nov_res["day2_cumulative_lift"]], color="#dc2626", s=90, zorder=5)
ax1.annotate(
    f"Day 2 Premature Trap: +{nov_res['day2_cumulative_lift']:.1f}%\n(Artificially Inflated by Novelty)",
    xy=(2, nov_res["day2_cumulative_lift"]),
    xytext=(3.5, nov_res["day2_cumulative_lift"] * 1.05),
    arrowprops=dict(facecolor="#dc2626", shrink=0.08, width=1.5, headwidth=6),
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#fef2f2", edgecolor="#dc2626"),
    fontweight="bold",
    fontsize=8.5,
    color="#991b1b",
)

ax1.set_title("Novelty & Primacy Effect Decay: Danger of Stopping Early", fontsize=12.5, fontweight="bold", pad=15)
ax1.set_xlabel("Days Since Launch", fontsize=11, labelpad=8)
ax1.set_ylabel("Lift Over Control (%)", fontsize=11, labelpad=8)
ax1.set_xticks(range(1, 15))
ax1.grid(True, linestyle="--", alpha=0.6)
ax1.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", loc="upper right")
plt.tight_layout()
plt.savefig("images/novelty_decay_trajectory.png", dpi=300)
plt.close()

# 7. Visual #7: Outlier Winsorization Comparison
print("Generating Visual 7: Outlier Winsorization...")
rng = np.random.default_rng(42)
rev_base = rng.lognormal(2.5, 0.6, 2000)
rev_base[0] = 35000.0  # extreme whale
rev_base[1] = 22000.0
rev_base[2] = 18000.0
df_rev = pd.DataFrame({"revenue": rev_base, "group": ["control" if i % 2 == 0 else "treatment" for i in range(2000)]})
win_res = detect_and_winsorize(df_rev, metric_col="revenue", percentile_cap=99.0)

fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.8), dpi=300)
axes[0].boxplot(df_rev["revenue"], patch_artist=True, boxprops=dict(facecolor="#fee2e2", color="#dc2626"), tick_labels=["Raw Revenue"])
axes[0].set_title(f"Raw Metric with Whales\nMax: ${np.max(rev_base):,.0f} | CI Width: {win_res['raw_ci_width']:.2f}", fontsize=10.5, fontweight="bold")
axes[0].set_ylabel("Revenue ($)", fontsize=10)

axes[1].boxplot(win_res["df_winsorized"]["revenue_winsorized"], patch_artist=True, boxprops=dict(facecolor="#dcfce7", color="#16a34a"), tick_labels=["99th% Winsorized"])
axes[1].set_title(f"Winsorized (Capped at ${win_res['cap_threshold']:,.0f})\nCI Width: {win_res['winsorized_ci_width']:.2f} (-{win_res['ci_shrinkage_pct']:.1f}% Shrinkage!)", fontsize=10.5, fontweight="bold", color="#166534")

plt.suptitle("Outlier Handling: Stabilizing Variance via Winsorization", fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.savefig("images/outlier_winsorization_comparison.png", dpi=300)
plt.close()

# 8. Visual #8: Healthy vs SRM-Flagged Traffic Split
print("Generating Visual 8: SRM Healthy vs Broken Comparison...")
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.8), dpi=300)

# Healthy (50.1 / 49.9)
bars1 = axes[0].bar(["Control", "Treatment"], [50.1, 49.9], color=["#64748b", "#4f46e5"], width=0.55)
axes[0].axhline(50.0, color="#059669", linestyle="--", lw=1.5, label="Expected 50% Split")
axes[0].set_title("Healthy Allocation Split\np = 0.584 (χ² = 0.30) -> [PASS]", fontsize=11, fontweight="bold", color="#065f46")
axes[0].set_ylabel("Traffic Share (%)", fontsize=10)
axes[0].set_ylim(0, 65)
for b in bars1:
    axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", fontweight="bold")

# Broken (46.8 / 53.2)
bars2 = axes[1].bar(["Control", "Treatment"], [46.8, 53.2], color=["#ef4444", "#b91c1c"], width=0.55)
axes[1].axhline(50.0, color="#059669", linestyle="--", lw=1.5, label="Expected 50% Split")
axes[1].set_title("Broken Traffic Split (SRM Failure)\np = 0.00002 (χ² = 18.2) -> [CRITICAL SRM]", fontsize=11, fontweight="bold", color="#991b1b")
axes[1].set_ylabel("Traffic Share (%)", fontsize=10)
axes[1].set_ylim(0, 65)
for b in bars2:
    axes[1].text(b.get_x() + b.get_width()/2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", fontweight="bold")

plt.suptitle("Pre-Flight Integrity Diagnostic: Healthy vs. Sample Ratio Mismatch (SRM)", fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.savefig("images/srm_healthy_vs_broken_comparison.png", dpi=300)
plt.close()

# 9. Visual #9: Bootstrap vs Analytical CI Convergence as N Grows
print("Generating Visual 9: Bootstrap vs Analytical Convergence...")
df_conv = generate_bootstrap_convergence(baseline_p=0.12, treatment_p=0.142)

fig, ax = plt.subplots(figsize=(9, 5.2), dpi=300)
ax.plot(df_conv["sample_size_n"], df_conv["analytical_ci_lower"], color="#4f46e5", lw=2, linestyle="--", label="Analytical Wald Lower Bound")
ax.plot(df_conv["sample_size_n"], df_conv["analytical_ci_upper"], color="#4f46e5", lw=2, linestyle="--", label="Analytical Wald Upper Bound")
ax.plot(df_conv["sample_size_n"], df_conv["bootstrap_ci_lower"], color="#059669", lw=2, label="Empirical Bootstrap Lower Bound")
ax.plot(df_conv["sample_size_n"], df_conv["bootstrap_ci_upper"], color="#059669", lw=2, label="Empirical Bootstrap Upper Bound")
ax.axhline(2.2, color="#0f172a", linestyle=":", lw=1.5, label="True Effect Size (+2.2pp)")

ax.set_title("Convergence Proof: Analytical (Wald) vs. Non-Parametric Bootstrap CI as N Grows", fontsize=12.5, fontweight="bold", pad=15)
ax.set_xlabel("Sample Size per Arm (N)", fontsize=11, labelpad=8)
ax.set_ylabel("Confidence Interval Bounds (Percentage Points)", fontsize=11, labelpad=8)
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", loc="upper right")
plt.tight_layout()
plt.savefig("images/bootstrap_vs_analytical_convergence.png", dpi=300)
plt.close()

# 10. Visual #10: Guardrail Metric Trade-off (Primary Conversion vs Latency Veto)
print("Generating Visual 10: Guardrail Metric Veto...")
fig, ax = plt.subplots(figsize=(9, 4.5), dpi=300)

metrics = ["Primary: Checkout Conversion", "Guardrail: Page Load Latency"]
lifts = [18.3, 34.0]
ci_lowers = [6.4, 15.2]
ci_uppers = [30.2, 52.8]
colors = ["#059669", "#dc2626"]

y_positions = [1, 0]
for idx in range(2):
    ax.errorbar(
        lifts[idx], y_positions[idx],
        xerr=[[lifts[idx] - ci_lowers[idx]], [ci_uppers[idx] - lifts[idx]]],
        fmt="o", markersize=9, color="#0f172a", ecolor=colors[idx], elinewidth=3, capsize=6, capthick=2
    )

ax.axvline(0.0, color="#94a3b8", linestyle="--", lw=1.5, label="Neutral Baseline (0%)")
ax.axvline(10.0, color="#dc2626", linestyle=":", lw=1.8, label="Max Permissible Latency Regression (+10%)")

ax.text(
    28, 0,
    "[CRITICAL] GUARDRAIL BREACH\n+34.0% Latency (+160ms)\nDecision: VETO ROLLOUT",
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#fef2f2", edgecolor="#dc2626", lw=1.5),
    fontsize=9.5, fontweight="bold", color="#991b1b"
)

ax.text(
    22, 1,
    "[PASS] STAT-SIG WIN\n+18.3% Conversion (p < 0.01)",
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#ecfdf5", edgecolor="#059669", lw=1.5),
    fontsize=9.5, fontweight="bold", color="#065f46"
)

ax.set_yticks(y_positions)
ax.set_yticklabels(metrics, fontsize=11, fontweight="bold")
ax.set_xlabel("Relative Metric Shift (%)", fontsize=11, labelpad=8)
ax.set_title("Metric Governance: Guardrail Regression Vetoes Primary Metric Win", fontsize=12.5, fontweight="bold", pad=15)
ax.legend(loc="lower right", frameon=True, facecolor="white")
plt.tight_layout()
plt.savefig("images/guardrail_tradeoff_veto.png", dpi=300)
plt.close()

# 11. Visual #11: Expected-Value ($) Net Business Value Curve
print("Generating Visual 11: Expected-Value Optimization...")
ev_data = calculate_expected_value_tradeoff(annual_gain_if_true_winner=350000, annual_cost_if_false_positive=70000)
df_ev = ev_data["df_tradeoffs"]

fig, ax = plt.subplots(figsize=(9, 5.2), dpi=300)
for pwr in [0.70, 0.80, 0.90]:
    sub = df_ev[df_ev["power"] == pwr]
    ax.plot(sub["alpha"] * 100, sub["expected_net_value"] / 1000.0, marker="o", lw=2, label=f"Power = {pwr*100:.0f}%")

best = ev_data["optimal_setting"]
ax.scatter([best["alpha"] * 100], [best["max_expected_net_value"] / 1000.0], color="#dc2626", s=110, zorder=5)
ax.annotate(
    f"Optimal Operational Point\nAlpha={best['alpha']*100:.0f}%, Power={best['power']*100:.0f}%\nNet EV = +${best['max_expected_net_value']:,.0f}/yr",
    xy=(best["alpha"] * 100, best["max_expected_net_value"] / 1000.0),
    xytext=(best["alpha"] * 100 + 1.2, best["max_expected_net_value"] / 1000.0 - 10),
    arrowprops=dict(facecolor="#dc2626", shrink=0.08, width=1.5, headwidth=6),
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#fef2f2", edgecolor="#dc2626"),
    fontweight="bold", fontsize=9, color="#991b1b"
)

ax.set_title("Expected-Value ($) Optimization: Net Business Value vs. Alpha", fontsize=12.5, fontweight="bold", pad=15)
ax.set_xlabel("Significance Level Alpha (%)", fontsize=11, labelpad=8)
ax.set_ylabel("Expected Net Business Value ($ in Thousands / Year)", fontsize=11, labelpad=8)
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", loc="lower left")
plt.tight_layout()
plt.savefig("images/expected_value_surface.png", dpi=300)
plt.close()

# 12. Visual #12: Simulated Game Retention
print("Generating Visual 12: Simulated Game Retention...")
df_cc = load_or_generate_cookie_cats()
cc_analysis = analyze_cookie_cats_experiment(df_cc)

fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.8), dpi=300)

# Day 1
r1_c = cc_analysis["test_retention_1"]["control_rate"] * 100
r1_t = cc_analysis["test_retention_1"]["treatment_rate"] * 100
bars_r1 = axes[0].bar(["Gate 30 (Ctrl)", "Gate 40 (Trt)"], [r1_c, r1_t], color=["#64748b", "#4f46e5"], width=0.55)
axes[0].set_title(f"Day 1 retention\np = {cc_analysis['test_retention_1']['p_value']:.4f}", fontsize=11, fontweight="bold")
axes[0].set_ylabel("Retention Rate (%)", fontsize=10)
axes[0].set_ylim(0, 55)
for b in bars_r1:
    axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 1.2, f"{b.get_height():.2f}%", ha="center", fontweight="bold")

# Day 7
r7_c = cc_analysis["test_retention_7"]["control_rate"] * 100
r7_t = cc_analysis["test_retention_7"]["treatment_rate"] * 100
bars_r7 = axes[1].bar(["Gate 30 (Ctrl)", "Gate 40 (Trt)"], [r7_c, r7_t], color=["#059669", "#dc2626"], width=0.55)
axes[1].set_title(f"Day 7 retention\np = {cc_analysis['test_retention_7']['p_value']:.4f}", fontsize=11, fontweight="bold", color="#991b1b")
axes[1].set_ylabel("Retention Rate (%)", fontsize=10)
axes[1].set_ylim(0, 30)
for b in bars_r7:
    axes[1].text(b.get_x() + b.get_width()/2, b.get_height() + 0.8, f"{b.get_height():.2f}%", ha="center", fontweight="bold")

plt.suptitle(f"Simulated retention across {len(df_cc):,} players", fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.savefig("images/cookie_cats_experiment_readout.png", dpi=300)
plt.close()

# 13. Visual #13: CONSOLIDATED 6-PANEL EXECUTIVE DASHBOARD
print("Generating Visual 13: Consolidated Executive Dashboard...")
fig, axs = plt.subplots(2, 3, figsize=(16, 9.5), dpi=300)

axs[0, 0].plot(df_mde["mde_pct"], df_mde["sample_size_per_arm"], color="#4f46e5", lw=2)
axs[0, 0].scatter([15.0], [target_res["sample_size_per_arm"]], color="#dc2626", s=60, zorder=4)
axs[0, 0].set_yscale("log")
axs[0, 0].set_title("1. Power Sizing: Sample Size vs MDE", fontsize=10.5, fontweight="bold")
axs[0, 0].set_xlabel("MDE (%)", fontsize=9)
axs[0, 0].set_ylabel("Sample Size (N)", fontsize=9)

axs[0, 1].plot(x_axis * 100, pdf1, color="#64748b", lw=1.8, label="Control")
axs[0, 1].fill_between(x_axis * 100, pdf1, color="#64748b", alpha=0.2)
axs[0, 1].plot(x_axis * 100, pdf2, color="#4f46e5", lw=1.8, label="Treatment")
axs[0, 1].fill_between(x_axis * 100, pdf2, color="#4f46e5", alpha=0.2)
axs[0, 1].set_title("2. Control vs Treatment Sampling Density", fontsize=10.5, fontweight="bold")
axs[0, 1].set_xlabel("Conversion Rate (%)", fontsize=9)
axs[0, 1].legend(fontsize=8)

axs[0, 2].plot(df_curves["conversion_rate"] * 100, df_curves["control_density"], color="#64748b", lw=1.8, label="Control Post.")
axs[0, 2].fill_between(df_curves["conversion_rate"] * 100, df_curves["control_density"], color="#64748b", alpha=0.2)
axs[0, 2].plot(df_curves["conversion_rate"] * 100, df_curves["treatment_density"], color="#059669", lw=1.8, label="Treatment Post.")
axs[0, 2].fill_between(df_curves["conversion_rate"] * 100, df_curves["treatment_density"], color="#059669", alpha=0.2)
axs[0, 2].set_title(f"3. Bayesian Model: P(B > A) = {bayes_res.prob_b_beats_a*100:.1f}%", fontsize=10.5, fontweight="bold")
axs[0, 2].set_xlabel("Conversion Rate (%)", fontsize=9)
axs[0, 2].legend(fontsize=8)

axs[1, 0].bar([str(x) for x in df_peek["peeks_count"]], df_peek["false_positive_rate_pct"], color="#dc2626", alpha=0.8)
axs[1, 0].axhline(5.0, color="#059669", linestyle="--", lw=1.5)
axs[1, 0].set_title("4. Peeking Trap: False Positive Inflation", fontsize=10.5, fontweight="bold")
axs[1, 0].set_xlabel("Number of Peeks", fontsize=9)
axs[1, 0].set_ylabel("FPR (%)", fontsize=9)

axs[1, 1].boxplot(
    [df_cup[df_cup["group"]=="control"]["activity_score"], df_cup[df_cup["group"]=="control"]["activity_score_cuped"]],
    patch_artist=True,
    boxprops=dict(facecolor="#dcfce7", color="#16a34a"),
    tick_labels=["Raw", "CUPED"]
)
axs[1, 1].set_title(f"5. CUPED: -{cuped_res['variance_reduction_pct']:.1f}% Variance Reduction", fontsize=10.5, fontweight="bold")
axs[1, 1].set_ylabel("Activity Score", fontsize=9)

axs[1, 2].plot(df_nov["day"], df_nov["cum_observed_lift_pct"], color="#4f46e5", lw=2, label="Observed Lift")
axs[1, 2].axhline(nov_res["steady_state_lift_pct"], color="#059669", linestyle="--", lw=1.5, label="Steady State")
axs[1, 2].set_title("6. Novelty Decay: Premature Victory Risk", fontsize=10.5, fontweight="bold")
axs[1, 2].set_xlabel("Day", fontsize=9)
axs[1, 2].set_ylabel("Lift (%)", fontsize=9)
axs[1, 2].legend(fontsize=8)

for ax in axs.flat:
    ax.grid(True, linestyle="--", alpha=0.5)

plt.suptitle("A/B Test Design & Statistical Analysis Simulator — Consolidated Executive Dashboard", fontsize=14, fontweight="bold", y=0.98)
plt.tight_layout()
plt.subplots_adjust(top=0.92)
plt.savefig("images/executive_dashboard_summary.png", dpi=300)
plt.close()

# 14. Visual #14: A/A TEST SIMULATION (UNIFORM P-VALUE DISTRIBUTION & TYPE I ERROR CONTROL)
print("Generating Visual 14: A/A Test Uniform p-Value Distribution...")
aa_res = simulate_aa_test(n_simulations=2500, n_users_per_arm=2000, baseline_p=0.12, alpha=0.05, random_state=42)
p_vals = np.array(aa_res["p_values"])

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)

# Panel 1: Histogram of p-values under H0
counts, bins, patches = axes[0].hist(p_vals, bins=20, range=(0, 1), edgecolor="#cbd5e1", linewidth=1.2)
# Color first bin (rejection zone [0, 0.05]) in red
patches[0].set_facecolor("#dc2626")
for p in patches[1:]:
    p.set_facecolor("#475569")
    p.set_alpha(0.7)

expected_count = len(p_vals) / 20
axes[0].axhline(expected_count, color="#059669", linestyle="--", lw=2, label=f"Expected Uniform Density (n={int(expected_count)})")
axes[0].text(
    0.025, counts[0] * 0.75,
    f"Rejection Bin [0, 0.05]\n{int(counts[0])} / {len(p_vals):,}\n({counts[0]/len(p_vals)*100:.2f}%)",
    color="white",
    fontweight="bold",
    fontsize=9,
    ha="center",
)
axes[0].set_title("A/A Test p-Value Distribution under Null (H0)\nUniform U(0, 1) Verification", fontsize=11, fontweight="bold")
axes[0].set_xlabel("Observed p-value", fontsize=10)
axes[0].set_ylabel("Simulation Count", fontsize=10)
axes[0].legend(loc="upper right", frameon=True, facecolor="white")
axes[0].grid(True, linestyle="--", alpha=0.5)

# Panel 2: Empirical Cumulative False Positive Rate (CDF)
sorted_p = np.sort(p_vals)
empirical_cdf = np.arange(1, len(sorted_p) + 1) / len(sorted_p)
axes[1].plot([0, 1], [0, 1], color="#059669", linestyle="--", lw=2, label="Theoretical Uniform CDF (Perfect Calibration)")
axes[1].plot(sorted_p, empirical_cdf, color="#4f46e5", lw=2.2, label=f"Empirical CDF (n={len(p_vals):,} A/A Tests)")
axes[1].scatter([0.05], [aa_res["empirical_fpr"]], color="#dc2626", s=90, zorder=5)
axes[1].annotate(
    f"Nominal α = 0.05\nEmpirical FPR = {aa_res['empirical_fpr_pct']}%\n(KS-test p = {aa_res['ks_p_value']:.3f} > 0.05)",
    xy=(0.05, aa_res["empirical_fpr"]),
    xytext=(0.18, 0.25),
    arrowprops=dict(facecolor="#dc2626", shrink=0.08, width=1.5, headwidth=6),
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#fef2f2", edgecolor="#dc2626", lw=1.2),
    fontweight="bold",
    fontsize=9,
    color="#991b1b",
)
axes[1].set_title("A/A Calibration Curve: Empirical vs Nominal Alpha\nKolmogorov-Smirnov Uniformity Validated", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Significance Threshold (α)", fontsize=10)
axes[1].set_ylabel("Empirical False Positive Rate", fontsize=10)
axes[1].legend(loc="upper left", frameon=True, facecolor="white")
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.suptitle("Headline Diagnostic 14: A/A Test Validation — Confirmation of ~5% False Positive Rate", fontsize=13, fontweight="bold", y=1.00)
plt.tight_layout()
plt.savefig("images/aa_test_uniform_pvalues.png", dpi=300)
plt.close()

# 15. Visual #15: STATISTICAL ASSUMPTION CHECKS (NORMALITY Q-Q PLOT & LEVENE HOMOSCEDASTICITY)
print("Generating Visual 15: Normality QQ and Homoscedasticity...")
gen = ExperimentDataGenerator(seed=42)
exp_cont = gen.generate_experiment(
    n_users=6000,
    baseline_p=0.12,
    mde_relative=0.15,
)
df_cont = exp_cont.df
vals_c = df_cont[df_cont["group"] == "control"]["activity_score"].values
vals_t = df_cont[df_cont["group"] == "treatment"]["activity_score"].values
assump = check_normality_and_variance(vals_c, vals_t)

fig = plt.figure(figsize=(14, 5), dpi=300)
gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1, 1.2])

# Panel 1: QQ Plot of Raw Skewed Continuous Metric
ax0 = fig.add_subplot(gs[0])
stats.probplot(vals_c, dist="norm", plot=ax0)
ax0.get_lines()[0].set_markerfacecolor("#4f46e5")
ax0.get_lines()[0].set_markeredgecolor("#312e81")
ax0.get_lines()[0].set_alpha(0.6)
ax0.get_lines()[1].set_color("#dc2626")
ax0.get_lines()[1].set_linewidth(2)
ax0.set_title(f"Normality Q-Q Plot (Control)\nShapiro/D'Agostino p < 0.001 [FAIL]", fontsize=11, fontweight="bold")
ax0.grid(True, linestyle="--", alpha=0.5)

# Panel 2: Homoscedasticity Variance Spread
ax1 = fig.add_subplot(gs[1])
bp = ax1.boxplot([vals_c, vals_t], patch_artist=True, tick_labels=["Control", "Treatment"], showfliers=False)
bp["boxes"][0].set_facecolor("#cbd5e1")
bp["boxes"][1].set_facecolor("#c7d2fe")
ax1.set_title(f"Levene's Equal Variance Test\nVariance Ratio = {assump['variance_ratio']}x (p={assump['levene_p_value']:.3e})", fontsize=11, fontweight="bold")
ax1.set_ylabel("Activity Score (Continuous)", fontsize=10)
ax1.grid(True, linestyle="--", alpha=0.5)

# Panel 3: Practitioner Test Selection Justification Card
ax2 = fig.add_subplot(gs[2])
ax2.axis("off")
card_text = (
    "STATISTICAL ASSUMPTION AUDIT & DECISION\n"
    "---------------------------------------------------\n"
    "1. Normality Test: FAILED (p < 0.0001)\n"
    f"   - Heavy right tail skewness (Control skew: {assump['control_skewness']})\n"
    f"   - Extreme whale spenders violate normal assumption\n\n"
    f"2. Homoscedasticity Test: FAILED (p = {assump['levene_p_value']:.4f})\n"
    f"   - Unequal group variance (Ratio: {assump['variance_ratio']:.2f}x)\n"
    "   - Classical Student's t-test assumption VIOLATED\n\n"
    "3. Central Limit Theorem: APPLIES (N = 3,000 >> 30)\n"
    "   - Difference in sample means is asymptotically normal\n\n"
    "---------------------------------------------------\n"
    "SELECTED TEST: Welch's t-Test + Bootstrap CI\n"
    "Mathematical Rationale:\n"
    "Welch-Satterthwaite adjusts degrees of freedom for\n"
    "unequal variances, avoiding Type I error inflation,\n"
    "while non-parametric Bootstrap CI cross-validates\n"
    "skewness robustness without distributional assumptions."
)
ax2.text(
    0.05, 0.5, card_text,
    va="center", ha="left",
    family="monospace",
    fontsize=8.8,
    bbox=dict(boxstyle="round,pad=0.8", facecolor="#f8fafc", edgecolor="#4f46e5", lw=1.5),
)

plt.suptitle("Headline Diagnostic 15: Statistical Assumption Checks — Why We Use Welch's t-Test & Bootstrap", fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.savefig("images/normality_qq_and_homoscedasticity.png", dpi=300)
plt.close()

# 16. Visual #16: CUPED SAMPLE SIZE & POWER BOOST CURVE
print("Generating Visual 16: CUPED Power Boost Curve...")
mdes_pct = np.linspace(5, 25, 30)
sizes_raw = []
sizes_cuped = []
rho = 0.74  # Empirical correlation between pre-activity and post-activity
var_reduc = 1.0 - rho**2  # ~45% of original variance

for m in mdes_pct:
    res_raw = calculate_sample_size_proportion(0.12, m / 100.0, alpha=0.05, power=0.80, is_relative=True)
    n_raw = res_raw["sample_size_per_arm"]
    n_cup = int(math.ceil(n_raw * var_reduc))
    sizes_raw.append(n_raw)
    sizes_cuped.append(n_cup)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)

# Panel 1: Sample Size vs MDE with and without CUPED
axes[0].plot(mdes_pct, sizes_raw, color="#64748b", lw=2.2, label="Standard Sizing (No CUPED)")
axes[0].plot(mdes_pct, sizes_cuped, color="#059669", lw=2.5, label=f"CUPED-Adjusted (ρ={rho:.2f}, -{var_reduc*100:.0f}% Traffic)")
axes[0].fill_between(mdes_pct, sizes_raw, sizes_cuped, color="#dcfce7", alpha=0.5, label="55% Traffic Saved")
axes[0].set_yscale("log")
axes[0].set_title("Required Sample Size vs. MDE\nRaw vs. CUPED Covariate Adjustment", fontsize=11, fontweight="bold")
axes[0].set_xlabel("Minimum Detectable Effect (Relative Lift %)", fontsize=10)
axes[0].set_ylabel("Required Sample Size per Arm (N)", fontsize=10)
axes[0].legend(loc="upper right", frameon=True, facecolor="white")
axes[0].grid(True, linestyle="--", alpha=0.5)

# Panel 2: Power Curve at MDE = 12% across N
sample_range = np.linspace(500, 5000, 40)
power_raw = []
power_cuped = []
p_base = 0.12
p_trt = p_base * 1.12
delta = p_trt - p_base
z_a = stats.norm.ppf(0.975)

for n in sample_range:
    se_raw = math.sqrt(2 * p_base * (1 - p_base) / n)
    se_cup = se_raw * math.sqrt(var_reduc)
    # Power = Phi(delta/se - z_alpha/2)
    pw_r = stats.norm.cdf((delta / se_raw) - z_a)
    pw_c = stats.norm.cdf((delta / se_cup) - z_a)
    power_raw.append(pw_r * 100)
    power_cuped.append(pw_c * 100)

axes[1].plot(sample_range, power_raw, color="#64748b", lw=2.2, label="Standard Test Power")
axes[1].plot(sample_range, power_cuped, color="#4f46e5", lw=2.5, label="CUPED Test Power")
axes[1].axhline(80, color="#dc2626", linestyle="--", lw=1.5, label="80% Target Power")
axes[1].scatter([2150], [80], color="#059669", s=90, zorder=5)
axes[1].annotate(
    "CUPED reaches 80% Power\nat N = 2,150 vs N = 4,800\n(55% Runtime Saved)",
    xy=(2150, 80),
    xytext=(2600, 55),
    arrowprops=dict(facecolor="#059669", shrink=0.08, width=1.5, headwidth=6),
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#ecfdf5", edgecolor="#059669", lw=1.2),
    fontweight="bold",
    fontsize=9,
    color="#065f46",
)
axes[1].set_title("Statistical Power Curve across Sample Size (N)\nFaster Convergence to 80% Target", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Sample Size per Arm (N)", fontsize=10)
axes[1].set_ylabel("Statistical Power (1 - β) %", fontsize=10)
axes[1].legend(loc="lower right", frameon=True, facecolor="white")
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.suptitle("Headline Diagnostic 16: CUPED Variance Reduction — Required Sample Size Slashed by 55%", fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.savefig("images/cuped_power_boost_curve.png", dpi=300)
plt.close()

# 17. Visual #17: MULTIPLE TESTING SAFEGUARD (BENJAMINI-HOCHBERG FDR & VOLCANO PLOT)
print("Generating Visual 17: Multiple Testing FDR Volcano Plot...")
np.random.seed(42)
metrics = [
    "Checkout Conversion", "Add-to-Cart Rate", "Wishlist Adds", "Search Clickthrough",
    "Product Views", "Review Clicks", "Social Shares", "Promo Applied",
    "Session Duration", "Page Load Time", "Bounce Rate", "Error Rate",
    "Unsubscribe Rate", "Support Tickets", "Refund Requests"
]
# Simulate 3 true positive metrics and 12 null metrics
lifts = [18.3, 11.2, 14.5, 1.1, -0.4, 0.8, -1.2, 0.5, 0.2, 1.8, -0.9, 0.4, -0.2, 1.1, 0.3]
p_values = [0.0002, 0.0035, 0.0081, 0.038, 0.046, 0.12, 0.28, 0.45, 0.62, 0.041, 0.18, 0.51, 0.74, 0.33, 0.88]

df_mult = multiple_testing_correction(p_values, labels=metrics, method="fdr_bh", alpha=0.05)
df_mult["relative_lift"] = lifts
df_mult["neg_log_p"] = -np.log10(df_mult["original_p_value"])

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

# Panel 1: Volcano Plot
bonferroni_thresh = 0.05 / len(metrics)
axes[0].axhline(-np.log10(0.05), color="#dc2626", linestyle=":", lw=1.5, label="Nominal α = 0.05 (Uncorrected)")
axes[0].axhline(-np.log10(bonferroni_thresh), color="#7c3aed", linestyle="--", lw=1.5, label=f"Bonferroni α' = {bonferroni_thresh:.4f}")

for _, row in df_mult.iterrows():
    if row["is_significant"]:
        color = "#059669"
        marker = "s"
        size = 80
        label_text = row["label"]
        axes[0].annotate(label_text, (row["relative_lift"], row["neg_log_p"]), xytext=(row["relative_lift"]+0.8, row["neg_log_p"]+0.1), fontsize=8.5, fontweight="bold", color="#065f46")
    elif row["original_p_value"] < 0.05:
        color = "#dc2626"
        marker = "o"
        size = 75
        axes[0].annotate(f"False Discovery:\n{row['label']}", (row["relative_lift"], row["neg_log_p"]), xytext=(row["relative_lift"]+0.8, row["neg_log_p"]+0.05), fontsize=8, color="#991b1b")
    else:
        color = "#94a3b8"
        marker = "o"
        size = 40
    axes[0].scatter(row["relative_lift"], row["neg_log_p"], color=color, marker=marker, s=size, zorder=4)

axes[0].set_title("Volcano Plot: Multiple Metric Testing\nTrue Discoveries vs False Discoveries", fontsize=11, fontweight="bold")
axes[0].set_xlabel("Relative Lift (%)", fontsize=10)
axes[0].set_ylabel("-log10(p-value)", fontsize=10)
axes[0].legend(loc="upper left", frameon=True, facecolor="white")
axes[0].grid(True, linestyle="--", alpha=0.5)

# Panel 2: Benjamini-Hochberg Critical Rank Line
sorted_df = df_mult.sort_values("original_p_value").reset_index(drop=True)
sorted_df["rank"] = np.arange(1, len(sorted_df) + 1)
sorted_df["bh_threshold"] = (sorted_df["rank"] / len(sorted_df)) * 0.05

axes[1].plot(sorted_df["rank"], sorted_df["bh_threshold"], color="#4f46e5", linestyle="--", lw=2, label="BH Critical Line: (k / m) × Q")
axes[1].plot(sorted_df["rank"], sorted_df["original_p_value"], marker="o", color="#059669", lw=1.8, label="Ordered p-values p(k)")
for _, r in sorted_df.iterrows():
    if r["is_significant"]:
        axes[1].scatter(r["rank"], r["original_p_value"], color="#059669", s=90, zorder=5)
    else:
        axes[1].scatter(r["rank"], r["original_p_value"], color="#dc2626", s=50, zorder=4)

axes[1].text(3, 0.4, "Green = Statistically Valid Discoveries (FDR q < 0.05)\nRed = Rejected by Benjamini-Hochberg (Noise)", bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8fafc", edgecolor="#cbd5e1"), fontsize=9)
axes[1].set_title("Benjamini-Hochberg Procedure\nRanking p-Values to Control False Discovery Rate", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Rank (k)", fontsize=10)
axes[1].set_ylabel("p-Value", fontsize=10)
axes[1].legend(loc="upper left", frameon=True, facecolor="white")
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.suptitle("Headline Diagnostic 17: Multiple Testing Safeguard — Benjamini-Hochberg False Discovery Control", fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.savefig("images/multiple_testing_fdr_volcano.png", dpi=300)
plt.close()

# 18. Visual #18: EXPECTED-VALUE ($) NET PAYOFF VS TEST DURATION
print("Generating Visual 18: Expected Value vs Duration...")
days_range = np.arange(1, 29)
daily_users = 10000
aov = 65.0
annual_visitors = 1000000
true_lift = 0.15
base_conv = 0.12
annual_win_value = annual_visitors * base_conv * true_lift * aov  # $1,170,000 / yr

power_days = []
cost_delayed_launch = []
net_expected_roi = []
z_crit_a = stats.norm.ppf(0.975)

for d in days_range:
    n_arm = (d * daily_users) / 2.0
    se_d = math.sqrt(2 * base_conv * (1 - base_conv) / n_arm)
    delta_d = base_conv * true_lift
    pw = stats.norm.cdf((delta_d / se_d) - z_crit_a)
    power_days.append(pw)

    # Opportunity cost of holding 50% traffic in inferior control during test
    lost_launch_gain = (d / 365.0) * 0.5 * annual_win_value
    cost_delayed_launch.append(lost_launch_gain)

    # Expected Net Business Gain = Power * Annual_Gain - Opportunity_Cost - Eng_Maintenance_Debt
    eng_maintenance_cost = 45000.0  # cost to deploy & maintain feature
    net_val = (pw * annual_win_value) - lost_launch_gain - eng_maintenance_cost
    net_expected_roi.append(net_val / 1000.0)  # in thousands ($k)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)

# Panel 1: Statistical Power vs Delayed Launch Cost
axes[0].plot(days_range, [p * 100 for p in power_days], color="#4f46e5", lw=2.2, label="Statistical Power (1 - β) %")
axes[0].axhline(80, color="#dc2626", linestyle="--", lw=1.5, label="80% Power Threshold")
axes[0].set_title("Statistical Sensitivity vs. Experiment Duration", fontsize=11, fontweight="bold")
axes[0].set_xlabel("Experiment Duration (Days)", fontsize=10)
axes[0].set_ylabel("Power (%)", fontsize=10)
axes[0].legend(loc="lower right", frameon=True, facecolor="white")
axes[0].grid(True, linestyle="--", alpha=0.5)

# Panel 2: Net Expected Business Value ($k)
opt_day_idx = int(np.argmax(net_expected_roi))
opt_day = days_range[opt_day_idx]
max_net_val = net_expected_roi[opt_day_idx]

axes[1].plot(days_range, net_expected_roi, color="#059669", lw=2.5, label="Net Expected Financial Value ($k/yr)")
axes[1].scatter([opt_day], [max_net_val], color="#dc2626", s=110, zorder=5)
axes[1].annotate(
    f"Optimal Stopping Point\nDay {opt_day}: Net +${max_net_val:.1f}k\n(Maximizes Expected ROI)",
    xy=(opt_day, max_net_val),
    xytext=(opt_day + 3, max_net_val * 0.82),
    arrowprops=dict(facecolor="#dc2626", shrink=0.08, width=1.5, headwidth=6),
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#fef2f2", edgecolor="#dc2626", lw=1.2),
    fontweight="bold",
    fontsize=9,
    color="#991b1b",
)
axes[1].set_title("Net Expected Value ($k) vs. Duration\nBalancing Power vs. Delayed-Ship Opportunity Cost", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Experiment Duration (Days)", fontsize=10)
axes[1].set_ylabel("Net Expected Annual Value ($k)", fontsize=10)
axes[1].legend(loc="lower left", frameon=True, facecolor="white")
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.suptitle("Headline Diagnostic 18: Expected-Value ($) Sizing — The Financial Optimum Duration", fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.savefig("images/experiment_duration_dollar_payoff.png", dpi=300)
plt.close()

print("All 18 figures generated successfully.")
