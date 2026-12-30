"""
Expanded Unit Test Suite for A/B Test Statistical Engines.
Validates all custom mathematical formulas, assumption checks, outlier winsorization,
novelty decay, expected-value sizing, and real dataset pipelines against standard benchmarks.
"""

import math
import numpy as np
import pytest
from scipy import stats

from src.power_analysis import (
    calculate_sample_size_proportion,
    calculate_sample_size_continuous,
    generate_mde_curve,
    generate_power_curve,
    calculate_test_duration,
    benchmark_power_implementations,
)
from src.srm_check import check_srm
from src.frequentist import (
    two_proportion_z_test,
    welch_t_test,
    bootstrap_ci,
    multiple_testing_correction,
    simulate_aa_test,
)
from src.bayesian import beta_binomial_test
from src.sequential import simulate_peeking_problem, compute_msprt_p_value
from src.cuped import apply_cuped
from src.data_generator import ExperimentDataGenerator
from src.reporting import generate_decision_verdict, calculate_financial_impact
from src.assumption_checks import check_normality_and_variance
from src.outlier_handling import detect_and_winsorize
from src.novelty_decay import simulate_novelty_decay
from src.expected_value_sizing import calculate_expected_value_tradeoff
from src.real_data_loader import load_or_generate_cookie_cats, analyze_cookie_cats_experiment


def test_sample_size_proportion_matches_statsmodels():
    """Verify analytical sample size aligns closely with statsmodels NormalIndPower."""
    res = calculate_sample_size_proportion(
        baseline_p=0.10,
        mde=0.15,
        alpha=0.05,
        power=0.80,
        is_relative=True,
    )
    n_analytical = res["sample_size_per_arm"]
    n_sm = res["sample_size_statsmodels"]

    relative_error = abs(n_analytical - n_sm) / n_sm
    assert relative_error < 0.05, f"Analytical {n_analytical} vs SM {n_sm} relative error {relative_error:.3f}"
    assert n_analytical > 1000


def test_sample_size_continuous_matches_statsmodels():
    """Verify continuous sample size aligns with statsmodels TTestIndPower."""
    res = calculate_sample_size_continuous(
        baseline_mean=50.0,
        mde=0.05,
        std_dev=20.0,
        alpha=0.05,
        power=0.80,
        is_relative=True,
    )
    n_analytical = res["sample_size_per_arm"]
    n_sm = res["sample_size_statsmodels"]
    assert abs(n_analytical - n_sm) <= 5


def test_benchmark_power_table_alignment():
    """Verify hand-rolled power formula matches statsmodels across multiple test configurations."""
    df_bench = benchmark_power_implementations(
        baseline_rates=[0.05, 0.15],
        mde_relative_list=[0.10, 0.20],
    )
    assert len(df_bench) == 4
    assert df_bench["is_aligned"].all()


def test_mde_curve_monotonicity():
    """Smaller MDE must strictly require larger sample sizes."""
    df_mde = generate_mde_curve(baseline_p=0.10, mde_range=np.array([0.05, 0.10, 0.20]))
    sizes = df_mde["sample_size_per_arm"].tolist()
    assert sizes[0] > sizes[1] > sizes[2], "Sample size must decrease as MDE increases."


def test_duration_calculator():
    """Ensure business cycle logic enforces minimum 7-day rule for seasonality."""
    dur = calculate_test_duration(
        sample_size_per_arm=500,
        daily_traffic=10000,
        traffic_allocation=1.0,
        min_business_cycles=1,
    )
    assert dur["calendar_days"] == 1
    assert dur["recommended_days"] == 7  # 7-day minimum cycle rule
    assert dur["seasonality_warning"] is True


def test_srm_check_clean_vs_violated():
    """Ensure Pearson Chi-Square detects SRM accurately."""
    clean = check_srm(observed_control=50050, observed_treatment=49950, expected_split_treatment=0.5)
    assert clean["status"] == "PASS"
    assert clean["is_srm"] is False

    broken = check_srm(observed_control=53000, observed_treatment=47000, expected_split_treatment=0.5)
    assert broken["status"] == "FAIL"
    assert broken["severity"] == "CRITICAL_SRM"
    assert broken["is_srm"] is True
    assert broken["p_value"] < 1e-10


def test_two_proportion_z_test_matches_statsmodels():
    """Verify custom Z-test yields identical p-value and Z-statistic to statsmodels."""
    res = two_proportion_z_test(
        count_control=120,
        nobs_control=1000,
        count_treatment=155,
        nobs_treatment=1000,
        alpha=0.05,
    )
    assert abs(res["p_value"] - res["p_value_statsmodels"]) < 1e-4
    assert res["z_statistic"] > 0
    assert res["is_significant"] is True


def test_welch_t_test_matches_scipy():
    """Verify custom Welch's t-test yields identical statistics to scipy.stats.ttest_ind."""
    rng = np.random.default_rng(123)
    c_data = rng.normal(loc=10.0, scale=2.0, size=150)
    t_data = rng.normal(loc=11.0, scale=3.5, size=180)

    res = welch_t_test(c_data, t_data)
    assert abs(res["p_value"] - res["p_value_scipy"]) < 1e-5
    assert res["degrees_of_freedom"] > 100


def test_bootstrap_ci_consistency():
    """Verify empirical bootstrap CI contains the observed mean difference."""
    rng = np.random.default_rng(42)
    c_data = rng.exponential(scale=10.0, size=200)
    t_data = rng.exponential(scale=12.0, size=200)

    boot = bootstrap_ci(c_data, t_data, n_resamples=1000)
    assert boot["ci_lower"] <= boot["observed_diff"] <= boot["ci_upper"]
    assert boot["bootstrap_se"] > 0


def test_bayesian_beta_binomial():
    """Verify Bayesian posterior calculation and directionality."""
    res = beta_binomial_test(
        count_control=100,
        nobs_control=1000,
        count_treatment=140,
        nobs_treatment=1000,
        n_samples=10000,
    )
    assert res.prob_b_beats_a > 0.95
    assert res.expected_loss_b < 0.005
    assert res.verdict in ["STRONG_WIN", "MODERATE_WIN"]


def test_peeking_problem_inflation():
    """Verify peeking increases false positive rate on A/A tests."""
    sim = simulate_peeking_problem(
        n_simulations=100,
        n_users_per_arm=500,
        baseline_p=0.10,
        peek_frequencies=[1, 10],
    )
    df_sum = sim["summary"]
    fpr_1 = df_sum[df_sum["peeks_count"] == 1]["false_positive_rate"].values[0]
    fpr_10 = df_sum[df_sum["peeks_count"] == 10]["false_positive_rate"].values[0]
    assert fpr_10 >= fpr_1


def test_msprt_always_valid_p_value():
    """Verify mSPRT computes valid likelihood ratio and bounded p-value in [0, 1]."""
    res = compute_msprt_p_value(
        count_control=100,
        nobs_control=1000,
        count_treatment=130,
        nobs_treatment=1000,
    )
    assert 0.0 <= res["always_valid_p_value"] <= 1.0
    assert res["likelihood_ratio_lambda"] >= 1.0


def test_cuped_variance_reduction():
    """Verify CUPED strictly reduces variance when pre/post correlation is positive."""
    gen = ExperimentDataGenerator(seed=99)
    exp = gen.generate_experiment(n_users=2000, covariate_correlation=0.75)
    cuped_res = apply_cuped(exp.df, target_metric="activity_score", covariate_metric="pre_experiment_activity")

    assert cuped_res["variance_cuped"] < cuped_res["variance_raw"]
    assert cuped_res["variance_reduction_pct"] > 30.0
    assert cuped_res["sample_size_savings_pct"] > 30.0


def test_decision_verdict_rules():
    """Verify decision engine assigns proper actions across test outcomes."""
    win_verdict = generate_decision_verdict(
        is_stat_sig=True,
        observed_lift=0.18,
        mde_target=0.15,
        ci_lower=0.04,
        ci_upper=0.32,
        p_value=0.008,
    )
    assert win_verdict["action"] == "REVIEW REQUIRED"

    srm_verdict = generate_decision_verdict(
        is_stat_sig=True,
        observed_lift=0.20,
        mde_target=0.15,
        ci_lower=0.05,
        ci_upper=0.35,
        p_value=0.001,
        has_srm=True,
    )
    assert srm_verdict["action"] == "DO NOT SHIP / FIX LOGGING"


def test_financial_impact_calculation():
    """Verify financial conversion math."""
    fin = calculate_financial_impact(
        baseline_conversions=10000,
        observed_abs_lift=0.02,
        ci_abs_lower=0.01,
        ci_abs_upper=0.03,
        annual_eligible_visitors=1_000_000,
        average_order_value=60.0,
    )
    assert fin["point_incremental_conversions"] == 20000
    assert fin["point_incremental_revenue"] == 1_200_000.0


def test_normality_and_variance_diagnostics():
    """Verify assumption check detects unequal variances and suggests Welch's t-test."""
    rng = np.random.default_rng(42)
    c_norm = rng.normal(10, 2, 200)
    t_norm = rng.normal(10, 8, 200)  # 4x variance difference

    checks = check_normality_and_variance(c_norm, t_norm)
    assert checks["is_equal_variance"] is False
    assert "Welch" in checks["recommended_test"]
    assert checks["variance_ratio"] > 3.0


def test_outlier_winsorization():
    """Verify Winsorization caps extreme values and significantly narrows CI width."""
    rng = np.random.default_rng(42)
    base = rng.lognormal(2.5, 0.5, 1000)
    # Add a massive whale spender
    base[0] = 50000.0
    groups = ["control" if i % 2 == 0 else "treatment" for i in range(1000)]
    import pandas as pd
    df_test = pd.DataFrame({"revenue": base, "group": groups})

    out = detect_and_winsorize(df_test, metric_col="revenue", percentile_cap=99.0)
    assert out["outliers_count"] > 0
    assert out["winsorized_variance"] < out["raw_variance"]
    assert out["ci_shrinkage_pct"] > 50.0  # Capping the 50k whale cuts CI width by >50%!


def test_novelty_decay_trajectory():
    """Verify novelty decay simulation shows higher observed lift on Day 2 than Day 14."""
    res = simulate_novelty_decay(
        n_days=14,
        daily_traffic_per_arm=500,
        baseline_rate=0.10,
        steady_state_lift=0.03,
        initial_novelty_boost=0.30,
        decay_half_life_days=2.5,
    )
    assert res["day2_cumulative_lift"] > res["final_cumulative_lift"]
    assert res["decay_percentage"] > 20.0


def test_expected_value_sizing():
    """Verify expected-value sizing assigns risk-averse settings when failure cost is high."""
    res_high_risk = calculate_expected_value_tradeoff(
        annual_gain_if_true_winner=100_000,
        annual_cost_if_false_positive=200_000,  # 2x gain
    )
    assert res_high_risk["recommended_alpha"] == 0.01

    res_growth = calculate_expected_value_tradeoff(
        annual_gain_if_true_winner=500_000,
        annual_cost_if_false_positive=20_000,  # tiny cost
    )
    assert res_growth["recommended_alpha"] == 0.10


def test_cookie_cats_pipeline():
    """Verify Cookie Cats data loader and full experiment analysis."""
    df_cc = load_or_generate_cookie_cats(n_users=5000, data_path="data/test_cookie_cats.csv")
    assert len(df_cc) == 5000
    assert "sum_gamerounds" in df_cc.columns
    assert "retention_1" in df_cc.columns

    analysis = analyze_cookie_cats_experiment(df_cc)
    assert analysis["srm_result"]["status"] == "PASS"
    assert "ci_rel_lower" in analysis["test_retention_1"]
    assert analysis["outlier_analysis_rounds"]["outliers_count"] > 0


def test_simulate_aa_test_calibration():
    """Verify that A/A simulation produces nominal ~5% false positive rate under null."""
    res = simulate_aa_test(
        n_simulations=1000,
        n_users_per_arm=1000,
        baseline_p=0.10,
        alpha=0.05,
        random_state=42,
    )
    # Empirical FPR should be within [0.030, 0.070] for 1000 runs
    assert 0.030 <= res["empirical_fpr"] <= 0.070
    assert res["is_calibrated"] is True
    # Uniformity p-value should not reject uniformity
    assert res["is_uniform"] is True


def test_multiple_testing_correction_fdr():
    """Verify that Benjamini-Hochberg procedure controls false discoveries."""
    p_values = [0.0001, 0.001, 0.004, 0.035, 0.045, 0.15, 0.40, 0.85]
    labels = [f"Metric {i+1}" for i in range(len(p_values))]
    df_res = multiple_testing_correction(p_values, labels=labels, method="fdr_bh", alpha=0.05)
    
    assert len(df_res) == 8
    # Top 3 must remain significant under FDR
    assert df_res.loc[0, "is_significant"] == True
    assert df_res.loc[1, "is_significant"] == True
    assert df_res.loc[2, "is_significant"] == True
    # The marginal ones (p=0.035, 0.045) should be controlled/rejected
    assert df_res.loc[7, "is_significant"] == False
