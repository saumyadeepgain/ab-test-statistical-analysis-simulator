"""
A/B Test Design & Statistical Analysis Simulator
A modern, production-grade statistical experimentation package for product analytics.
"""

from .power_analysis import (
    calculate_sample_size_proportion,
    calculate_sample_size_continuous,
    generate_mde_curve,
    generate_power_curve,
    calculate_test_duration,
    benchmark_power_implementations,
)
from .data_generator import (
    ExperimentDataGenerator,
    SyntheticExperiment,
)
from .srm_check import check_srm
from .frequentist import (
    two_proportion_z_test,
    welch_t_test,
    bootstrap_ci,
    multiple_testing_correction,
    generate_bootstrap_convergence,
    simulate_aa_test,
)
from .bayesian import (
    beta_binomial_test,
    BayesianABResult,
    get_posterior_curves,
)
from .sequential import (
    simulate_peeking_problem,
    compute_msprt_p_value,
)
from .cuped import apply_cuped
from .reporting import (
    generate_decision_verdict,
    calculate_financial_impact,
    generate_experiment_report_markdown,
)
from .assumption_checks import check_normality_and_variance
from .outlier_handling import detect_and_winsorize
from .novelty_decay import simulate_novelty_decay
from .expected_value_sizing import calculate_expected_value_tradeoff
from .real_data_loader import load_or_generate_cookie_cats, analyze_cookie_cats_experiment

__all__ = [
    "calculate_sample_size_proportion",
    "calculate_sample_size_continuous",
    "generate_mde_curve",
    "generate_power_curve",
    "calculate_test_duration",
    "benchmark_power_implementations",
    "ExperimentDataGenerator",
    "SyntheticExperiment",
    "check_srm",
    "two_proportion_z_test",
    "welch_t_test",
    "bootstrap_ci",
    "multiple_testing_correction",
    "generate_bootstrap_convergence",
    "simulate_aa_test",
    "beta_binomial_test",
    "BayesianABResult",
    "get_posterior_curves",
    "simulate_peeking_problem",
    "compute_msprt_p_value",
    "apply_cuped",
    "generate_decision_verdict",
    "calculate_financial_impact",
    "generate_experiment_report_markdown",
    "check_normality_and_variance",
    "detect_and_winsorize",
    "simulate_novelty_decay",
    "calculate_expected_value_tradeoff",
    "load_or_generate_cookie_cats",
    "analyze_cookie_cats_experiment",
]

