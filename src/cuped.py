"""
Variance Reduction Engine: CUPED (Controlled-experiment Using Pre-Experiment Data).
Implements the Deng et al. (2013) covariate adjustment technique widely utilized by
Microsoft, Netflix, and Airbnb to reduce metric variance and accelerate experiment runtimes.
"""

from typing import Dict, Tuple, Union
import numpy as np
import pandas as pd
from scipy import stats
from .frequentist import welch_t_test


def apply_cuped(
    df: pd.DataFrame,
    target_metric: str = "revenue",
    covariate_metric: str = "pre_experiment_activity",
    group_col: str = "group",
    treatment_label: str = "treatment",
    control_label: str = "control",
) -> Dict[str, Union[float, pd.DataFrame, Dict]]:
    """
    Applies CUPED adjustment to a continuous/count metric using a pre-experiment covariate.
    
    Y_cuped = Y - theta * (X - mean(X))
    where theta = Cov(Y, X) / Var(X)
    
    Parameters
    ----------
    df : pd.DataFrame
        Experiment dataframe containing target, covariate, and group columns.
    target_metric : str
        The primary KPI being evaluated during the experiment (Y).
    covariate_metric : str
        The pre-experiment baseline metric for each user (X).
    group_col : str
        Column denoting variant ('treatment' or 'control').
    """
    if target_metric not in df.columns or covariate_metric not in df.columns:
        raise ValueError("Target metric or covariate column not found in DataFrame.")

    y = df[target_metric].to_numpy(dtype=float)
    x = df[covariate_metric].to_numpy(dtype=float)

    # Calculate optimal theta: Cov(Y, X) / Var(X)
    cov_matrix = np.cov(y, x)
    cov_yx = cov_matrix[0, 1]
    var_x = cov_matrix[1, 1]

    if var_x < 1e-9:
        theta = 0.0
        corr = 0.0
    else:
        theta = float(cov_yx / var_x)
        corr = float(np.corrcoef(y, x)[0, 1])

    mean_x = float(np.mean(x))

    # Calculate adjusted metric
    y_cuped = y - theta * (x - mean_x)

    # Attach to dataframe copy
    df_out = df.copy()
    cuped_col = f"{target_metric}_cuped"
    df_out[cuped_col] = y_cuped

    # Split groups
    ctrl_raw = df[df[group_col] == control_label][target_metric].values
    trt_raw = df[df[group_col] == treatment_label][target_metric].values

    ctrl_cuped = df_out[df_out[group_col] == control_label][cuped_col].values
    trt_cuped = df_out[df_out[group_col] == treatment_label][cuped_col].values

    # Variance comparison
    var_raw = float(np.var(y, ddof=1))
    var_cuped = float(np.var(y_cuped, ddof=1))
    variance_reduction_pct = float(max(0.0, (1.0 - var_cuped / (var_raw + 1e-12)) * 100))

    # Theoretical variance reduction = rho^2
    theoretical_reduction_pct = float((corr ** 2) * 100)

    # Hypothesis tests before and after CUPED
    test_raw = welch_t_test(ctrl_raw, trt_raw)
    test_cuped = welch_t_test(ctrl_cuped, trt_cuped)

    # Equivalent sample size / duration savings
    # Because N_required is proportional to variance:
    sample_size_savings_pct = variance_reduction_pct

    return {
        "theta": theta,
        "correlation_rho": corr,
        "variance_raw": var_raw,
        "variance_cuped": var_cuped,
        "variance_reduction_pct": round(variance_reduction_pct, 2),
        "theoretical_reduction_pct": round(theoretical_reduction_pct, 2),
        "sample_size_savings_pct": round(sample_size_savings_pct, 2),
        "test_raw": test_raw,
        "test_cuped": test_cuped,
        "df_adjusted": df_out,
        "cuped_column_name": cuped_col,
    }
