"""
Outlier Handling & Winsorization Engine for Continuous Metrics.
Models the impact of extreme spenders ("whales") on A/B tests and demonstrates
how Winsorization (capping at 95th/99th percentile) stabilizes variance and narrows confidence intervals.
"""

from typing import Dict, List, Tuple, Union
import numpy as np
import pandas as pd
from scipy import stats
from .frequentist import welch_t_test


def detect_and_winsorize(
    df: pd.DataFrame,
    metric_col: str = "revenue",
    group_col: str = "group",
    treatment_label: str = "treatment",
    control_label: str = "control",
    percentile_cap: float = 99.0,
) -> Dict[str, Union[float, int, pd.DataFrame, Dict]]:
    """
    Detects outliers and applies percentile-based Winsorization (capping).
    Evaluates Welch's t-test before and after capping to demonstrate impact on CI width and p-values.
    
    Parameters
    ----------
    df : pd.DataFrame
        Experiment dataframe.
    metric_col : str
        Target continuous metric containing potential outliers (e.g., revenue or game rounds).
    group_col : str
        Column denoting variant.
    percentile_cap : float, default=99.0
        Percentile above which values are capped (e.g. 99.0 for top 1%).
    """
    if metric_col not in df.columns:
        raise ValueError(f"Column '{metric_col}' not found in DataFrame.")

    raw_values = df[metric_col].to_numpy(dtype=float)
    cap_threshold = float(np.percentile(raw_values, percentile_cap))

    # Detect outliers via IQR rule
    q25, q75 = np.percentile(raw_values, 25), np.percentile(raw_values, 75)
    iqr = q75 - q25
    iqr_upper_bound = q75 + 1.5 * iqr
    iqr_outliers_count = int(np.sum(raw_values > iqr_upper_bound))
    percentile_outliers_count = int(np.sum(raw_values > cap_threshold))

    # Apply Winsorization
    winsorized_col = f"{metric_col}_winsorized"
    df_out = df.copy()
    df_out[winsorized_col] = np.clip(raw_values, None, cap_threshold)

    # Separate raw groups
    c_raw = df_out[df_out[group_col] == control_label][metric_col].values
    t_raw = df_out[df_out[group_col] == treatment_label][metric_col].values

    # Separate winsorized groups
    c_win = df_out[df_out[group_col] == control_label][winsorized_col].values
    t_win = df_out[df_out[group_col] == treatment_label][winsorized_col].values

    # Run tests before and after
    test_raw = welch_t_test(c_raw, t_raw)
    test_win = welch_t_test(c_win, t_win)

    # Variance and CI comparison
    raw_var = float(np.var(raw_values, ddof=1))
    win_var = float(np.var(df_out[winsorized_col].values, ddof=1))
    var_reduction_pct = float((1.0 - win_var / (raw_var + 1e-12)) * 100)

    ci_width_raw = test_raw["ci_upper"] - test_raw["ci_lower"]
    ci_width_win = test_win["ci_upper"] - test_win["ci_lower"]
    ci_shrinkage_pct = float((1.0 - ci_width_win / (ci_width_raw + 1e-12)) * 100)

    return {
        "metric_name": metric_col,
        "cap_percentile": percentile_cap,
        "cap_threshold": round(cap_threshold, 2),
        "total_rows": len(df),
        "outliers_count": percentile_outliers_count,
        "outliers_pct": round((percentile_outliers_count / len(df)) * 100, 2),
        "raw_variance": round(raw_var, 2),
        "winsorized_variance": round(win_var, 2),
        "variance_reduction_pct": round(var_reduction_pct, 2),
        "raw_ci_width": round(ci_width_raw, 4),
        "winsorized_ci_width": round(ci_width_win, 4),
        "ci_shrinkage_pct": round(ci_shrinkage_pct, 2),
        "test_raw": test_raw,
        "test_winsorized": test_win,
        "df_winsorized": df_out,
        "winsorized_col_name": winsorized_col,
    }
