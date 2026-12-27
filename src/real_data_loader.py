"""
Simulated game retention experiment inspired by Cookie Cats.
Generates a seeded example with non-round sample sizes, missingness checks,
and extreme whale outliers (e.g. 49,854 game rounds).
"""

from typing import Dict, Optional, Tuple
import os
import numpy as np
import pandas as pd
from .srm_check import check_srm
from .frequentist import two_proportion_z_test, welch_t_test, bootstrap_ci
from .outlier_handling import detect_and_winsorize
from .bayesian import beta_binomial_test


def load_or_generate_cookie_cats(
    data_path: str = "data/cookie_cats.csv",
    n_users: int = 90189,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Read a supplied CSV or generate simulated players when the file is absent.
    
    Columns:
    - userid: unique user identifier
    - version: gate_30 (Control) vs gate_40 (Treatment)
    - sum_gamerounds: continuous game rounds played (contains extreme whale outlier ~49,854)
    - retention_1: bool (Day 1 retention ~44.8% control vs 44.2% treatment)
    - retention_7: bool (Day 7 retention ~19.0% control vs 18.2% treatment)
    """
    os.makedirs(os.path.dirname(data_path) if os.path.dirname(data_path) else ".", exist_ok=True)
    if os.path.exists(data_path):
        return pd.read_csv(data_path)
    alt_path = os.path.join("..", data_path)
    if os.path.exists(alt_path):
        return pd.read_csv(alt_path)

    rng = np.random.default_rng(seed)

    # Target allocation for the simulation: 45,489 out of 90,189 in gate_40 (50.44%)
    p_gate40 = 45489.0 / 90189.0
    is_gate40 = rng.binomial(n=1, p=p_gate40, size=n_users)
    version = np.where(is_gate40 == 1, "gate_40", "gate_30")

    # Assumed retention probabilities
    p_ret1_c, p_ret1_t = 0.4482, 0.4423
    p_ret7_c, p_ret7_t = 0.1902, 0.1820

    retention_1 = np.where(
        is_gate40 == 1,
        rng.binomial(1, p_ret1_t, size=n_users),
        rng.binomial(1, p_ret1_c, size=n_users),
    )
    retention_7 = np.where(
        is_gate40 == 1,
        rng.binomial(1, p_ret7_t, size=n_users),
        rng.binomial(1, p_ret7_c, size=n_users),
    )

    # Game rounds (Log-normal with zero-inflation and a massive whale outlier)
    rounds_base = rng.lognormal(mean=2.8, sigma=1.3, size=n_users)
    rounds = np.round(np.where(rng.random(n_users) < 0.04, 0, rounds_base)).astype(int)

    # Inject a single extreme value for the outlier exercise.
    rounds[0] = 49854

    user_ids = [1000000 + i for i in range(n_users)]

    df = pd.DataFrame({
        "userid": user_ids,
        "version": version,
        "sum_gamerounds": rounds,
        "retention_1": retention_1.astype(bool),
        "retention_7": retention_7.astype(bool),
    })

    df.to_csv(data_path, index=False)
    return df


def analyze_cookie_cats_experiment(df: pd.DataFrame) -> Dict[str, object]:
    """
    Executes an end-to-end audit on the supplied player data:
    1. Pre-flight SRM check on gate_30 vs gate_40 split
    2. Retention-1 and Retention-7 proportions tests
    3. Game rounds analysis with Outlier Winsorization before/after
    4. Bayesian posterior calculation
    """
    if df["userid"].isna().any() or df["userid"].duplicated().any():
        raise ValueError("Expected one row per unique player")
    if set(df["version"]) != {"gate_30", "gate_40"}:
        raise ValueError("Expected observations for both gate_30 and gate_40 only")
    for metric in ("retention_1", "retention_7"):
        if not df[metric].isin([0, 1]).all():
            raise ValueError(f"{metric} must contain binary outcomes for every player")
    n_c = int((df["version"] == "gate_30").sum())
    n_t = int((df["version"] == "gate_40").sum())

    # 1. SRM Check
    srm_res = check_srm(n_c, n_t, expected_split_treatment=0.50)

    # 2. Retention 1 Analysis
    r1_c = int(df[df["version"] == "gate_30"]["retention_1"].sum())
    r1_t = int(df[df["version"] == "gate_40"]["retention_1"].sum())
    test_ret1 = two_proportion_z_test(r1_c, n_c, r1_t, n_t)

    # 3. Retention 7 Analysis
    r7_c = int(df[df["version"] == "gate_30"]["retention_7"].sum())
    r7_t = int(df[df["version"] == "gate_40"]["retention_7"].sum())
    test_ret7 = two_proportion_z_test(r7_c, n_c, r7_t, n_t)

    # 4. Game Rounds Outlier Winsorization
    outlier_res = detect_and_winsorize(
        df=df,
        metric_col="sum_gamerounds",
        group_col="version",
        treatment_label="gate_40",
        control_label="gate_30",
        percentile_cap=99.0,
    )

    # 5. Bayesian Model on Day 7 Retention
    bayes_ret7 = beta_binomial_test(r7_c, n_c, r7_t, n_t)

    return {
        "n_control": n_c,
        "n_treatment": n_t,
        "srm_result": srm_res,
        "test_retention_1": test_ret1,
        "test_retention_7": test_ret7,
        "outlier_analysis_rounds": outlier_res,
        "bayesian_retention_7": bayes_ret7,
    }
