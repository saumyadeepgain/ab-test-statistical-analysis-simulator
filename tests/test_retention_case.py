import pandas as pd
import pytest

from src.real_data_loader import analyze_cookie_cats_experiment
from src.reporting import generate_decision_verdict


def test_positive_interval_alone_cannot_override_target():
    result = generate_decision_verdict(True, 0.02, 0.05, 0.01, 0.03, 0.001)
    assert result["action"] != "SHIP"


@pytest.mark.parametrize("field, value", [
    ("userid", 2), ("version", "unknown"), ("retention_1", None), ("retention_7", 2)
])
def test_invalid_player_data(field, value):
    df = pd.DataFrame(dict(userid=[1, 2], version=["gate_30", "gate_40"],
                           retention_1=[1, 1], retention_7=[0, 1], sum_gamerounds=[2, 3]))
    df.loc[0, field] = value
    with pytest.raises(ValueError):
        analyze_cookie_cats_experiment(df)
