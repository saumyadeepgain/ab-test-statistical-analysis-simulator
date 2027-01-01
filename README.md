# A/B testing simulator

[**Run 1,000 simulated A/B trials**](https://saumyadeep-gain.onrender.com/experiment.html) · [Plan an experiment in Cartscope](https://saumyadeep-gain.onrender.com/cartscope.html#experiment)

The browser simulator accepts the baseline, planned effect and per-arm count from Cartscope within its input range. Set the true lift to zero to explore false positives. It simulates fixed-horizon tests using a normal approximation and runs locally.

[Open Cartscope](https://saumyadeep-gain.onrender.com/cartscope.html#experiment) · [Launch Python dashboard](https://experiments-sgain.onrender.com) · [Project portfolio](https://saumyadeep-gain.onrender.com/)

The [Cartscope experiment planner](https://saumyadeep-gain.onrender.com/cartscope.html#experiment) also accepts aggregate user and success counts. Load the game example to reproduce the day 7 result without installing Python.

The hosted Python demo uses sample data and may take a minute or two to wake up.

**Should a mobile game move its first gate from level 30 to level 40?** Use this example to design an experiment, check allocation, estimate lift and decide whether a change deserves a rollout. The original nine-tab Streamlit simulator lets you vary the assumptions; the optional tenth tab adds a conservative fixed-horizon review.

[Experiment dashboard](app.py) · [Statistical tests](src/frequentist.py) · [Decision rules](src/reporting.py) · [Test suite](tests)

![Simulated day 1 and day 7 player retention by gate assignment](images/cookie_cats_experiment_readout.png)

## Worked decision

**Keep the gate at level 30 in this simulation.** Seven-day retention fell by 0.70 percentage points after moving the gate. A two-sided 95% interval for the change runs from −1.21 to −0.19 percentage points.

| Retention | Gate 30 · 44,899 players | Gate 40 · 45,290 players | Difference | Two-sided p |
| --- | ---: | ---: | ---: | ---: |
| Day 1 | 44.76% | 44.21% | −0.55 pp | 0.0953 |
| Day 7 | 18.83% | 18.13% | −0.70 pp | 0.0068 |

This exercise treats day 7 as the primary outcome and day 1 as exploratory. The sample ratio check against 50/50 gives p = 0.193. The **[bundled sample](data/cookie_cats.csv) is synthetic**. The [generator](src/real_data_loader.py) reproduces all 90,189 rows with seed 42 and adds an extreme game-round count for the outlier demonstration. These figures describe the simulation only.

## Run it locally

Start in the repository root with a Python 3.11 or 3.12 virtual environment.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run app.py
```

Open **Game retention simulation** to reproduce the case above. To inspect the unrounded estimates directly, run the following in Python.

```python
from src.real_data_loader import analyze_cookie_cats_experiment, load_or_generate_cookie_cats

analysis = analyze_cookie_cats_experiment(load_or_generate_cookie_cats())
for day in (1, 7):
    test = analysis[f"test_retention_{day}"]
    print(day, test["absolute_lift"], test["ci_abs_lower"], test["ci_abs_upper"])
```

## Explore a different decision

| Question | Analysis | Figure |
| --- | --- | --- |
| Can available traffic detect the planned change? | [Power and minimum detectable effect](src/power_analysis.py) | [Sample size curve](images/sample_size_vs_mde_curve.png) |
| Did the groups receive the intended allocation? | [Sample ratio mismatch](src/srm_check.py) | [Allocation examples](images/srm_healthy_vs_broken_comparison.png) |
| How does checking results early affect false positives? | [Repeated looks](src/sequential.py) | [Peeking simulation](images/peeking_problem_false_positives.png) |
| Can pre-experiment activity reduce variance? | [CUPED](src/cuped.py) | [Variance comparison](images/cuped_variance_reduction.png) |
| Could a small number of players dominate a mean? | [Outlier sensitivity](src/outlier_handling.py) | [Capped and raw metrics](images/outlier_winsorization_comparison.png) |
| What is the probability of a positive lift under a chosen prior? | [Beta-binomial model](src/bayesian.py) | [Posterior distributions](images/bayesian_posteriors_overlaid.png) |

The simulator uses the design target as a rollout threshold for illustration. In a live experiment, specify a minimum worthwhile effect separately from the minimum detectable effect. Define stopping rules and guardrails before observing the results. An inconclusive test can still be consistent with meaningful benefit or harm.

## Fixed-horizon decision review (optional, synthetic only)

The tenth Streamlit tab exercises an aggregate, prespecified, fixed-horizon review without changing the previous nine tabs or their statistical engines. It separates the **minimum worthwhile absolute lift** from the MDE, requires a single final-read assertion and planned per-arm minimum sample, applies an exact allocation SRM diagnostic, and interprets each adverse binary guardrail through an upper bound on harm. Passing criteria yields **candidate for human review**, never production approval. Run `python -m unittest discover -s tests -p test_fixed_horizon.py -v` to exercise it without launching Streamlit. [Method and synthetic examples](experiment_review/README.md).

The older simulator's MDE-based verdict and plug-in-variance sequential illustration remain educational examples, not guarantees of actual optional-stopping validity or real launch risk. Use a prospectively validated sequential design for live repeated looks. A family confidence level is not the probability that a realized launch is safe or successful.

### Review safety and regression

The legacy simulator and exported readout now require human review rather than approving rollout, describe nominal significance/power without interpreting them as the probability a launch is safe, and explicitly label the plug-in sequential illustration and conditional gross revenue scenario as educational. Fixed-horizon statistical calculations are unchanged. Local verification on 30 December 2026: 43 pytest tests passed and full ten-tab Streamlit AppTest rendered with zero exceptions. The review-only CI runs bounded synthetic core, copy and reporting checks. Current public deployed simulator is older; do not treat these review fixes as production deployment.
