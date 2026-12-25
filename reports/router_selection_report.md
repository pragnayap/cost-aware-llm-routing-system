# Router Cost-Quality Comparison and Selection

> **Simulated results.** Answers come from a deterministic mock provider whose per-model success rates are assumptions (see `models/simulated.py`). These numbers describe the routing pipeline under that simulation, **not real model performance or real prices**.

Scope: **held-out evaluation questions only** (15 questions, never used to train any router). With so few questions, one answer moves averages noticeably; differences between routers are indicative, not statistically established.
Quality threshold: **0.85** average overall quality (configurable).

## Selected router

**logistic_regression** (utility 0.721).  Quality 0.872 (threshold 0.85), cost $0.00336 (67.8% below strong_only), average latency 433.3 ms, 12 parameters.

### Selection rule

1. Only the three routers are candidates (the two single-model methods are references).
2. Gate: a router must reach the quality threshold (average overall quality on the held-out questions) and have an error rate no higher than 0%; otherwise it is excluded, however cheap it is.
3. Rank the remaining routers by utility = w_quality x quality + w_cost x (1 - cost / strong_only cost) + w_latency x (1 - avg latency / strong_only avg latency) + w_complexity x (1 - parameters / most complex router's parameters). Each term is clipped to [0, 1].
4. Ties go to the router with fewer parameters, then lower cost, then name.
5. If no router passes the gate, none is selected.

Weights: quality 0.30, cost 0.40, latency 0.20, complexity 0.10.

| Router | Utility | Quality | Cost term | Latency term | Complexity term |
|---|---|---|---|---|---|
| logistic_regression | 0.721 | 0.872 | 0.678 | 0.497 | 0.886 |
| rule_based | 0.638 | 0.958 | 0.455 | 0.352 | 0.981 |
| neural_network | 0.632 | 0.872 | 0.678 | 0.497 | 0.000 |

### How sensitive is the choice?

Selected router under other settings (same data):

| Setting | Selected |
|---|---|
| weights: default | logistic_regression |
| weights: quality_heavy | rule_based |
| weights: cost_heavy | logistic_regression |
| quality threshold 0.80 | logistic_regression |
| quality threshold 0.85 | logistic_regression |
| quality threshold 0.90 | rule_based |
| quality threshold 0.95 | rule_based |

## All five methods (held-out questions)

| Method | Total cost ($) | Correct. | Relev. | Compl. | Overall | Avg latency (ms) | Error rate | % to strong | Parameters | Saved vs strong | Meets threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cheap_only | 0.00047 | 0.776 | 0.800 | 0.652 | 0.743 | 278.0 | 0.00 | 0.0 | 0 | 95.5% | no |
| strong_only | 0.01042 | 1.000 | 1.000 | 0.859 | 0.958 | 861.7 | 0.00 | 100.0 | 0 | 0.0% | yes |
| rule_based | 0.00568 | 1.000 | 1.000 | 0.859 | 0.958 | 558.7 | 0.00 | 40.0 | 2 | 45.5% | yes |
| logistic_regression | 0.00336 | 0.909 | 0.933 | 0.770 | 0.872 | 433.3 | 0.00 | 20.0 | 12 | 67.8% | yes |
| neural_network | 0.00336 | 0.909 | 0.933 | 0.770 | 0.872 | 433.3 | 0.00 | 20.0 | 105 | 67.8% | yes |

Model complexity: cheap_only = 0 parameters; strong_only = 0 parameters; rule_based = 2 thresholds (complexity_score, word_count) fit on training split only; logistic_regression = 12 parameters (linear: 11 weights + intercept); neural_network = 105 parameters (MLP, hidden layers (8,)).

## Cost-quality curve

![Cost-quality curve](cost_quality_curve.svg)

For each quality threshold, the cheapest method that still meets it and the cost saved relative to strong_only. With five discrete methods this is a step curve.

| Quality threshold | Cheapest method meeting it | Quality | Total cost ($) | Cost saved vs strong_only |
|---|---|---|---|---|
| 0.50 | cheap_only | 0.743 | 0.00047 | 95.5% |
| 0.55 | cheap_only | 0.743 | 0.00047 | 95.5% |
| 0.60 | cheap_only | 0.743 | 0.00047 | 95.5% |
| 0.65 | cheap_only | 0.743 | 0.00047 | 95.5% |
| 0.70 | cheap_only | 0.743 | 0.00047 | 95.5% |
| 0.75 | logistic_regression | 0.872 | 0.00336 | 67.8% |
| 0.80 | logistic_regression | 0.872 | 0.00336 | 67.8% |
| 0.85 | logistic_regression | 0.872 | 0.00336 | 67.8% |
| 0.90 | rule_based | 0.958 | 0.00568 | 45.5% |
| 0.95 | rule_based | 0.958 | 0.00568 | 45.5% |

## Training time (measured; varies by machine and run, not used in selection)

| Router | Training time (s) |
|---|---|
| rule_based | 0.0012 |
| logistic_regression | 0.0033 |
| neural_network | 0.0111 |
