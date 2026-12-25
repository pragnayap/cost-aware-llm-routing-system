# Routing Benchmark

> **Simulated.** Latency and cost come from the deterministic simulated provider's formulas (`models/pricing.py`), failures are injected, and no real API is called. Numbers show how the routing pipeline behaves, not real provider speed or reliability.

Requests: the 15 held-out evaluation questions, once per method (request numbers 1-15, in order). A failed request is recorded as an error with zero cost and zero quality; it is never retried or sent to another model (the routing policy has no fallback). Latency statistics use successful requests only; percentiles use linear interpolation. Average cost is total cost divided by all requests. Simulated throughput = successful requests / total simulated latency (sequential).

## Scenario: baseline

Failure settings: no failures injected.

| Method | Req | OK | Errors | Error rate | Avg ms | p50 | p95 | Max | Total $ | $/req | Avg quality | % cheap | % strong | Sim. req/s | Failures recorded correctly |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cheap_only | 15 | 15 | 0 | 0.000 | 278.0 | 302.0 | 424.4 | 430.0 | 0.00047 | 0.000031 | 0.743 | 100.0 | 0.0 | 3.6 | yes (0 injected) |
| strong_only | 15 | 15 | 0 | 0.000 | 861.7 | 950.0 | 1357.5 | 1550.0 | 0.01042 | 0.000695 | 0.958 | 0.0 | 100.0 | 1.2 | yes (0 injected) |
| rule_based | 15 | 15 | 0 | 0.000 | 558.7 | 366.0 | 1357.5 | 1550.0 | 0.00568 | 0.000379 | 0.958 | 60.0 | 40.0 | 1.8 | yes (0 injected) |
| logistic_regression | 15 | 15 | 0 | 0.000 | 433.3 | 334.0 | 1235.0 | 1550.0 | 0.00336 | 0.000224 | 0.872 | 80.0 | 20.0 | 2.3 | yes (0 injected) |
| neural_network | 15 | 15 | 0 | 0.000 | 433.3 | 334.0 | 1235.0 | 1550.0 | 0.00336 | 0.000224 | 0.872 | 80.0 | 20.0 | 2.3 | yes (0 injected) |

## Scenario: injected

Failure settings: requests [3, 8] fail; cheap_model responses +2000 ms.

| Method | Req | OK | Errors | Error rate | Avg ms | p50 | p95 | Max | Total $ | $/req | Avg quality | % cheap | % strong | Sim. req/s | Failures recorded correctly |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cheap_only | 15 | 13 | 2 | 0.133 | 2269.4 | 2238.0 | 2425.2 | 2430.0 | 0.00038 | 0.000025 | 0.688 | 100.0 | 0.0 | 0.4 | yes (2 injected) |
| strong_only | 15 | 13 | 2 | 0.133 | 863.5 | 950.0 | 1385.0 | 1550.0 | 0.00904 | 0.000603 | 0.835 | 0.0 | 100.0 | 1.2 | yes (2 injected) |
| rule_based | 15 | 13 | 2 | 0.133 | 1799.2 | 2190.0 | 2374.0 | 2422.0 | 0.00516 | 0.000344 | 0.835 | 60.0 | 40.0 | 0.6 | yes (2 injected) |
| logistic_regression | 15 | 13 | 2 | 0.133 | 1987.1 | 2198.0 | 2425.2 | 2430.0 | 0.00328 | 0.000218 | 0.816 | 80.0 | 20.0 | 0.5 | yes (2 injected) |
| neural_network | 15 | 13 | 2 | 0.133 | 1987.1 | 2198.0 | 2425.2 | 2430.0 | 0.00328 | 0.000218 | 0.816 | 80.0 | 20.0 | 0.5 | yes (2 injected) |

## Measured timing (varies by machine and run; not part of reproducibility checks)

Wall-clock time of the benchmark code itself with the simulated provider (no sleeping or network), so these figures say nothing about provider throughput.

| Scenario | Method | Wall seconds | Requests/second |
|---|---|---|---|
| baseline | cheap_only | 0.00252 | 5953 |
| baseline | strong_only | 0.00233 | 6441 |
| baseline | rule_based | 0.00236 | 6366 |
| baseline | logistic_regression | 0.00869 | 1727 |
| baseline | neural_network | 0.00853 | 1758 |
| injected | cheap_only | 0.00218 | 6869 |
| injected | strong_only | 0.00208 | 7217 |
| injected | rule_based | 0.00219 | 6838 |
| injected | logistic_regression | 0.00841 | 1784 |
| injected | neural_network | 0.00776 | 1934 |
