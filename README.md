# Did job training increase earnings?

I used the LaLonde data to estimate how job training affected earnings in 1978. Participants earned **$635 less** than the comparison group on average. They also entered the program with very different earnings histories. I wanted to know how much of that gap would survive a fairer comparison.

[Results and diagnostics](reports/causal_results.md) · [Executive memo](reports/executive_memo.md) · [Methods](reports/methods_appendix.md) · [Notebook](notebooks/causal_walkthrough.ipynb)

## How the estimate changes

| Comparison | Estimated difference in 1978 earnings | 95% bootstrap interval |
| --- | ---: | ---: |
| Unadjusted group means | −\$635 | −\$1,145 to +\$369 |
| Stabilized inverse probability weighting | +\$700 | −\$958 to +\$2,888 |
| Cross-fitted doubly robust estimate | +\$435 | −\$1,987 to +\$2,889 |

I use the cross-fitted estimate as my main full-sample result. It combines a model of program participation with models of earnings, fitting them on separate folds from the observations they score. **The interval leaves room for both a decline and a gain.** I wouldn’t use the positive point estimate alone to justify expanding the program.

## Who has a credible comparison?

Only 65.3% of the 614 people had an estimated probability of participation between 10% and 90%. Restricting the analysis to that group raises the estimate to about $1,426. It also changes the population the estimate describes.

![Estimated propensity scores for participants and controls](reports/figures/propensity_overlap.png)

I checked matching with and without a caliper, overlap weights, trimming, and prior earnings as placebo outcomes. The [balance plot](reports/figures/love_plot.png) shows why I’m cautious. Even after stabilized weighting, the standardized difference in education was 0.34. Any causal interpretation also assumes the observed variables account for the factors affecting both participation and earnings.

## Reproduce the analysis

Use Python 3.11+ and Make from the repository root in a Unix-like shell.

```bash
make setup
make test
make demo
```

The first command creates `.venv`. The demo [downloads](scripts/download_data.py) the [MatchIt version of LaLonde](https://vincentarelbundock.github.io/Rdatasets/doc/MatchIt/lalonde.html) to `data/raw/lalonde.csv` if absent, then rebuilds the Markdown reports and [figures](reports/figures/).

The [analysis script](scripts/run_demo.py) ties together the [estimators and bootstrap routines](src/causal_eval/estimators.py) and the [overlap and balance checks](src/causal_eval/diagnostics.py).
