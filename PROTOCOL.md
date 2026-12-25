# Method comparison: rules written before the runs (2026-12-25)

Every method below is run and reported, whether it works or not.

**What was already seen.** Before this file existed, the full labelled data had been used for the life table, the level ranking, the quit model and a DTW + Ward clustering, and two early-warning models had been scored once on `dev`. So levels 14-20 are not a fresh discovery. To keep the estimates honest, every level claim is re-made by cross-fitting: an algorithm picks the levels on four fifths of the players and they are measured on the fifth it did not see.

| Question | Candidates | "Works" means |
|---|---|---|
| A. Which levels lose too many players? | raw rate, empirical Bayes, robust z, isolation forest, local outlier factor, robust Mahalanobis, scan window | The ten levels (or the window) picked on 4/5 of players have a quit rate above the other levels in the unseen 1/5; 95% bootstrap interval of the ratio above 1 |
| B. What precedes quitting? | tenure only, + losing streak, + gave up mid-level, + close win, + help, boosted trees | Lower log-loss on unseen players than the model without it; 95% interval of the gain above 0 |
| C. Are there player types? | k-means, Gaussian mixture, fuzzy c-means, Ward, DTW + Ward, consensus clustering | Resampling stability (adjusted Rand) of at least 0.75, and clearly more stable than on shapeless data with the same means and correlations; then a link with loss beyond pass rate and pace |
| D. Who will leave? | logistic, elastic net, splines, naive Bayes, nearest neighbours, random forest, extra trees, boosting, neural net, stack | Best 5-fold AUC on `train`; only the winner is scored on `dev` |
| E. Does help after three failures keep players? | raw difference, regression, inverse weighting, doubly robust | Interval excludes 0 and the E-value is reported; observational, so never a causal claim |

p-values from C and E are adjusted together with Benjamini-Hochberg at 5%.
