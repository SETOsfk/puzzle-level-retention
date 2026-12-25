# Part 2 protocol: Flood-It! (written before any outcome was looked at)

Source: Google's public Firebase sample, `firebase-public-project.analytics_153293282.events_*`,
12 June to 3 October 2018. Seen so far: event counts and the size of each configuration group. No outcome by group.

**What was found.** Players carry two configuration values, `initial_extra_steps` (3, 5, 10, 20) and
`ad_frequency` (2, 4, 8, 16). Among new Android players they cross in cells of about 200, which is what a
4 x 4 randomised experiment looks like. Google does not document it, so randomisation is inferred, not known.
`ad_frequency` moves with Firebase's own experiment label (`firebase_exp_1`); its exact meaning is not documented.

**Players.** First touch inside the window, first event within 1 hour of it, at least 8 days of possible follow-up.
Days are 24-hour blocks from first touch.

**1. Experiment (Android, both values present).** Outcome: any `user_engagement` event on days 1 to 7.
- Extra steps: trend over log2(5, 10, 20). The 3-step group is larger than the others and players without a
  fetched configuration also show 3, so 3 is probably the built-in default. It is reported separately.
- Ad frequency: trend over log2(2, 4, 8, 16).
- Two primary tests, Holm correction, two-sided 5 %. Differences in points with 95 % intervals.
- Before that: sample-ratio test and balance of country, hour and device. iOS is a separate check.
- Secondary, labelled so: return on day 1, active days 1 to 7, first-day games, extra steps used, uninstall.
- One interaction: extra steps by predicted risk of leaving.

**2. Prediction.** First 24 hours to "does not return on days 1 to 7". Train: first touch to 31 August; test: after.
Baseline: number of first-day games alone. Logistic regression and gradient boosting. AUC, calibration, bootstrap intervals.

**3. Clustering.** First-day behaviour, log scale, k = 2 to 8: k-means, Gaussian mixture, Ward, consensus clustering.
Stability is compared with structureless data of the same margins. Daily games on days 0 to 13: DTW + Ward.
A grouping is used only if it is stable and separates return in the test period beyond the amount played.

Null results are reported.

## Notes added after the run

- Clustering used only players who started at least one game, because the others form a group of zeros.
- The interaction used risk from country, device and platform only. First-day play comes after the extra steps, so it cannot be used there.
- Start dates differ slightly between the ad-frequency groups (p = 0.004). Adjusting for start week and background leaves the result unchanged (0.2 points per doubling, p = 0.84).
- Consensus clustering with two groups passed the rule on paper (AUC +0.007, 0.001 to 0.013). The gain is too small to matter, so no grouping is used.
- One method label in this file was reworded after the run. The method itself did not change.
