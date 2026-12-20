# CRVAN: Replaying the CoIL 2000 Caravan Insurance Challenge, With Error Bars

**Dataset:** UCI 125, *Insurance Company Benchmark (CoIL 2000)*: 5,822 training customers of a Dutch insurer, 85 socio-demographic and product-ownership variables, and 4,000 test customers whose answers were revealed after the competition.
**Task, as set in 2000:** pick the 800 test customers most likely to hold a caravan (mobile home) policy. The test set holds 238 owners, so a random mailing finds 47.6 on average; the winning entry found **121**.
**Question:** with today's tools, how close do we get, and how much of a competition ranking is luck?

![Official test](images/crvan_official_hits.png)

## Key numbers

| Owners found among the 800 mailed | Official test | 90 % bootstrap interval |
|---|---|---|
| LightGBM (shallow, regularised) | **119** | 104 to 138 |
| Logistic regression (L2) | **117** | 100 to 134 |
| Naive Bayes | 102 | 86 to 118 |
| Two-variable rule: car-policy contribution, then purchasing power (no fitting) | 96 | 83 to 113 |
| Winning entry in 2000 | 121 | |
| Random mailing | 47.6 | |

## Findings

**1. A modern model lands where the winner did, not above it.** LightGBM finds 119 owners and logistic regression 117, against 121 for the winning entry. Twenty-six years of tooling do not move the result, because the limit is the data: 348 owners in training and 85 coarse, mostly postcode-level variables.

**2. The gaps between good models are inside the noise.** Resampling the 4,000 test customers, LightGBM beats logistic regression in only 70 % of resamples. Its 90 % interval (104 to 138) contains the winning score. Across 25 cross-validation folds, the same model ranges from 106 to 155 hits per 800 (standard deviation 14). A ranking decided by 2 to 4 policyholders says little about which method is better.

**3. One variable does most of the work.** Customers at car-policy contribution level 6 make up 40 % of the training base but 75 % of caravan owners (11.3 % ownership, 1.9 times the average). A rule that sorts on that variable, then on purchasing power, already finds 96 owners, four fifths of the winning score, with no model at all.

**4. Cross-validation flatters the simplest scorer.** The two-variable rule averages 116 hits per 800 in cross-validation but finds 96 on the official test: many customers share the same two values, and the order inside those ties decides who gets mailed. Fitted models rank more finely and their cross-validated means stay closer to their test results.

| Fold-to-fold spread | Where the signal is |
|---|---|
| ![CV spread](images/crvan_cv_spread.png) | ![Car policy lift](images/crvan_car_policy_lift.png) |

## Method

- **Data:** the three official files, with column names read from the UCI dictionary; shapes and owner counts (348 and 238) are checked on load.
- **Scorers:** a fixed two-variable rule; categorical naive Bayes; standardised logistic regression with strong L2 (C = 0.05); LightGBM with 7 leaves, 300 trees, learning rate 0.02, row and column subsampling.
- **Official test:** fit on the 5,822 training customers, rank the 4,000 test customers, count owners among the top 800.
- **Uncertainty:** 2,000 bootstrap resamples of the test customers (the same resamples for every scorer), hits counted in the top 20 % of each resample.
- **Cross-validation:** 5 times repeated stratified 5-fold on the training customers, precision in the top 20 % rescaled to an 800-of-4,000 mailing.

## Run

```powershell
.\run.ps1                       # downloads the UCI archive on first run, then writes artifacts/ and images/
python -m pytest -q             # 10 tests, including ELMAS compliance
```

The CoIL 2000 data may be used for non-commercial research and education only, so the raw files are downloaded at run time and not versioned.

Notebook: [`notebooks/crvan_caravan_challenge_study.ipynb`](notebooks/crvan_caravan_challenge_study.ipynb).

## Limits

- Only the published winning score is used as a reference; the other 2000 entries are not reproduced.
- The bootstrap treats the 4,000 test customers as a sample from the same population; it measures the noise of the test set, not of a different year or region.
- Hyperparameters were set once by hand and not tuned on the test set; a tuned search could gain a few owners, which by finding 2 would be indistinguishable from luck.

## Structure

```
src/core            configuration and contracts
src/ingestion       download, dictionary-based column names, shape checks
src/modeling        the four scorers and the hit counter
src/evaluation      official test, bootstrap, cross-validation, lift table
src/visualization   figures
```

Reference: P. van der Putten and M. van Someren, *A bias-variance analysis of a real world learning problem: the CoIL Challenge 2000*, Machine Learning 57, 2004.
