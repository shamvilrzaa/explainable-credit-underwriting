# Model card: Klarlend PD model

| | |
|---|---|
| Model version | `24b9570cf426` |
| Software version | Klarlend 0.2.0 |
| Generated | 2026-11-28 |
| Data | Home Credit Default Risk (Kaggle) |
| Decision policy | approve below 5.0% PD, decline above 15.0% PD, refer in between |

## Intended use

Estimating the probability that a retail loan applicant will have payment difficulties, to support an underwriting decision. The model recommends approve, refer or decline; referred applications are decided by a human underwriter, and every decision can be reviewed and overridden in the console.

**Out of scope:** fully automated declines without the possibility of human review, pricing decisions, business lending, fraud detection, and use on populations that differ materially from the training data without revalidation.

## Data

| | |
|---|---|
| Applications | 307,507 |
| Default rate | 8.1% |
| Target | `TARGET = 1`: the client had payment difficulties (Home Credit definition) |
| Split | 70% train, 15% validation, 15% test, stratified by target |

Gender and age are excluded from the model inputs. They are kept only to audit outcomes for fairness.

## Model

LightGBM gradient boosting with monotonic constraints, compared against a logistic regression scorecard trained on the same features and split.

| Feature | Column | Constraint | Share of gain |
|---|---|---|---|
| Credit / income | `debt_to_income` | risk increases | 0.6% |
| Repayment / income | `annuity_to_income` | risk increases | 3.3% |
| Credit / goods price | `credit_to_goods` | risk increases | 7.6% |
| Years employed | `employment_years` | risk decreases | 3.1% |
| Bureau score (mean) | `ext_source_mean` | risk decreases | 62.5% |
| Bureau score (lowest) | `ext_source_min` | risk decreases | 12.1% |
| Income | `income_log` | unconstrained | 2.9% |
| Loan amount | `credit_log` | unconstrained | 7.2% |
| Children | `cnt_children` | unconstrained | 0.7% |

## Performance (test set)

| Model | Gini | AUC | KS | Brier |
|---|---|---|---|---|
| Logistic scorecard | 0.456 | 0.728 | 0.349 | 0.0695 |
| LightGBM, monotonic (deployed) | 0.473 | 0.736 | 0.357 | 0.0689 |

## Calibration (deployed model, test set)

| Risk decile | Predicted PD | Observed default rate | Applications |
|---|---|---|---|
| 1 | 1.6% | 1.7% | 4613 |
| 2 | 2.5% | 2.4% | 4613 |
| 3 | 3.3% | 2.9% | 4612 |
| 4 | 4.1% | 4.4% | 4613 |
| 5 | 5.0% | 5.7% | 4613 |
| 6 | 6.2% | 6.0% | 4612 |
| 7 | 7.9% | 7.1% | 4613 |
| 8 | 10.4% | 10.5% | 4612 |
| 9 | 14.4% | 14.8% | 4613 |
| 10 | 25.1% | 25.2% | 4613 |

## Decisions on the test set

| Outcome | Applications | Share |
|---|---|---|
| Approve | 20,843 | 45.2% |
| Refer | 18,951 | 41.1% |
| Decline | 6,333 | 13.7% |

Most frequent primary reason for a decline:

| Reason | Declines |
|---|---|
| Weak external credit bureau scores | 6,135 |
| Loan amount exceeds the value of the financed goods | 172 |
| Loan repayments are high relative to income | 25 |
| At least one weak external credit bureau score | 1 |

## Fairness

Thresholds: approval ratio of at least 0.80 against the best-treated group, at most 10 percentage points difference in approval rate among applicants who did not default, and a calibration gap of at most 2 percentage points per group.

**Gender**

| Group | n | Default rate | Predicted PD | Approval rate | Approval ratio |
|---|---|---|---|---|---|
| female | 30,479 | 7.0% | 7.6% | 47.8% | 1.00 |
| male | 15,648 | 10.3% | 9.0% | 40.1% | 0.84 |

- No issues above the audit thresholds.

**Age band**

| Group | n | Default rate | Predicted PD | Approval rate | Approval ratio |
|---|---|---|---|---|---|
| <30 | 6,650 | 11.4% | 12.3% | 19.6% | 0.35 |
| 30-44 | 18,521 | 8.8% | 8.3% | 42.2% | 0.75 |
| 45-59 | 15,589 | 6.8% | 6.6% | 55.7% | 0.99 |
| 60+ | 5,367 | 5.2% | 6.4% | 56.5% | 1.00 |

- <30: approval rate is 35% of the best-treated group
- <30: creditworthy applicants approved 36.7% less often than in the best-treated group
- 30-44: approval rate is 75% of the best-treated group
- 30-44: creditworthy applicants approved 13.0% less often than in the best-treated group

## Explainability

Every referred or declined application receives up to four reasons derived from SHAP values of the deployed model. Only features with a defined risk direction can become a reason. SHAP contributions add up exactly to the model output, which is verified in the test suite.

## Human oversight and record-keeping

- Applications in the referral band are decided by an underwriter in the review console.
- Every underwriter decision is logged with the model version, the model's recommendation, the final decision, the reviewer and the rationale.
- Changes to the decision policy require an approver and a reason, and are logged with a timestamp.
- Every API response includes the model version.

## Limitations

- Home Credit data comes from a consumer lender outside Germany. Before use on German applicants the model would need to be revalidated on local data, including SCHUFA-type bureau information.
- The external bureau scores (`EXT_SOURCE_*`) are anonymised in the source data and cannot be interpreted directly.
- The fairness audit covers gender and age only. Other protected characteristics are not available in the data.
- The counter-offer ("largest loan that would be approved") changes the loan amount only and assumes the same term.
- Performance is measured on a random hold-out split, not on a later time period, so it does not show how the model behaves under economic change.

## Monitoring

Recommended in production: monthly population stability of scores and features, observed versus predicted default rates by score band once outcomes are known, override rate and override reasons from the review log, and repeating the fairness audit on each new cohort.
