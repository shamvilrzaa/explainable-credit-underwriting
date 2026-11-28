# Model card: Klarlend PD model

| | |
|---|---|
| Model version | `$version` |
| Software version | Klarlend $software_version |
| Generated | $generated |
| Data | $data_source |
| Decision policy | approve below $approve_below PD, decline above $decline_above PD, refer in between |
$data_note
## Intended use

Estimating the probability that a retail loan applicant will have payment difficulties, to support an underwriting decision. The model recommends approve, refer or decline; referred applications are decided by a human underwriter, and every decision can be reviewed and overridden in the console.

**Out of scope:** fully automated declines without the possibility of human review, pricing decisions, business lending, fraud detection, and use on populations that differ materially from the training data without revalidation.

## Data

| | |
|---|---|
| Applications | $n_applications |
| Default rate | $default_rate |
| Target | `TARGET = 1`: the client had payment difficulties (Home Credit definition) |
| Split | 70% train, 15% validation, 15% test, stratified by target |

Gender and age are excluded from the model inputs. They are kept only to audit outcomes for fairness.

## Model

LightGBM gradient boosting with monotonic constraints, compared against a logistic regression scorecard trained on the same features and split.

$features

## Performance (test set)

$performance

## Calibration (deployed model, test set)

$calibration

## Decisions on the test set

$outcomes

Most frequent primary reason for a decline:

$reasons

## Fairness

Thresholds: approval ratio of at least 0.80 against the best-treated group, at most 10 percentage points difference in approval rate among applicants who did not default, and a calibration gap of at most 2 percentage points per group.

$fairness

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
