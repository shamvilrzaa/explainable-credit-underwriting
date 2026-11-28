# Klarlend

[![CI](https://github.com/shamvilrzaa/explainable-credit-underwriting/actions/workflows/ci.yml/badge.svg)](https://github.com/shamvilrzaa/explainable-credit-underwriting/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Explainable credit underwriting built for the EU AI Act.** Every application gets a probability of default, a score and the reasons behind it. Uncertain cases go to a human underwriter, and every override and policy change is logged.

![Klarlend review console](docs/images/console.png)

## Highlights

- **Credit risk model** with monotonic constraints: LightGBM that can never learn that more debt lowers risk, benchmarked against a logistic scorecard
- **Reasons for every adverse decision**, from SHAP values, phrased so an applicant can understand them
- **Fairness audit** by gender and age with the four-fifths rule, equal opportunity and per-group calibration, which flags a real age disparity on the Home Credit data
- **Review console** for underwriters and risk managers: referral queue, counter-offers, batch scoring, policy simulation, light and dark mode
- **REST API** for loan origination systems, with strict validation and the model version in every response
- **Governance built in**: generated [model card](docs/MODEL_CARD.md), [EU AI Act mapping](docs/AI_ACT.md), audit trail for decisions and policy changes
- **Engineering**: 90+ tests, CI on Python 3.11 and 3.12, Docker image tested in CI, Docker Compose for the full stack

## Quickstart

```bash
make up
```

Starts the API on http://localhost:8000/docs and the console on http://localhost:8501 with Docker Compose.

Without Docker:

```bash
python -m venv .venv && source .venv/bin/activate
make install
make report      # train, evaluate, explain, audit, write model card
make dashboard   # console on http://localhost:8501
make serve       # API on http://localhost:8000/docs
```

Without the Kaggle data, everything runs on synthetic applications with the same schema. For real results, download `application_train.csv` from [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk/data) into `data/raw/`. Raw data is git-ignored.

## How it works

```mermaid
flowchart LR
    A[Loan application<br/>JSON] --> B[FastAPI<br/>validation]
    B --> C[FeatureBuilder<br/>affordability ratios]
    C --> D[LightGBM<br/>monotonic constraints]
    D --> E[Decision policy<br/>approve / refer / decline]
    D --> F[SHAP explainer<br/>reason codes]
    E --> G[Response<br/>PD, score, outcome, reasons]
    F --> G
    H[(Training data)] --> I[Training and<br/>evaluation]
    I --> D
    I --> J[Fairness audit]
```

Gender and age are never model inputs. They are used only to audit outcomes.

## Results

Test set of 46,127 applications from the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk/data) data (307,507 applications, 8.1% default rate). Full details in the [model card](docs/MODEL_CARD.md).

| Model | Gini | AUC | KS | Brier |
|---|---|---|---|---|
| Logistic scorecard | 0.456 | 0.728 | 0.349 | 0.0695 |
| LightGBM, monotonic | 0.473 | 0.736 | 0.357 | 0.0689 |

<p float="left">
  <img src="docs/images/roc.png" width="45%" />
  <img src="docs/images/calibration.png" width="45%" />
</p>

- **Gradient boosting adds 1.7 Gini points over the scorecard.** With only nine features the gain is modest, so explainability and the monotonic constraints, not accuracy, are the main reason to deploy it.
- **Calibration is close in every risk decile**: predicted and observed default rates differ by at most 0.8 percentage points, from 1.6% in the lowest decile to 25% in the highest.
- **External bureau scores carry 75% of the model's gain.** The model depends heavily on bureau data, which is typical for retail credit and a key dependency to monitor.
- **The default policy refers 41% of applications to an underwriter**, which would be too many for most operations teams. The policy page in the console is built for exactly this trade-off between manual workload and losses.

## Explainable decisions

| Outcome | Default policy |
|---|---|
| Approve | PD below 5% |
| Refer to an underwriter | PD between 5% and 15% |
| Decline | PD above 15% |

Every referred or declined application gets up to four reasons. Only features with a clear risk direction can become a reason, so each one is a statement the applicant can act on. Example response:

```json
{
  "applicant_id": 113604,
  "probability_of_default": 0.1904,
  "score": 529,
  "outcome": "decline",
  "reasons": [
    {"feature": "annuity_to_income", "label": "Loan repayments are high relative to income", "value": 0.3254, "contribution": 1.0211},
    {"feature": "ext_source_mean", "label": "Weak external credit bureau scores", "value": 0.3397, "contribution": 0.4897},
    {"feature": "debt_to_income", "label": "Requested credit is high relative to income", "value": 7.3017, "contribution": 0.2966}
  ]
}
```

<p float="left">
  <img src="docs/images/shap_importance.png" width="45%" />
  <img src="docs/images/shap_declined_example.png" width="45%" />
</p>

## Fairness

| Check | Threshold |
|---|---|
| Approval ratio against the best-treated group (four-fifths rule) | ≥ 0.80 |
| Approval-rate gap among applicants who did not default | ≤ 10 pp |
| Calibration gap per group | ≤ 2 pp |

![Fairness audit](docs/images/fairness.png)

| Group | Default rate | Predicted PD | Approval rate | Approval ratio |
|---|---|---|---|---|
| Female | 7.0% | 7.6% | 47.8% | 1.00 |
| Male | 10.3% | 9.0% | 40.1% | 0.84 |
| Under 30 | 11.4% | 12.3% | 19.6% | **0.35** |
| 30 to 44 | 8.8% | 8.3% | 42.2% | **0.75** |
| 45 to 59 | 6.8% | 6.6% | 55.7% | 0.99 |
| 60 and over | 5.2% | 6.4% | 56.5% | 1.00 |

**Gender** passes all checks. Men have a higher observed default rate and a lower approval rate, but the approval ratio of 0.84 stays above the four-fifths threshold and the model is calibrated for both groups.

**Age fails the audit.** Applicants under 30 are approved at 35% of the rate of the best-treated group, and creditworthy applicants under 30 are approved 37 percentage points less often. The model is not biased in the narrow sense: within each age band, predicted and observed default rates are within 1.2 percentage points. Younger applicants genuinely default more often, and with a fixed 5% approval threshold that difference turns into a large gap in approvals. Employment length and bureau scores act as proxies for age, so removing age from the inputs does not prevent this.

In production this finding would go to model risk management. Options include a separate review path for young applicants with thin credit files, additional data such as account transaction history, or documenting why the difference is justified by risk. Age-based differences in credit decisions can be acceptable when they rest on relevant risk data and are proportionate, but they need to be justified and documented, not just observed.

## Review console

| Page | Purpose |
|---|---|
| Queue | Referred applications, highest risk first, with the main risk factor and override statistics |
| Review | Recommendation, PD, score, reasons, the largest loan that would be approved, and the underwriter's final decision |
| Batch scoring | Upload a CSV, download decisions with reasons; invalid rows are reported per field |
| Policy | Simulate thresholds and their effect on approvals and losses; apply a new live policy with approver and reason |
| Monitoring | Gini, KS, calibration, monotonic constraints and the fairness audit |
| Settings | Live policy, change history and model details |

Every underwriter decision is logged with the model version, the recommendation, the final decision, the reviewer and the rationale. The API and the console use the same live policy.

## Scoring API

```bash
make serve
```

Interactive documentation is available at http://localhost:8000/docs.

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness check |
| `GET /v1/model` | Model version (hash of the model file), policy thresholds and features |
| `POST /v1/decisions` | Decision for one application |
| `POST /v1/decisions/batch` | Decisions for up to 1,000 applications |

```bash
curl -X POST localhost:8000/v1/decisions -H "Content-Type: application/json" -d '{
  "applicant_id": 1001, "income_total": 54000, "credit_amount": 270000,
  "annuity": 18500, "goods_price": 250000, "employment_years": 3.5,
  "children": 1, "ext_source_2": 0.42, "ext_source_3": 0.35
}'
```

The API does not accept gender or age: unknown fields are rejected, so protected attributes cannot reach the model by accident. Every response carries the model version, which makes each decision traceable to the exact model that produced it.

### Docker

```bash
make up      # API and console with a shared data volume
make down
```

One multi-stage image serves both the API and the console. It runs as a non-root user, has health checks, and keeps the model in the image and mutable data (policy, review log) in a volume. CI builds the image on every push and sends a test request to the running container.

## Documentation

| Document | Content |
|---|---|
| [Model card](docs/MODEL_CARD.md) | Intended use, data, performance, calibration, fairness, limitations and monitoring; generated from the evaluation artifacts by `make report` |
| [EU AI Act mapping](docs/AI_ACT.md) | Articles 9 to 15, deployer obligations and GDPR, mapped to the implementation, with what is still open before production |

## Project structure

```
src/credit_underwriting/
├── data/            schema, Home Credit loader, synthetic generator
├── features.py      affordability ratios as a scikit-learn transformer
├── models/          logistic scorecard and monotonic LightGBM
├── metrics.py       Gini, KS, Brier, calibration
├── explain.py       SHAP reason codes
├── decision.py      approve / refer / decline policy
├── fairness.py      group metrics and audit thresholds
├── counterfactual.py, portfolio.py, batch.py, audit.py, policy_store.py
├── api/             FastAPI service
└── model_card.py    model card generator
dashboard/           Klarlend console (Streamlit)
tests/               unit, integration and UI tests
docs/                model card, AI Act mapping, charts
```

## Development

| Command | Purpose |
|---|---|
| `make test` | Run the test suite with coverage |
| `make lint` | Ruff linting and formatting check |
| `make report` | Train, compare, explain, audit and write the model card |
| `make up` / `make down` | Start or stop the API and console with Docker Compose |

## Limitations

The Home Credit data comes from a lender outside Germany, so the model would need revalidation on local data before use on German applicants. Performance is measured on a random split rather than on a later time period, and the fairness audit covers gender and age only. See the [model card](docs/MODEL_CARD.md) for the full list.

## Kurzfassung (Deutsch)

Klarlend ist ein erklärbares Kreditscoring-System nach den Anforderungen des EU AI Act. Jeder Antrag erhält eine Ausfallwahrscheinlichkeit, einen Score und nachvollziehbare Gründe. Unsichere Fälle gehen an Kreditsachbearbeiter, jede Abweichung vom Modell und jede Änderung der Entscheidungsregeln wird protokolliert. Geschlecht und Alter fließen nicht ins Modell ein und dienen nur der Fairness-Prüfung. Dazu gehören eine Scoring-API, eine Prüfoberfläche, eine automatisch erzeugte Model Card und eine Zuordnung zu den Anforderungen des AI Act.
