# Machine Failure Prediction (Predictive Maintenance)

預測性維護：用資料預測機器故障

**Can machines talk?** Can sensor readings and error logs warn us before a machine breaks? This is my class project for a Python visual recognition and machine learning course (December 2026).

## The story

I used to work as a technician on motors and machines. Customers kept asking the same thing: *"How long will this machine last? Can we fix it before it breaks?"* This project tries to answer that with data.

## Data

Microsoft's simulated **Azure Predictive Maintenance** dataset: 100 machines, hourly readings for all of 2015, five tables (telemetry, errors, failures, maintenance, machines). The data is synthetic, so it is cleaner than real factory data.

The dataset is **not included** in this repo. Download it yourself:

- Original source: [Azure/ai-predictivemaintenance](https://github.com/Azure/ai-predictivemaintenance) (Microsoft)
- Also available on [Kaggle](https://www.kaggle.com/search?q=azure+predictive+maintenance)

Put the five CSV files (`PdM_telemetry.csv`, `PdM_errors.csv`, `PdM_failures.csv`, `PdM_maint.csv`, `PdM_machines.csv`) in a folder named `azure_pdm` next to the script.

## Questions

1. **Main question:** how many hours until this machine fails? This turned out to be very hard.
2. **Easier question:** will this machine fail in the next 24 hours? Yes or no. This works well.

Changing the question changed the result more than changing the model did.

## Method

- **Clues (15 features):** 24-hour averages of voltage, rotation, pressure and vibration; counts of five error types in the last 24 hours; hours since each of four components was last replaced; machine model and age.
- **Time-based split:** train on January to August, test on September to December, because the model must predict the future from the past (no random shuffling).
- **Scoring:** failures are only about 2% of the data, so accuracy is misleading. I use **recall** (how many real failures were caught) and **precision** (how many alarms were real), plus the confusion matrix.

## Results (24-hour warning, test set of 293,500 hourly rows)

| Model | Missed failures | False alarms |
|---|---|---|
| Decision tree (gini, depth 10) | 95 | 98 |
| Decision tree (entropy) | 95 | 129 |
| Random forest | 139 | 34 |
| Logistic regression | 1,310 | 1,044 |
| Naive Bayes | 160 | 25,635 |

K-nearest neighbors was also tried, on a sample only, because my laptop (M1 Mac, 8 cores) could not run it on all the data, so its counts are not comparable.

- The best model, the decision tree, reaches **recall 0.983 and precision 0.983**, and its rules are readable. For example: an "error 5" in the last 24 hours plus high vibration almost always means failure within a day.
- **Error logs are the strongest warning, but they need the sensors.** Same tree, different clues: errors only gives recall 0.42, sensors only 0.07, both together 0.93.
- Machines with more **planned replacements** had fewer failures (correlation -0.73). This is only a correlation, from 100 synthetic machines.

## Limitations and next steps

- Synthetic data; "failure" is an engineering definition.
- The data has no sensor alarm limits, so only raw readings were tested. Next step: set alarm limits, check whether alarms come before failures, and maybe extend the warning from 24 hours to a week.
- Predict *which component* fails, and separate planned replacements from replacements after a breakdown.

## Files

| File | What it is |
|---|---|
| `machine_failure_prediction.py` | The full analysis, in 12 commented steps (comments in Traditional Chinese) |
| `machine_failure_prediction_presentation_zh.pptx` | Class presentation (slides in Traditional Chinese, speaker notes in Chinese and English) |
| `requirements.txt` | Python packages |

## Run it

```bash
pip install -r requirements.txt
python machine_failure_prediction.py
```

Set `RUN_SLOW = True` at the top of the script to also run the slower models (regression tree, random forest, K-nearest neighbors). It takes a few minutes.

## Author

Tamara 候旦妮, December 2026.
