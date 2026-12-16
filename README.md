# Road accidents in Great Britain, 2007–2010

Two questions, answered with 660,679 police-recorded road accidents:

1. **Severity.** Given the conditions of an accident, how likely is it to be slight, serious or fatal?
2. **Forecast.** How many accidents will there be on each of the next 7 days?

**Full analysis:** [`code/notebook.ipynb`](code/notebook.ipynb) · **Live app:** [gb-road-accidents on Streamlit](https://gb-road-accidents-cv8qkd22akjhzcycjfwwba.streamlit.app) (source: [`app.py`](app.py))

## Results

All numbers are for **2010**, a year the models never saw during training or tuning (train 2007–08, tune 2009).

**Severity.** The conditions carry only a weak signal, and every model hits the same ceiling.

| Model | Macro-F1 | Fatal accidents caught | Fatal PR-AUC |
|---|---|---|---|
| Baseline: always the class shares | 0.308 | 0% | 0.011 |
| Logistic regression | 0.385 | 11.5% | 0.031 |
| **XGBoost** (used by the app) | **0.389** | **17.3%** | **0.033** |
| Neural net with entity embeddings | 0.387 | 15.5% | 0.031 |

![Fatal PR-AUC by model](figures/severity_models.png)

- **How good is that?** The best model ranks fatal accidents about 3× better than chance. Light, weather, road and place say little about how bad a crash will be. What decides that (speed, seat belts, who was hit) is not in the data.
- **The neural net did not beat well-regularised trees.** That is the usual result on tabular data. It was tested rather than assumed.
- **Tuning mattered more than model choice.** The first XGBoost run overfit after 27 trees and lost to logistic regression. Letting each split separate one of the 422 districts from the rest, instead of dividing them into two groups, made it the best model.

**Forecast.** The LSTM wins narrowly; the biggest errors are events no model can see.

| Model | Average error (accidents per day) |
|---|---|
| Same weekday last week | 54.7 |
| Holt-Winters (weekly seasonality) | 44.1 |
| **LSTM** (average of 5 seeds) | **42.6** |

![2010 forecasts](figures/forecast_2010.png)

- **About 20% better than the naive forecast**, and the LSTM about 3% better than Holt-Winters. All 5 LSTM seeds score between 42.4 and 42.9.
- **Holt-Winters is still better for tomorrow.** The LSTM's advantage grows from day 2 to day 7.
- **The largest misses are snow and Christmas.** A weather feed and a holiday calendar would help more than a bigger network.

## The data had to be fixed first

Profiling the raw file found three problems that would have quietly broken the analysis. [`code/clean.py`](code/clean.py) fixes them, with a check that runs every time:

- **The dates had been moved forward 12 years** (2007–2010 relabelled as 2019–2022). Every accident ID starts with its real year, which gave it away. Because the shift also changes weekdays, the busiest day looked like Saturday instead of Friday.
- **A spreadsheet had turned 36% of the IDs into `2.01E+12`.** They are blanked, and a real row key is added.
- **10,000 rows dated 2023–2025 look generated:** about 2% of a normal year's volume, spread evenly over weekdays and months, with a different ID format. They are excluded.

![Weekday counts before and after the fix](figures/weekday_fix.png)

## Method in brief

- **Split by time, never at random.** The fatal share falls every year (1.49% in 2007, 1.07% in 2010), so a random split would leak the future.
- **No class weighting in training.** Models are trained on plain log-loss so their probabilities stay honest for the app. The 85 / 13 / 1.3 imbalance is handled when turning probabilities into labels, with per-class weights tuned on 2009.
- **Number of casualties is excluded.** It is a result of the crash and would leak the answer.
- **LSTM inputs are scaled per window.** Accidents fell from about 500 a day (2007) to under 400 (2010), and a model trained on raw counts would keep forecasting too high.

## Repository

```
code/clean.py          fixes the raw data (run once, or let the notebook do it)
code/notebook.ipynb    the analysis: both questions, all models, the figures, and the export for the app
app.py                 Streamlit app: severity what-if, forecast chart, data story
artifacts/             what the app reads: the XGBoost model, category lists, results, forecasts
figures/               the charts above
tests/test_app.py      checks the app gives exactly the notebook's predictions
```

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-train.txt
# download the dataset from Kaggle (link below) and unzip it into archive/, giving archive/accident_data.csv
jupyter nbconvert --to notebook --execute --inplace code/notebook.ipynb   # about a minute
python -m unittest discover -s tests
streamlit run app.py
```

The app alone needs only `requirements.txt` (no PyTorch).

## Limits

These are associations, not causes. The data has no traffic volumes, so a condition can look risky just because of where and when it occurs. `Vehicle_Type` describes one vehicle per accident, even when several were involved. There is one test year, and the data is from 2007–2010.

**Data:** [Accident Analysis Dataset](https://www.kaggle.com/datasets/deeplumiere/accident-analysis-dataset) on Kaggle, uploaded by deeplumiere. It is not included in this repository; see the Kaggle page for its license.
