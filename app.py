"""Road accidents in Great Britain, 2007-2010: severity what-if and 7-day forecast.

Reads only artifacts/, which code/notebook.ipynb writes. Run: streamlit run app.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import xgboost as xgb

ROOT = Path(__file__).parent
ART = ROOT / "artifacts"
LABELS = {"Light_Conditions": "Light", "Road_Surface_Conditions": "Road surface", "Road_Type": "Road type",
          "Urban_or_Rural_Area": "Area", "Weather_Conditions": "Weather", "Vehicle_Type": "Vehicle",
          "District Area": "District", "Vehicles": "Vehicles involved", "Month": "Month", "Weekday": "Day of week"}


def load_severity():
    meta = json.loads((ART / "severity.json").read_text())
    model = xgb.Booster()  # not XGBClassifier, which would pull in scikit-learn
    model.load_model(ART / "severity_xgb.ubj")
    return meta, model


def predict(meta, model, rows):
    """rows: a list of {feature: value}. Must encode exactly as the notebook does (tests/test_app.py checks)."""
    frame = pd.DataFrame(rows)
    X = pd.DataFrame({f: pd.Categorical(frame[f], categories=meta["categories"][f]) for f in meta["features"]})
    return model.predict(xgb.DMatrix(X, enable_categorical=True))


def load_forecast():
    fc = pd.read_csv(ART / "forecast_2010.csv", parse_dates=["date"])
    mae = pd.DataFrame(json.loads((ART / "forecast.json").read_text())["mae"])
    return fc, mae


def severity_tab(meta, model):
    st.write("Pick the conditions of an accident. The model estimates how likely it is to be slight, serious or "
             "fatal, compared with the average accident in 2010.")
    cols = st.columns(3)
    choice = {}
    for i, f in enumerate(meta["features"]):
        options = meta["categories"][f]
        choice[f] = cols[i % 3].selectbox(LABELS[f], options, index=options.index(meta["defaults"][f]))

    proba = predict(meta, model, [choice])[0]
    for col, cls, p, avg in zip(st.columns(3), meta["classes"], proba, meta["mean_proba"]):
        col.metric(cls, f"{p:.1%}", f"{p / avg:.1f}× the average accident", delta_color="off")

    st.caption("These are associations in police records, not causes. The data has no traffic volumes, so a "
               "condition can look risky simply because of where and when it occurs.")
    st.subheader("How the models compare on 2010")
    table = pd.DataFrame(meta["results"]).set_index("model")
    st.dataframe(table[["macro_f1", "recall_slight", "recall_serious", "recall_fatal", "fatal_pr_auc", "test_log_loss"]]
                 .rename(columns={"macro_f1": "Macro-F1", "recall_slight": "Recall slight",
                                  "recall_serious": "Recall serious", "recall_fatal": "Recall fatal",
                                  "fatal_pr_auc": "Fatal PR-AUC", "test_log_loss": "Log-loss"}))
    st.caption(f"This app uses {meta['app_model']}, the model with the best log-loss on 2009 (validation). "
               "Random guessing scores a fatal PR-AUC of about 0.011.")


def forecast_tab(fc, mae):
    st.write("Each week of 2010, every model forecasts the next 7 days from the previous 28. "
             "The line strings those weekly forecasts together.")
    models = [c for c in fc.columns if c not in ("date", "actual")]
    picked = st.multiselect("Models", models, default=["LSTM", "Holt-Winters"])
    fig = px.line(fc, x="date", y=["actual", *picked], labels={"value": "Accidents per day", "date": "",
                                                              "variable": ""})
    fig.update_traces(selector={"name": "actual"}, line_color="#999", line_width=2)
    st.plotly_chart(fig, width="stretch")
    st.subheader("Average error (accidents per day)")
    st.dataframe(mae.round(1))


def about_tab():
    st.markdown("""
**Data.** 660,679 road accidents recorded by police in Great Britain, 2007–2010: severity, date, place,
light, weather, road and vehicle. The data has no time of day, no speed limit and no traffic volume.

**What had to be fixed first.**
- The file's dates had been moved forward 12 years (to 2019–2022). Every accident ID starts with the real year,
  which gave the shift away. Left uncorrected, it puts the busiest weekday on Saturday instead of Friday.
- A spreadsheet had turned 36% of the IDs into `2.01E+12`.
- 10,000 extra rows dated 2023–2025 look generated and are left out.
""")
    st.image(str(ROOT / "figures" / "weekday_fix.png"))
    st.markdown("Code and full analysis: `code/notebook.ipynb` in the repository.")


def main():
    st.set_page_config(page_title="GB road accidents 2007–2010", layout="wide")
    st.title("Road accidents in Great Britain, 2007–2010")
    meta, model = st.cache_resource(load_severity)()
    fc, mae = st.cache_data(load_forecast)()
    tabs = st.tabs(["Severity what-if", "7-day forecast", "About the data"])
    with tabs[0]:
        severity_tab(meta, model)
    with tabs[1]:
        forecast_tab(fc, mae)
    with tabs[2]:
        about_tab()


if __name__ == "__main__":  # streamlit runs this file as __main__; tests import it without the UI
    main()
