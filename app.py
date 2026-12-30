import joblib
import pandas as pd
import shap
import streamlit as st

from src.features import FEATURES, make_features
from src.modeling import business_cost

st.set_page_config(page_title="Fraud Detection", page_icon="💳", layout="wide")


@st.cache_resource
def load_model():
    bundle = joblib.load("model.joblib")
    return bundle["model"], bundle["threshold"], shap.TreeExplainer(bundle["model"])


model, default_threshold, explainer = load_model()
st.title("💳 Fraud Detection Dashboard")

file = st.file_uploader("Transactions CSV (Time, V1..V28, Amount)", type="csv")
df = pd.read_csv(file if file else "data/sample.csv")
if not file:
    st.info("Demo sample: test-period frauds plus 1,000 normal transactions. "
            "Fraud is over-represented, so precision here is not the real-world figure.")

missing = {"Time", "Amount", *[f"V{i}" for i in range(1, 29)]} - set(df.columns)
if missing:
    st.error(f"Missing columns: {', '.join(sorted(missing))}")
    st.stop()

threshold = st.sidebar.slider("Alert threshold", 0.001, 0.999, float(default_threshold), 0.001, format="%.3f")
review_cost = st.sidebar.number_input("Cost of reviewing one alert", 0.0, 100.0, 5.0)

X = make_features(df)
df["score"] = model.predict_proba(X)[:, 1]
alerts = df[df.score >= threshold].sort_values("score", ascending=False)

cols = st.columns(4)
cols[0].metric("Transactions", f"{len(df):,}")
cols[1].metric("Alerts", f"{len(alerts):,}")
cols[2].metric("Amount flagged", f"{alerts.Amount.sum():,.0f}")
if "Class" in df:
    cost = business_cost(df.Class.to_numpy(), df.score.to_numpy(), df.Amount.to_numpy(), threshold, review_cost)
    cols[3].metric("Estimated cost", f"{cost:,.0f}")

st.subheader("Alerts, highest risk first")
if alerts.empty:
    st.write("No transactions above the threshold.")
    st.stop()
st.dataframe(alerts[[c for c in ["Time", "Amount", "score", "Class"] if c in alerts]])

row = st.selectbox("Explain transaction (row number)", alerts.index)
impact = pd.Series(explainer.shap_values(X.loc[[row]])[0], index=FEATURES)
st.subheader("Top reasons (SHAP, positive pushes towards fraud)")
st.bar_chart(impact.loc[impact.abs().nlargest(8).index])
