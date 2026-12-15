import pandas as pd
import streamlit as st
from evaluate import ROOT, evaluate, summarize

st.set_page_config(page_title="Multilingual LLM Evaluation", layout="wide")
st.title("Multilingual LLM Evaluation")
st.caption("Independent portfolio demo • synthetic sample responses • lexical metrics only")
upload = st.file_uploader("Upload evaluation CSV (optional)", type="csv")
try:
    raw = pd.read_csv(upload if upload else ROOT / "data/evaluation.csv", dtype=str, keep_default_na=False)
    scored, issues = evaluate(raw)
except (ValueError, pd.errors.ParserError) as exc:
    st.error(str(exc))
    st.stop()
a,b,c = st.columns(3)
a.metric("Input records", len(raw))
b.metric("Valid records", len(scored))
c.metric("Flagged records", int(issues.any(axis=1).sum()))
st.subheader("Data quality checks")
st.dataframe(issues.sum().rename("Flagged rows").to_frame())
if scored.empty:
    st.warning("No valid records to score.")
    st.stop()
languages = st.multiselect("Languages", sorted(scored.language.unique()), default=sorted(scored.language.unique()))
view = scored[scored.language.isin(languages)]
if view.empty:
    st.info("Select at least one language.")
    st.stop()
a,b = st.columns(2)
a.metric("Exact-match accuracy", f"{view.exact_match.mean():.1%}")
b.metric("Mean token F1", f"{view.token_f1.mean():.3f}")
st.subheader("Language comparison")
st.bar_chart(summarize(view).set_index("language")[["accuracy","mean_f1"]])
st.subheader("Task category comparison")
st.dataframe(summarize(view, "category"))
st.subheader("Response review")
st.dataframe(view, hide_index=True)
st.download_button("Export scored CSV", view.to_csv(index=False), "evaluation_results.csv", "text/csv")
