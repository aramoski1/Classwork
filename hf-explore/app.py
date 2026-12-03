"""In-class Activity 12 - put the Hub model inside a Streamlit app.

Run with:  uv run streamlit run app.py
"""

import streamlit as st
from transformers import pipeline

MODEL_NAME = "facebook/bart-large-mnli"
DEFAULT_LABELS = "economy, politics, sports, technology"


@st.cache_resource
def load_classifier():
    # Loads once per server session instead of on every rerun.
    return pipeline("zero-shot-classification", model=MODEL_NAME)


st.title("Primer headline tagger")
st.caption(f"Zero-shot topic classification with `{MODEL_NAME}`, running locally")

headline = st.text_input("News headline")
labels_text = st.text_input("Topics (comma-separated)", value=DEFAULT_LABELS)

if st.button("Tag headline"):
    labels = [label.strip() for label in labels_text.split(",") if label.strip()]

    # Robustness checks (from Activity 11)
    if not headline.strip():
        st.warning("Please enter a headline first.")
        st.stop()
    if len(labels) < 2:
        st.warning("Please enter at least two topics, separated by commas.")
        st.stop()

    try:
        with st.spinner("Loading model and classifying..."):
            classifier = load_classifier()
            result = classifier(headline, candidate_labels=labels)
    except Exception as exc:
        st.error(f"The model couldn't classify that headline: {exc}")
        st.stop()

    top_label, top_score = result["labels"][0], result["scores"][0]
    st.success(f"Topic: **{top_label}** ({top_score:.0%} confidence)")

    st.subheader("All topics")
    for label, score in zip(result["labels"], result["scores"]):
        st.write(f"{label}: {score:.0%}")
        st.progress(float(score))
