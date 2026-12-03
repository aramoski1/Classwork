# hf-explore (In-class Activity 12)

Runs `facebook/bart-large-mnli` locally to tag news headlines by topic, then wraps it in a Streamlit app.

```bash
uv run main.py                 # pipeline() on three headlines
uv run streamlit run app.py    # the Streamlit app
```

The first run downloads about 1.6 GB of model weights into the Hugging Face cache.
