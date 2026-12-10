import html
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Understanding or Keywords?", layout="wide")

MODEL_NAMES = ["ANN", "ANN_masked", "RNN", "LSTM", "GRU", "BiLSTM"]
EXAMPLES = [
    "the movie was not bad",
    "the movie was not good",
    "the acting was great but the story was terrible",
    "the plot was boring but the ending was wonderful",
    "the plot was good",
    "the movie was extremely good",
]


@st.cache_resource
def load_everything():
    with open("config.json") as f:
        cfg = json.load(f)
    with open("word_index.json") as f:
        word_index = json.load(f)
    # Load only the model files that exist, so the app still runs if one is missing
    models = {
        n: tf.keras.models.load_model(f"models/{n}.keras", compile=False)
        for n in MODEL_NAMES
        if os.path.exists(f"models/{n}.keras")
    }
    return cfg, word_index, models


cfg, word_index, models = load_everything()
MODEL_NAMES = [n for n in MODEL_NAMES if n in models]


def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def encode(words):
    """Same encoding as keras imdb: start token 1, unknown token 2, index offset 3."""
    ids = [1]
    for w in words:
        i = word_index.get(w)
        ids.append(i + 3 if i is not None and i + 3 < cfg["num_words"] else 2)
    return ids


def pad(seqs):
    maxlen = cfg["maxlen"]
    out = np.zeros((len(seqs), maxlen), dtype="int32")
    for r, s in enumerate(seqs):
        s = s[-maxlen:] if cfg["truncating"] == "pre" else s[:maxlen]
        if cfg["padding"] == "pre":
            out[r, maxlen - len(s):] = s
        else:
            out[r, : len(s)] = s
    return out


def probs(model, word_lists):
    x = pad([encode(w) for w in word_lists])
    return np.asarray(model.predict(x, verbose=0)).reshape(-1)


def occlusion(model, words):
    """Importance of each word = drop in positive probability when it is removed."""
    base = probs(model, [words])[0]
    variants = [words[:i] + words[i + 1:] for i in range(len(words))]
    return base, base - probs(model, variants)


def highlight_html(words, scores):
    m = max(float(np.abs(scores).max()), 1e-6)
    parts = []
    for w, s in zip(words, scores):
        a = min(abs(float(s)) / m, 1.0) * 0.75
        color = f"rgba(46,160,67,{a:.2f})" if s > 0 else f"rgba(220,53,69,{a:.2f})"
        parts.append(
            f"<span style='background:{color};padding:2px 6px;margin:2px;"
            f"border-radius:4px;display:inline-block'>{html.escape(w)}</span>"
        )
    return "".join(parts)


st.title("Do sentiment models understand, or just match keywords?")
st.caption(
    "ANN, RNN, LSTM, GRU and BiLSTM trained on IMDB movie reviews (English). "
    "Type a short sentence and see how each model reads it. Course project, Machine Learning 2."
)

choice = st.selectbox("Pick an example or choose 'my own' and type below", ["(my own)"] + EXAMPLES)
default = "the movie was not bad" if choice == "(my own)" else choice
text = st.text_input("Sentence (English)", value=default)

words = tokenize(text)[:40]
if not words:
    st.info("Type a sentence to start.")
    st.stop()

# 1) Prediction per model
st.subheader("1. What does each model predict?")
cols = st.columns(len(MODEL_NAMES))
base_probs = {}
for col, name in zip(cols, MODEL_NAMES):
    p = float(probs(models[name], [words])[0])
    base_probs[name] = p
    label = "Positive" if p >= 0.5 else "Negative"
    col.metric(name, label, f"{p * 100:.1f}% positive", delta_color="off")

# 2) Word highlight
st.subheader("2. Which words pushed the decision?")
st.caption(
    "Green = the word pushes toward positive, red = toward negative (occlusion: remove the word and "
    "see how the probability changes). This is an approximation of the model's behavior."
)
for name in MODEL_NAMES:
    _, scores = occlusion(models[name], words)
    st.markdown(f"**{name}**")
    st.markdown(highlight_html(words, scores), unsafe_allow_html=True)

# 3) Word-by-word trace
st.subheader("3. How does confidence change word by word?")
fig, ax = plt.subplots(figsize=(9, 3.6))
n = len(words)
for name in MODEL_NAMES:
    trace = probs(models[name], [words[: i + 1] for i in range(n)])
    ax.plot(range(1, n + 1), trace, marker="o", label=name)
ax.axhline(0.5, ls="--", color="gray")
ax.set_xticks(range(1, n + 1))
ax.set_xticklabels(words, rotation=45, ha="right")
ax.set_ylim(0, 1)
ax.set_ylabel("P(positive)")
ax.legend(ncol=5, fontsize=8)
st.pyplot(fig)

st.markdown(
    "**Note:** `ANN` is the first model, trained without masking padding, so it is unreliable on short "
    "sentences. `ANN_masked` is the fixed version. See the README for the full analysis. "
    "Models trained on movie reviews only; results on other domains may differ."
)
