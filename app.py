import re
import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Movie Genre Classifier", page_icon="🎬")


# Must be identical to the cleaning function used in training
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@st.cache_resource
def load_artifacts():
    with open("genre_model.pkl", "rb") as f:
        return pickle.load(f)


art = load_artifacts()
model, tfidf, mlb = art["model"], art["tfidf"], art["mlb"]

st.title("🎬 Movie Genre Classifier")
st.write("Paste a movie plot summary and the model will predict its genres.")

plot = st.text_area(
    "Plot summary",
    height=180,
    placeholder="A group of astronauts travel through a wormhole in search of a new home for humanity...",
)

threshold = st.slider(
    "Confidence threshold",
    min_value=0.05, max_value=0.80, value=float(art.get("threshold", 0.3)), step=0.05,
    help="Genres with probability at or above this value are shown. Lower = more genres.",
)

if st.button("Predict genres"):
    if len(plot.split()) < 5:
        st.warning("Please enter a longer plot summary (at least a few words).")
    else:
        vec = tfidf.transform([clean_text(plot)])
        probs = model.predict_proba(vec)[0]

        results = pd.DataFrame({"Genre": mlb.classes_, "Probability": probs})
        results = results.sort_values("Probability", ascending=False)

        predicted = results[results["Probability"] >= threshold]

        if predicted.empty:
            st.info("No genre met the threshold. Try lowering the slider.")
        else:
            st.success("Predicted genres: " + ", ".join(predicted["Genre"]))

        st.subheader("Probability for every genre")
        st.bar_chart(results.set_index("Genre"))