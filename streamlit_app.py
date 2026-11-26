import joblib
import streamlit as st

from text_utils import clean_text

st.set_page_config(page_title="SMS Spam Detector", page_icon="📱")


@st.cache_resource
def load_files():
    model = joblib.load("spam_model.joblib")
    tfidf = joblib.load("tfidf.joblib")
    return model, tfidf


model, tfidf = load_files()

st.title("📱 SMS Spam Detector")
st.write("Paste a text message and click the button to check whether it is spam.")

message = st.text_area(
    "Message",
    height=150,
    placeholder="Example: WINNER!! You have won a prize. Call now to claim your free gift",
)

if st.button("Check message"):
    if not message.strip():
        st.warning("Please paste a message first.")
    else:
        vec = tfidf.transform([clean_text(message)])
        score = model.predict_proba(vec)[0][1]

        if score >= 0.5:
            st.error("🚫 Spam")
        else:
            st.success("✅ Not spam")
        st.metric("Spam score", f"{score:.0%}")
        st.caption(
            "The model reads words, not meaning, so it can be wrong. Real "
            "messages that use words like 'free' or 'call' may be flagged, "
            "and spam written in an unusual way may slip through. The score "
            "is a spam score, not an exact probability, because the model "
            "was tuned to catch as much spam as possible."
        )