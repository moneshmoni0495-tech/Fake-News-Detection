import streamlit as st
import joblib

# Load model
model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Page
st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>
.big-title{
    text-align:center;
    color:#1E3A8A;
    font-size:48px;
    font-weight:bold;
}
.subtitle{
    text-align:center;
    color:#6B7280;
    font-size:18px;
}
.result-box{
    padding:20px;
    border-radius:15px;
    text-align:center;
    font-size:24px;
    font-weight:bold;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    "<div class='big-title'>📰 Fake News Detection System</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>Detect whether a news article or headline is Real or Fake using Machine Learning and NLP.</div>",
    unsafe_allow_html=True
)

st.write("")
st.write("")

news = st.text_area(
    "📝 Enter News Article or Headline",
    height=250,
    placeholder="Paste a news article here..."
)

if st.button("🔍 Analyze News", use_container_width=True):

    if news.strip() == "":
        st.warning("Please enter some news text.")
    else:
        transformed = vectorizer.transform([news])

        prediction = model.predict(transformed)[0]

        confidence = abs(
            model.decision_function(transformed)[0]
        )

        confidence = min(confidence * 10, 99)

        st.write("")

        if prediction == "REAL":
            st.success("🟢 This appears to be REAL news.")
        else:
            st.error("🔴 This appears to be FAKE news.")

        st.metric(
            label="Confidence Score",
            value=f"{confidence:.2f}%"
        )

st.write("")
st.write("")

st.markdown("---")

st.caption(
    "Built with ❤️ using Python, Streamlit, Scikit-Learn and NLP"
)