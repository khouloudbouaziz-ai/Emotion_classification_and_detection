import streamlit as st
import numpy as np
import re, nltk, pickle
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords

st.set_page_config(page_title="Little Emotion", page_icon="Sparkling Heart", layout="centered")

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

@st.cache_resource
def load():
    return (pickle.load(open('logistic_regresion.pkl','rb')),
            pickle.load(open('tfidf_vectorizer.pkl','rb')),
            pickle.load(open('label_encoder.pkl','rb')))

lg, tfidf, lb = load()

def predict(text):
    stemmer = PorterStemmer()
    t = re.sub("[^a-zA-Z]", " ", text.lower())
    t = [stemmer.stem(w) for w in t.split() if w not in stop_words]
    vec = tfidf.transform([" ".join(t)])
    emo = lb.inverse_transform(lg.predict(vec))[0].capitalize()
    conf = np.max(lg.predict_proba(vec))
    return emo, conf

# Super cute pastel style
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Quicksand:wght@400;600;700&display=swap');
    html,body,.stApp {font-family:'Quicksand',sans-serif; background:#fff5f9;}
    h1 {font-size:4.8rem; color:#ff8fab; text-align:center; margin:0;}
    .stTextArea textarea {background:#fff; border:2px solid #ffd1dc; border-radius:20px; padding:20px;}
    .stButton>button {background:#ff8fab; color:white; border:none; border-radius:30px; height:60px; font-size:1.3rem;}
    .box {background:#fff; padding:40px; border-radius:30px; box-shadow:0 15px 40px rgba(255,141,171,0.15); text-align:center; margin:30px 0;}
</style>
""", unsafe_allow_html=True)

st.markdown("<h1>Little Emotion</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#ff8fab; font-size:1.4rem;'>Tell me anything… I’ll feel it with you ♡</p>", unsafe_allow_html=True)

text = st.text_area("", placeholder="How do you feel today…?", height=150, label_visibility="collapsed")

if st.button("♡ Show me the feeling ♡"):
    if text.strip():
        emotion, conf = predict(text)

        # Descriptions + perfect effect for each emotion
        if emotion == "Joy":
            st.markdown(f"""
            <div class="box">
                <h2 style="font-size:4rem; margin:10px; color:#ff8fab;">Joy</h2>
                <p style="font-size:2rem; color:#ff8fab;">Pure sunshine in your heart!</p>
            </div>
            """, unsafe_allow_html=True)
            st.balloons()                      # Balloons go up

        elif emotion == "Love":
            st.markdown(f"""
            <div class="box">
                <h2 style="font-size:4rem; margin:10px; color:#ff8fab;">Love</h2>
                <p style="font-size:2rem; color:#ff8fab;">So much love and warmth</p>
            </div>
            """, unsafe_allow_html=True)
            for _ in range(5):                 # Lots of hearts!
                st.balloons()

        elif emotion == "Surprise":
            st.markdown(f"""
            <div class="box">
                <h2 style="font-size:4rem; margin:10px; color:#74b9ff;">Surprise</h2>
                <p style="font-size:2rem; color:#74b9ff;">Wow! Something amazing just happened</p>
            </div>
            """, unsafe_allow_html=True)
            st.balloons()                      # Surprise balloons

        elif emotion == "Sadness":
            st.markdown(f"""
            <div class="box">
                <h2 style="font-size:4rem; margin:10px; color:#a29bfe;">Sadness</h2>
                <p style="font-size:1.6rem; color:#636e72;">It's okay to feel this way… I'm here ♡</p>
            </div>
            """, unsafe_allow_html=True)
            st.snow()                          # Gentle snow

        elif emotion == "Anger":
            st.markdown(f"""
            <div class="box" style="background:#ffebee; border:3px solid #e74c3c;">
                <h2 style="font-size:4rem; margin:10px; color:#e74c3c;">Anger</h2>
                <p style="font-size:2.5rem;">You're feeling strong emotions!</p>
            </div>
            """, unsafe_allow_html=True)
            st.error("Take a deep breath… everything will be okay")

        elif emotion == "Fear":
            st.markdown(f"""
            <div class="box">
                <h2 style="font-size:4rem; margin:10px; color:#6c5ce7;">Fear</h2>
                <p style="font-size:1.6rem; color:#636e72;">You're safe… just breathe ♡</p>
            </div>
            """, unsafe_allow_html=True)
            st.warning("It's okay to feel scared sometimes")

        # Always show confidence
        st.progress(conf)
        st.caption(f"Confidence: {conf:.0%}")

    else:
        st.caption("Write something and I’ll hug your feelings ♡")