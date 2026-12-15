import pandas as pd
import streamlit as st
import torch
from model import SentimentRNN, encode, MAX_LEN
import math

st.set_page_config(page_title="Sentiment Analyzer", page_icon="image.png", layout="centered")

# ---------- styling ----------
st.markdown("""
<style>
.block-container {max-width: 780px; padding-top: 2rem;}
.hero {text-align: center; margin-bottom: 1rem;}
.hero h1 {font-size: 2.5rem; font-weight: 800; margin-bottom: 0.2rem;
          background: linear-gradient(90deg, #6366f1, #ec4899);
          -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.hero p {opacity: 0.7; margin-top: 0;}

.gauge {display: flex; justify-content: center; margin: 0.5rem 0 1rem;}
.gauge svg {width: 100%; max-width: 440px; height: auto; overflow: visible;}
.gauge .arc {filter: drop-shadow(0 0 8px rgba(251,191,36,0.35));}
.gauge .needle {transform-origin: 150px 150px; transform-box: view-box;
                animation: sweep 2.2s ease-in-out forwards;}

@keyframes sweep {
    0%   {transform: rotate(-90deg);}                       /* start: far left (negative) */
    40%  {transform: rotate(60deg);}                        /* swing to the right (half positive) */
    65%  {transform: rotate(calc(var(--a) - 12deg));}       /* swing back, just short of the answer */
    82%  {transform: rotate(calc(var(--a) + 5deg));}        /* small overshoot the other way */
    100% {transform: rotate(var(--a));}                     /* settle on the real score */
}

//* tabs: one capsule, 3 equal-width segments */
.stTabs [role="tablist"], .stTabs [data-baseweb="tab-list"] {
    display: flex !important; width: 100%; gap: 6px; padding: 5px;
    background: rgba(128,128,128,0.15);
    border-radius: 999px !important; border-bottom: none !important;
}
.stTabs [role="tab"], .stTabs [data-baseweb="tab"] {
    flex: 1 1 0 !important; min-width: 0;            /* equal width */
    display: flex; justify-content: center; align-items: center;
    padding: 10px 0 !important;
    border-radius: 999px !important;
    background: transparent;
    font-weight: 600;
    border: none !important; outline: none !important; box-shadow: none !important;
}
.stTabs [role="tab"] p {margin: 0;}
.stTabs [role="tab"][aria-selected="false"]:hover {background: rgba(128,128,128,0.2);}

/* active tab */
.stTabs [role="tab"][aria-selected="true"] {
    background: linear-gradient(90deg, #6366f1, #ec4899) !important;
    box-shadow: 0 2px 10px rgba(99,102,241,0.35) !important;
}
.stTabs [role="tab"][aria-selected="true"] p {color: #fff !important;}

/* hide Streamlit's underline and focus rings */
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none !important;}
.stTabs [role="tab"]:focus, .stTabs [role="tab"]:focus-visible, .stTabs [role="tab"]:active {
    outline: none !important; box-shadow: none !important;
}

/* result card */
.result {text-align: center; padding: 1.5rem 1rem; border-radius: 18px; margin-top: 1.2rem; border: 1px solid;}
.result.pos {background: rgba(34,197,94,0.12);  border-color: rgba(34,197,94,0.55);}
.result.neg {background: rgba(239,68,68,0.12);  border-color: rgba(239,68,68,0.55);}
.result.mid {background: rgba(245,158,11,0.12); border-color: rgba(245,158,11,0.55);}
.result .emoji {font-size: 3.2rem; line-height: 1.1;}
.result .label {font-size: 1.9rem; font-weight: 800; margin-top: 0.2rem;}
.result .sub {opacity: 0.75; margin-bottom: 0.9rem;}

/* split percentage bar, text centred inside each segment */
.bar {display: flex; height: 42px; border-radius: 999px; overflow: hidden;
      background: rgba(128,128,128,0.25);}
.seg {display: flex; align-items: center; justify-content: center; color: #fff;
      font-weight: 700; white-space: nowrap; overflow: hidden;}
.seg.g {background: linear-gradient(90deg, #16a34a, #22c55e);}
.seg.r {background: linear-gradient(90deg, #ef4444, #dc2626);}

.stButton > button {border-radius: 999px; font-weight: 600;}
.footer {text-align: center; opacity: 0.5; font-size: 0.85rem; margin-top: 2.5rem;}
</style>
""", unsafe_allow_html=True)


# ---------- model ----------
@st.cache_resource
def load_model():
    ckpt = torch.load("sentiment_model.pt", map_location="cpu")
    vocab = ckpt["vocab"]
    model = SentimentRNN(len(vocab))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, vocab

model, vocab = load_model()

def predict(text):
    ids, length = encode(text, vocab)
    with torch.no_grad():
        logit = model(torch.tensor([ids]), torch.tensor([length]))
    return torch.sigmoid(logit).item()          # probability of positive

def pt(theta, r):                                   # point on a circle centred at (150,150)
    return 150 + r * math.cos(math.radians(theta)), 150 - r * math.sin(math.radians(theta))

def gauge_html(p=None):
    """Half-circle meter. p = probability of positive, or None before any analysis."""
    angle = 0 if p is None else (p - 0.5) * 180     # -90 = far left, 0 = up, +90 = far right
    if p is None:
        color, text = "#94a3b8", "Awaiting review"
    elif p > 0.60:
        color, text = "#22c55e", f"Positive · {p * 100:.1f}%"
    elif p < 0.40:
        color, text = "#ef4444", f"Negative · {(1 - p) * 100:.1f}%"
    else:
        color, text = "#f59e0b", f"Mixed · {p * 100:.1f}% positive"

    ticks = ""
    for a in (150, 120, 90, 60, 30):
        (x1, y1), (x2, y2) = pt(a, 62), pt(a, 72)
        ticks += (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                  f'stroke="rgba(128,128,128,.55)" stroke-width="2" stroke-linecap="round"/>')

    return (
        '<div class="gauge"><svg viewBox="0 0 300 200" xmlns="http://www.w3.org/2000/svg">'
        '<defs><linearGradient id="sg" gradientUnits="userSpaceOnUse" x1="50" y1="0" x2="250" y2="0">'
        '<stop offset="0" stop-color="#f87171"/><stop offset="0.5" stop-color="#fbbf24"/>'
        '<stop offset="1" stop-color="#34d399"/></linearGradient></defs>'
        '<path class="arc" d="M 50 150 A 100 100 0 0 1 250 150" fill="none" '
        'stroke="url(#sg)" stroke-width="34" stroke-linecap="round"/>'
        + ticks +
        '<text x="50" y="151" font-size="20" text-anchor="middle" dominant-baseline="central">😞</text>'
        '<text x="150" y="51" font-size="20" text-anchor="middle" dominant-baseline="central">😐</text>'
        '<text x="250" y="151" font-size="20" text-anchor="middle" dominant-baseline="central">😊</text>'
        f'<g class="needle" style="--a:{angle:.1f}deg">'
        '<polygon points="145,150 150,66 155,150" fill="#e2e8f0" stroke="rgba(0,0,0,.35)" stroke-width="1"/>'
        '<circle cx="150" cy="150" r="10" fill="#67e8f9" stroke="rgba(0,0,0,.35)" stroke-width="1.5"/></g>'
        f'<text x="150" y="190" text-anchor="middle" font-size="18" font-weight="800" fill="{color}">{text}</text>'
        '</svg></div>'
    )

# ---------- UI helpers (HTML kept on one line: indented HTML would render as code in markdown) ----------
def segment(width, cls, text):
    shown = text if width >= 14 else ""         # hide text in tiny segments
    return f'<div class="seg {cls}" style="width:{width:.2f}%">{shown}</div>'

def render_result(p):
    pos, neg = p * 100, (1 - p) * 100
    if 0.40 <= p <= 0.60:
        cls, emoji, label, sub = "mid", "😐", "Mixed / Unsure", "The model is not confident either way"
    elif p > 0.60:
        cls, emoji, label, sub = "pos", "😊", "Positive", f"{pos:.1f}% confidence"
    else:
        cls, emoji, label, sub = "neg", "😞", "Negative", f"{neg:.1f}% confidence"

    bar = (f'<div class="bar">{segment(pos, "g", f"😊 {pos:.1f}%")}'
           f'{segment(neg, "r", f"😞 {neg:.1f}%")}</div>')
    st.markdown(
        f'<div class="result {cls}"><div class="emoji">{emoji}</div>'
        f'<div class="label">{label}</div><div class="sub">{sub}</div>{bar}</div>',
        unsafe_allow_html=True)


EXAMPLES = {
    "😊 Positive": "I loved this film. The acting was brilliant, the story kept me hooked till the end, and the music was beautiful.",
    "😞 Negative": "A complete disaster. The plot made no sense, the acting was wooden, and I nearly fell asleep halfway through.",
    "🤔 Tricky": "The visuals were nice, but the story was dull and the characters were forgettable.",
}

def set_example(text):
    st.session_state["review"] = text


# ---------- page ----------
st.markdown('<div class="hero"><h1>💬 Sentiment Analyzer</h1>'
            '<p>Bidirectional LSTM with attention, trained on 50,000 movie reviews</p></div>',
            unsafe_allow_html=True)

gauge_slot = st.empty()
gauge_slot.markdown(gauge_html(), unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔍 Analyze ", "📊 Batch ", "ℹ️ About "])

with tab1:
    st.caption("Try an example:")
    cols = st.columns(len(EXAMPLES))
    for col, (name, text) in zip(cols, EXAMPLES.items()):
        col.button(name, on_click=set_example, args=(text,), use_container_width=True)

    review = st.text_area("Your review", key="review", height=160,
                          placeholder="Type or paste a movie review here...")
    words = len(review.split())
    st.caption(f"{words} words" + (f" · only the first {MAX_LEN} are analysed" if words > MAX_LEN else ""))

    if st.button("Analyze sentiment", type="primary", use_container_width=True):
        if not review.strip():
            st.warning("Please type a review first.")
        else:
            render_result(predict(review))

with tab2:
    st.write("Paste one review per line to score many at once.")
    batch = st.text_area("Reviews (one per line)", height=200, key="batch",
                         placeholder="Great movie!\nTerrible acting and a boring plot.")
    if st.button("Analyze all", type="primary", use_container_width=True, key="batch_btn"):
        lines = [l.strip() for l in batch.splitlines() if l.strip()]
        if not lines:
            st.warning("Please enter at least one review.")
        else:
            p = predict(review)
            gauge_slot.markdown(gauge_html(p), unsafe_allow_html=True)
            render_result(p)
            probs = [predict(l) for l in lines]
            df = pd.DataFrame({
                "Review": lines,
                "Sentiment": ["😊 Positive" if p > 0.6 else "😞 Negative" if p < 0.4 else "😐 Mixed" for p in probs],
                "Positive %": [round(p * 100, 1) for p in probs],
            })
            st.dataframe(
                df, hide_index=True, use_container_width=True,
                column_config={"Positive %": st.column_config.ProgressColumn(
                    "Positive %", min_value=0, max_value=100, format="%.1f%%")})
            m1, m2 = st.columns(2)
            m1.metric("Positive", int((df["Positive %"] > 60).sum()))
            m2.metric("Negative", int((df["Positive %"] < 40).sum()))

with tab3:

    st.markdown(f"""
**How it works**
1. The review is cleaned and split into words.
2. Each word becomes a 100-dimensional GloVe-initialised vector.
3. A bidirectional LSTM reads the review in both directions.
4. Attention highlights the words that matter most.
5. A final layer outputs the probability that the review is positive.

**Details**
- Data: 50,000 IMDB reviews
- Test accuracy: **88.6%**
- Input length: first {MAX_LEN} words

**Limitations**
- Sarcasm can fool it.
- Very short or negated phrases ("not good") may be less certain.
- Trained on movie reviews, so other topics may score less accurately.
""")

st.markdown('<div class="footer">Built with PyTorch and Streamlit</div>', unsafe_allow_html=True)