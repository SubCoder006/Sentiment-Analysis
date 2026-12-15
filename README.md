# 💬 Sentiment Analyzer

A movie-review sentiment analyzer built with a **bidirectional LSTM with attention** and **GloVe embeddings**, trained on 50,000 IMDB reviews. Type a review and a live gauge shows how positive or negative it is.

**Live demo:** <add your Streamlit link here>

## Features
- 🔍 **Analyze** a single review with an animated gauge, a result card and a percentage bar
- 📊 **Batch mode**: paste one review per line and get a scored table
- ⚖️ A "Mixed / Unsure" verdict when the model is not confident
- ℹ️ An About tab explaining how it works

## Model
| | |
|---|---|
| Data | 50,000 IMDB reviews (balanced positive / negative) |
| Embeddings | GloVe 100-d (`glove-wiki-gigaword-100`), fine-tuned |
| Network | Bidirectional LSTM, final state + attention pooling |
| Input | First 200 words of the review |
| Test accuracy | **88.6%** |

**Pipeline:** clean text → tokenize → word IDs → embeddings → BiLSTM → attention → probability of positive.

## Project structure
```
├── app.py                # Streamlit app
├── model.py              # model class, tokenizer, encoder (shared with training)
├── sentiment_model.pt    # trained weights + vocabulary
├── train.ipynb           # training notebook
├── requirements.txt
└── README.md
```

## Run locally
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

## Retrain the model
1. Open `train.ipynb` in Google Colab with a **T4 GPU** (Runtime → Change runtime type).
2. Upload `reviews.csv` (IMDB 50k reviews with `review` and `sentiment` columns).
3. Run all cells. Training installs `gensim` for the GloVe vectors.
4. Download `sentiment_model.pt` and `model.py`, and put both in the project folder.

`model.py` and `sentiment_model.pt` must come from the same training run, or loading fails with a size mismatch.

## Data note
The IMDB CSV has reviews containing commas, quotes and line breaks, so a plain `pd.read_csv` loses rows. The notebook uses a custom parser that rebuilds all 50,000 records.

## Limitations
- Sarcasm can fool the model.
- Very short or negated phrases ("not good") may get less confident scores.
- It is trained on movie reviews, so other topics may score less accurately.

## Tech stack
Python · PyTorch · Streamlit · GloVe · scikit-learn / pandas (data preparation)

## Author
Built by Subayan.