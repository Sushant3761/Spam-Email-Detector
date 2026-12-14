# Email Spam Detector

A Streamlit interface for the existing TensorFlow/Keras email classifier. It loads `spam_detector.keras` and `tokenizer.pkl`; it does not train or alter the model.

## Project structure

```text
Email-Spam-Detector/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── EmailSpamDetection.ipynb
├── spam_detector.keras
└── tokenizer.pkl
```

Keep both artifacts in the same directory as `app.py`.

## Setup and launch

Use Python 3.10 or 3.11 for a TensorFlow version compatible with the supplied model.

```bash
python -m venv .venv
```

Activate it, then install dependencies and the NLTK stopword data:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m nltk.downloader stopwords
```

```bash
# macOS/Linux activation
source .venv/bin/activate
pip install -r requirements.txt
python -m nltk.downloader stopwords
```

Start the application from the project directory:

```bash
streamlit run app.py
```

## How `app.py` works

- `load_model`, `load_tokenizer`, and `load_stop_words` cache their loaded resources with Streamlit.
- `clean_email` removes the literal `Subject`, removes ASCII punctuation, lowercases tokens, and drops NLTK English stopwords, matching the notebook's training cleaning order.
- `predict_email` converts cleaned text with the saved tokenizer, post-pads and post-truncates to 100 tokens, and calls the existing model. A sigmoid score of at least 0.5 is Spam; otherwise it is Ham. Confidence is the probability of the selected class.
- The UI validates empty input and shows actionable errors for missing artifacts or runtime failures.

## Training and inference notes

The notebook sets `max_len = 100`, uses `Tokenizer()` with its defaults, and pads with `padding='post'` and `truncating='post'`. The app uses those values. Its training cleaning sequence is: remove the case-sensitive substring `Subject`, strip characters in Python's `string.punctuation`, then lowercase words and remove the NLTK English stopword list.

The notebook's final `predict_spam` helper only tokenizes and pads; it does not apply the cleaning used to construct training data. This app deliberately applies the training cleaning at inference to keep the inputs consistent with training. Cleaning behavior can differ if the runtime NLTK stopword corpus differs from the one used in Colab.

## Test the application

1. Confirm the model, tokenizer, and NLTK corpus are present, then launch with `streamlit run app.py`.
2. Click **Predict** with the text area empty and confirm the validation message appears.
3. Try a known ham example and a known spam example from your own dataset or notebook, and compare the output with the notebook after applying the same training cleaning.
4. Temporarily check missing-artifact handling by running with either artifact absent, then restore the file. Do not overwrite the original artifacts.
5. Check that confidence is between 0% and 100% and that long messages are truncated after 100 tokens.

Predictions are outputs from the supplied model and are not guaranteed to be correct. The confidence shown is the model's sigmoid probability for its selected class, not a separately calibrated certainty estimate.
