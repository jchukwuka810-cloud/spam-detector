# SMS Spam Detector

**Goal:** This project classifies text messages as spam or not spam (ham).
It turns the text into numbers with TF-IDF and trains Naive Bayes and
Logistic Regression on the SMS Spam Collection dataset (5,574 messages),
then compares them. The best model is deployed as a Streamlit web app where
a user pastes a message and sees "spam" or "not spam", with a confidence
score.

**Target:** the label column (spam or ham).
**Problem type:** classification (natural language processing).
**Key metrics:** precision and recall for the spam class, plus the
confusion matrix.

## Results

I removed 403 duplicate messages (5,574 to 5,171), cleaned the text
(lowercase, punctuation removed), split it 80/20, and turned the words into
numbers with TF-IDF. I compared three models on 1,035 messages the model had
never seen. Spam is the positive class.

| Model | Accuracy | Precision (spam) | Recall (spam) |
|---|---|---|---|
| Naive Bayes | 0.965 | 0.990 | 0.733 |
| Logistic Regression (plain) | 0.965 | 0.970 | 0.748 |
| Logistic Regression (balanced, final) | 0.977 | 0.908 | 0.908 |

Confusion matrix of the final model:

| | Predicted ham | Predicted spam |
|---|---|---|
| Actually ham | 892 | 12 |
| Actually spam | 12 | 119 |

**In plain words:** Only 12.6% of messages are spam, so the plain models
played safe and let about 1 in 4 spam messages through. Balancing the classes
made the final model catch 119 of 131 spam messages (recall 0.91). The cost is
12 real messages wrongly flagged (about 1 in 75). I chose this model because
the app only warns the user, and a missed scam message can harm them.

**What the model learned:** words like call, txt, text, reply, free and stop
point to spam. Casual words like my, me, ok and how point to ham.

**Limitations:** The model reads words, not meaning. Real messages that use
"free" or "call" can be flagged, and spam without the usual spam words
(for example adult content or a short ringtone ad) can slip through. The data
is old and mostly British and Singaporean, so modern spam may be missed. The
percentage in the app is a spam score, not an exact probability, because the
model was balanced.

## Live App

https://josh-spam-detector.streamlit.app/

## How to run locally

1. Clone the repository and open the folder.
2. Create and activate a virtual environment.
3. Install the requirements: `pip install -r requirements.txt`
4. Start the app: `streamlit run streamlit_app.py`

## Files

- `spam.ipynb`: data exploration, cleaning, TF-IDF, training and evaluation
- `streamlit_app.py`: the web app
- `text_utils.py`: the text-cleaning function shared by the notebook and the app
- `spam_model.joblib`, `tfidf.joblib`: the saved model and the saved TF-IDF vectorizer
- `sms_spam.tsv`: the dataset
- `requirements.txt`: libraries needed to run the app