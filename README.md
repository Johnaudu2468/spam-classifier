# Spam Message Classifier

A Python tool that automatically detects whether an SMS message is spam or legitimate ("ham"), using machine learning trained on labeled examples. Built to compare two different text-vectorization approaches and understand their real-world tradeoffs.

## What it does

- Takes a message as input and predicts whether it's spam or ham
- Compares two different approaches (Bag-of-Words vs. TF-IDF) trained on the same data, so their results can be fairly compared
- Reports accuracy, precision, and recall for each approach, along with a confusion matrix

## Why I built it

I wanted hands-on experience with the fundamentals of machine learning and natural language processing — turning raw text into numerical features a model can learn from, training a classifier, and evaluating it properly (not just checking "is it accurate," but understanding *what kind* of mistakes it makes and why that matters).

## How it works

1. **Data** — trained on the SMS Spam Collection dataset (5,572 messages: 4,825 ham, 747 spam)
2. **Preprocessing** — lowercases text, strips punctuation and numbers, removes common stopwords (e.g. "the", "is", "and")
3. **Feature extraction** — two approaches implemented and compared:
   - **Bag-of-Words** — represents each message as raw word counts
   - **TF-IDF** — weights words by how distinctive they are, down-weighting words that appear in almost every message
4. **Model** — Multinomial Naive Bayes, trained identically on both feature sets so the comparison isolates the effect of vectorization method alone
5. **Evaluation** — accuracy, precision, recall, and confusion matrix on a held-out 20% test set

## Results

| Metric | Bag-of-Words | TF-IDF |
|---|---|---|
| Accuracy | 98.0% | 96.9% |
| Precision (spam) | 96.4% | 100% |
| Recall (spam) | 88.7% | 76.7% |
| False positives (ham marked as spam) | 5 | 0 |
| False negatives (spam missed) | 17 | 35 |

**Key finding:** TF-IDF achieved perfect precision — it never misclassified a real message as spam — but at the cost of recall, missing more than double the actual spam messages that Bag-of-Words caught. This happens because TF-IDF down-weights common words, but some of the strongest spam signals ("free", "win", "claim") are common *specifically because* they appear so often in spam — so the down-weighting works against the model here.

**Which is "better" depends on the use case:**
- A system where false positives are costly (e.g. losing an important client email) would favor **TF-IDF's zero false positives**
- A system where a user skims their spam folder occasionally would tolerate more false positives in exchange for **Bag-of-Words' higher recall** (catching more actual spam)

There's no universally correct choice — it depends on which type of error is more costly for the specific context the classifier is used in.

## Tech used

- **Language:** Python 3.9
- **Libraries:** pandas, scikit-learn, nltk
- **Key concepts:** text preprocessing, Bag-of-Words vs. TF-IDF vectorization, supervised classification (Naive Bayes), precision/recall tradeoffs, held-out test evaluation

## Getting started

```bash
# Clone the repo
git clone https://github.com/Johnaudu2468/spam-classifier.git
cd spam-classifier

# Install dependencies
pip3 install pandas scikit-learn nltk

# Download the dataset
# (SMS Spam Collection Dataset — available on Kaggle, save as spam.csv in this folder)

# Run either version
python3 train_model.py          # Bag-of-Words
python3 train_model_tfidf.py    # TF-IDF
```

## What I'd add next

- Encode phone numbers/digit patterns as a separate feature instead of stripping them entirely during cleaning — they're a strong spam signal that's currently discarded
- Try a different model (e.g. Logistic Regression) to see if the precision/recall tradeoff improves
- Look specifically at which messages get misclassified to spot patterns in the model's errors
- Build a simple command-line interface for classifying a message typed in directly

## Status

✅ Complete (v1) — working classifier with two compared approaches, evaluated and documented. Open to further improvements above.