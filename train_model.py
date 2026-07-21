import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

nltk.download('stopwords')

# --- Load data ---
df = pd.read_csv('spam.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

# --- Clean text ---
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

df['cleaned_message'] = df['message'].apply(clean_text)

# --- Train/test split ---
# We split BEFORE vectorizing so the model never "sees" test data during training
X_train_text, X_test_text, y_train, y_test = train_test_split(
    df['cleaned_message'],
    df['label'],
    test_size=0.2,       # hold out 20% for testing
    random_state=42       # fixed seed so results are reproducible
)

print(f"Training on {len(X_train_text)} messages, testing on {len(X_test_text)} messages\n")

# --- Bag-of-Words vectorization ---
vectorizer = CountVectorizer()

# Fit on training data only, then transform both sets
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

print(f"Vocabulary size: {len(vectorizer.get_feature_names_out())} unique words\n")

# --- Train the model ---
model = MultinomialNB()
model.fit(X_train, y_train)

# --- Evaluate ---
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision (spam):", precision_score(y_test, y_pred, pos_label='spam'))
print("Recall (spam):", recall_score(y_test, y_pred, pos_label='spam'))

print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred, labels=['ham', 'spam']))
print("(rows = actual, columns = predicted, order = ham, spam)")

# --- Try it on your own messages ---
sample_messages = [
    "Congratulations! You've won a free prize, click here to claim now!",
    "Hey, are we still meeting for lunch tomorrow?"
]

sample_cleaned = [clean_text(msg) for msg in sample_messages]
sample_vectorized = vectorizer.transform(sample_cleaned)
sample_predictions = model.predict(sample_vectorized)

print("\nTesting on custom messages:")
for msg, pred in zip(sample_messages, sample_predictions):
    print(f"'{msg}' -> {pred}")