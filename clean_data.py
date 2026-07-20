import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

# Download stopwords list (only needs to run once, but safe to leave in)
nltk.download('stopwords')

# Load the dataset (same as before)
df = pd.read_csv('spam.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

# Set of English stopwords
stop_words = set(stopwords.words('english'))

def clean_text(text):
    # Lowercase everything
    text = text.lower()
    # Remove punctuation and numbers, keep only letters and spaces
    text = re.sub(r'[^a-z\s]', '', text)
    # Split into words, remove stopwords, join back into a string
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

# Apply cleaning to every message
df['cleaned_message'] = df['message'].apply(clean_text)

# Show before/after for a few messages so we can sanity-check it
print("Before vs after cleaning (first 5 messages):\n")
for i in range(5):
    print(f"Original: {df['message'][i]}")
    print(f"Cleaned:  {df['cleaned_message'][i]}")
    print()