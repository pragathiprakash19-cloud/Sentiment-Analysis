# Sentiment Analysis Project

import pandas as pd
from textblob import TextBlob
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("reviews.csv")

print("First rows")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nDataset Info")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

# Drop missing reviews
df = df.dropna()

print("\nDataset After Cleaning")
print(df.head())

# Function for sentiment
def get_sentiment(text):
    analysis = TextBlob(text)
    return analysis.sentiment.polarity

# Apply function
df['Sentiment Score'] = df['Review'].apply(get_sentiment)

print("\nSentiment Scores")
print(df[['Review','Sentiment Score']].head())

# Label function
def sentiment_label(score):
    if score > 0.05:
        return "Positive"
    elif score < -0.05:
        return "Negative"
    else:
        return "Neutral"

df['Sentiment'] = df['Sentiment Score'].apply(sentiment_label)

print("\nSentiment Counts")
print(df['Sentiment'].value_counts())

# Visualization
counts = df['Sentiment'].value_counts()
counts=counts.reindex(["Positive","Neutral","Negative"],fill_value=0)

# Bar Chart with meaning
ax = counts.plot(kind='bar')
labels_map = {
    "Positive": "Positive\n(Satisfaction)",
    "Neutral": "Neutral\n(No strong opinion)",
    "Negative": "Negative\n(Dissatisfaction)"
}
ax.set_xticklabels([labels_map.get(x, x) for x in counts.index])
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment Type")
plt.ylabel("Count")
plt.show()


# Pie Chart with meaning
labels = [f"{x} ({'Satisfaction' if x=='Positive' else 'No strong opinion' if x=='Neutral' else 'Dissatisfaction'})" for x in counts.index]
counts.plot(kind='pie', labels=labels, autopct='%1.1f%%')
plt.title("Sentiment Distribution")
plt.ylabel("")
plt.show()

# Save results
df.to_csv("sentiment_results.csv", index=False)

print("\nSentiment Analysis Completed")