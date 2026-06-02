import pandas as pd
from textblob import TextBlob
import matplotlib.pyplot as plt
import os

os.makedirs("output", exist_ok=True)

df = pd.read_csv("data/reviews.csv")

def get_sentiment(text):

    score = TextBlob(text).sentiment.polarity

    if score > 0:
        return "Positive"

    elif score < 0:
        return "Negative"

    else:
        return "Neutral"

df["Sentiment"] = df["Review"].apply(get_sentiment)

df.to_csv(
    "output/sentiment_results.csv",
    index=False
)

print(df)

sentiment_counts = (
    df["Sentiment"]
    .value_counts()
)

plt.figure(figsize=(6,4))

sentiment_counts.plot(
    kind="bar"
)

plt.title(
    "Sentiment Analysis Results"
)

plt.xlabel("Sentiment")
plt.ylabel("Count")

plt.tight_layout()

plt.savefig(
    "output/sentiment_chart.png"
)

plt.show()

print(
    "\nResults saved successfully!"
)