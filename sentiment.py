import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

sns.set_theme(style="whitegrid")
os.makedirs("sentiment_charts", exist_ok=True)

# 1. Load data
files = [f for f in glob.glob("*.csv") if f != "train.csv"]
df = pd.read_csv(files[0])
print("Loaded:", files[0], df.shape)

# 2. Clean: remove empty reviews
df = df.dropna(subset=["review"])
df["review"] = df["review"].astype(str)
print("After cleaning:", df.shape)

# 3. VADER sentiment score
analyzer = SentimentIntensityAnalyzer()
df["compound"] = df["review"].apply(lambda t: analyzer.polarity_scores(t)["compound"])

def label(score):
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    return "Neutral"

df["sentiment"] = df["compound"].apply(label)

# 4. Results
counts = df["sentiment"].value_counts()
print("\nSentiment counts:")
print(counts)
print("\nSentiment percentage:")
print((counts / len(df) * 100).round(1))

print("\nAverage rating by sentiment:")
print(df.groupby("sentiment")["rating"].mean().round(2))

# 5. Chart 1: sentiment counts
plt.figure(figsize=(7, 5))
order = ["Positive", "Neutral", "Negative"]
sns.countplot(x="sentiment", data=df, order=order)
plt.title("Sentiment Distribution of Reviews")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.tight_layout()
plt.savefig("sentiment_charts/1_sentiment_distribution.png")
plt.close()

# 6. Chart 2: pie chart
plt.figure(figsize=(6, 6))
plt.pie(counts[order], labels=order, autopct="%1.1f%%")
plt.title("Sentiment Share")
plt.tight_layout()
plt.savefig("sentiment_charts/2_sentiment_share.png")
plt.close()

# 7. Chart 3: rating vs sentiment
plt.figure(figsize=(8, 5))
sns.countplot(x="rating", hue="sentiment", data=df, hue_order=order)
plt.title("Rating vs Sentiment")
plt.xlabel("Rating")
plt.ylabel("Number of Reviews")
plt.tight_layout()
plt.savefig("sentiment_charts/3_rating_vs_sentiment.png")
plt.close()

# 8. Save results
df[["product_title", "rating", "review", "compound", "sentiment"]].to_csv("sentiment_results.csv", index=False)
print("\nCharts saved in 'sentiment_charts' folder. Results saved in sentiment_results.csv")