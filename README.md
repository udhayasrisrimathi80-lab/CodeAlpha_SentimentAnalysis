# CodeAlpha_SentimentAnalysis

Sentiment Analysis of Flipkart product reviews using Python and VADER.
CodeAlpha Data Analytics Internship - Task 4 (Sentiment Analysis).

## Dataset
- Flipkart product reviews from Kaggle
- 9,374 reviews, 9 columns (product_id, product_title, rating, summary, review, location, date, upvotes, downvotes)
- No empty reviews were found, so all 9,374 reviews were used

## Method
1. Loaded the reviews CSV with pandas and removed empty reviews.
2. Used VADER (a lexicon-based NLP tool) to give each review a compound score from -1 to +1.
3. Labelled each review:
   - Positive: score >= 0.05
   - Negative: score <= -0.05
   - Neutral: in between
4. Compared the sentiment with the star rating and made 3 charts.

## Files
- `sentiment.py` - full code
- `flipkart_reviews_dataset.csv` - dataset
- `sentiment_results.csv` - every review with its score and sentiment
- `1_sentiment_distribution.png`, `2_sentiment_share.png`, `3_rating_vs_sentiment.png` - charts

## Results
- Positive: 7,368 reviews (78.6%)
- Negative: 1,289 reviews (13.8%)
- Neutral: 717 reviews (7.6%)
- Average rating: Positive 4.56, Neutral 3.19, Negative 1.93

![Sentiment Distribution](1_sentiment_distribution.png)
![Sentiment Share](2_sentiment_share.png)
![Rating vs Sentiment](3_rating_vs_sentiment.png)

## Key Findings
- Nearly 4 out of 5 reviews (78.6%) are positive, so customers are mostly satisfied with these products.
- Sentiment matches the star rating well: reviews labelled Positive average 4.56 stars, Neutral 3.19 and Negative 1.93.
- About 13.8% of reviews are negative. These are the ones the seller should read to find product problems.
- Neutral reviews are the smallest group (7.6%), and their average rating (3.19) sits in the middle, as expected.

## Limitations
VADER works on word scores, so it can miss sarcasm and mixed-language text. A few reviews may be labelled differently from their star rating.

## Tools
Python, pandas, matplotlib, seaborn, vaderSentiment
