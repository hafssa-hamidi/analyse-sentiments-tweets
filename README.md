# Tweet Sentiment Analysis

Classifying English tweets by sentiment (**negative**, **neutral**, **positive**) with Python and scikit-learn.
Project carried out as part of the IDEAL Master's degree (M2, Université de Lorraine, France), course *Data Analysis Algorithms*.

## Key result

The best model, **logistic regression on TF-IDF with bigrams**, correctly classifies **58.7%** of test tweets, compared with **48.3%** for a baseline that always predicts "neutral".

| Model | Accuracy | Macro F1 | Negative recall |
| --- | --- | --- | --- |
| Baseline (always neutral) | 0.483 | 0.217 | 0.000 |
| Naive Bayes | 0.554 | 0.511 | 0.260 |
| Logistic regression | 0.568 | 0.566 | 0.685 |
| Linear SVM | 0.571 | 0.563 | 0.578 |
| MLP (neural network) | 0.577 | 0.560 | 0.449 |
| **Logistic regression + bigrams** | **0.587** | **0.584** | **0.687** |

## Data

- **Train**: 50,306 tweets (49,443 after removing duplicates)
- **Test**: 12,284 tweets
- Columns: tweet ID, polarity (-1, 0, +1), raw text

The data files are not included in this repository. To run the notebook, place `train_tweets.txt` and `test_tweets.txt` in the same folder as the notebook.

## Approach

1. **Exploratory analysis**: class distribution, tweet length, most frequent words and hashtags.
2. **Data preparation**:
   - reading the file correctly (unclosed quotation marks were merging lines together);
   - removing 779 duplicates, including 84 tweets labelled with two contradictory polarities;
   - cleaning the text (links, mentions, encoded characters, stop words) while **keeping negations** (*not*, *no*, *never*), since they reverse the sentiment.
3. **Modelling**: TF-IDF representation, then a comparison of four models, with class rebalancing (`class_weight="balanced"`) and bigrams (*not good*).
4. **Metadata**: study of text emoticons and emojis, and a simple emoji rule to help the model.

## What I learned

- **The classes are imbalanced, and the distribution shifts between train and test** (16% then 32% negative tweets). Without rebalancing, Naive Bayes finds only one negative tweet in four.
- **Cleaning can hide traps.** For example, the `:/` emoticon appears in every `http://` link: without removing links first, you count 14,122 "sad" tweets instead of 341.
- **The training set contains no emojis, while the test set has 539 tweets with emojis.** The two files were not prepared the same way, so the model cannot learn what emojis mean. Some emojis are ambiguous anyway: 😭 appears as often in negative tweets as in positive ones.
- **The hardest part is telling negative tweets from neutral ones**, because the sentiment is often weak or ironic.

## Possible improvements

- Delta TF-IDF weighting and word2vec embeddings
- CNN + LSTM networks, which take word order into account
- A training set that keeps emojis

## Repository contents

| File | Description |
| --- | --- |
| `Projet_sentiment_ameliore.ipynb` | Full notebook: code, charts and analysis (in French) |
| `Rapport_analyse_sentiments.pdf` | Project report (in French) |

## How to run

```bash
pip install pandas scikit-learn matplotlib jupyter
jupyter notebook Projet_sentiment_ameliore.ipynb
```

Then *Run All*. A full run takes about one minute.
