# Product Review Analyzer

An end-to-end machine learning application for analyzing
customer product reviews.

## Features

- Review sentiment classification
- Negative, Neutral and Positive sentiment detection
- Sentiment probability visualization
- Aspect-based analysis
- Estimated review rating
- Smartphone recommendations

## Tech Stack

- Python
- Pandas
- Scikit-learn
- TF-IDF
- Logistic Regression
- Streamlit
- Matplotlib
- Seaborn

## Machine Learning

The sentiment classifier uses TF-IDF text features with a
classification model trained on Amazon smartphone reviews.

The training data was imbalanced, so the training set was
balanced across the three sentiment classes.

## How to Run

```bash
pip install -r requirements.txt
streamlit run app/app.py
Positive    3558
Negative     259
Neutral      114
