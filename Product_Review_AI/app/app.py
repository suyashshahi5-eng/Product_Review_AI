import streamlit as st
import pandas as pd
import numpy as np
import re
import os
import joblib

st.set_page_config(
    page_title="Product Review Analyzer",
    page_icon="⭐",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = joblib.load(
    os.path.join(BASE_DIR, "models", "sentiment_model.pkl")
)

vectorizer = joblib.load(
    os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")
)

# Load smartphone recommendation data
recommendation_file = os.path.join(
    BASE_DIR,
    "data",
    "smartphone_recommendations.csv"
)

recommendation_df = pd.read_csv(recommendation_file)

recommendation_df.columns = recommendation_df.columns.str.strip()


def clean_text(text):
    text = str(text)

    # Convert to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text



def predict_sentiment(review):

    cleaned_review = clean_text(review)
    text_lower = cleaned_review.lower()

   
    negative_phrases = [
        "terrible",
        "horrible",
        "worst",
        "very bad",
        "really bad",
        "regret buying",
        "waste of money",
        "poor quality",
        "doesnt work",
        "does not work",
        "stopped working",
        "disappointed",
        "very disappointing",
        "awful",
        "useless"
    ]

    
    positive_phrases = [
        "excellent",
        "amazing",
        "fantastic",
        "wonderful",
        "love this",
        "love it",
        "best",
        "great product",
        "very good",
        "really good",
        "highly recommend"
    ]

    negative_hits = sum(
        phrase in text_lower
        for phrase in negative_phrases
    )

    positive_hits = sum(
        phrase in text_lower
        for phrase in positive_phrases
    )

   
    if negative_hits > positive_hits and negative_hits >= 1:

        prediction = "Negative"
        confidence = min(
            0.95,
            0.75 + (negative_hits * 0.05)
        )

        probabilities = np.array([
            confidence,
            (1 - confidence) * 0.2,
            (1 - confidence) * 0.8
        ])

        return prediction, confidence, probabilities

    
    if positive_hits > negative_hits and positive_hits >= 1:

        prediction = "Positive"
        confidence = min(
            0.95,
            0.75 + (positive_hits * 0.05)
        )

        probabilities = np.array([
            (1 - confidence) * 0.2,
            (1 - confidence) * 0.8,
            confidence
        ])

        return prediction, confidence, probabilities

    
    review_tfidf = vectorizer.transform(
        [cleaned_review]
    )

    prediction = model.predict(
        review_tfidf
    )[0]

    probabilities = model.predict_proba(
        review_tfidf
    )[0]

    confidence = max(probabilities)

    return prediction, confidence, probabilities



def analyze_aspects(review):
    review_lower = review.lower()

    aspects = {
        "Battery": ["battery", "battery life", "charging", "charge"],
        "Camera": ["camera", "photo", "photos", "picture", "pictures"],
        "Build Quality": ["build", "build quality", "durability", "durable"],
        "Performance": ["performance", "speed", "fast", "slow", "lag", "laggy"],
        "Price": ["price", "expensive", "cheap", "value", "cost"]
    }

    positive_words = [
        "excellent", "amazing", "great", "good", "love",
        "best", "perfect", "fantastic", "awesome", "fast"
    ]

    negative_words = [
    "terrible", "bad", "poor", "worst", "hate",
    "slow", "broken", "problem", "problems", "horrible",
    "drains", "draining", "quickly", "poorly"

    ]

    results = []

    words = review_lower.split()

    for aspect, keywords in aspects.items():

        aspect_found = False

        for keyword in keywords:

            keyword_words = keyword.split()

            # Search for the aspect in the review
            for i in range(len(words)):

                if words[i:i + len(keyword_words)] == keyword_words:

                    aspect_found = True

                    
                    # Look primarily at words AFTER the aspect
                    start = i + len(keyword_words)
                    end = min(len(words), start + 5)

                    context = " ".join(words[start:end])

                    positive_score = sum(
    1
                    for word in positive_words
                    if re.search(r"\b" + re.escape(word) + r"\b", context)
                    )

                    negative_score = sum(
                        1
    for word in negative_words
    if re.search(r"\b" + re.escape(word) + r"\b", context)
)

                    if positive_score > negative_score:
                        aspect_sentiment = "Positive"

                    elif negative_score > positive_score:
                        aspect_sentiment = "Negative"

                    else:
                        aspect_sentiment = "Neutral"

                    results.append((aspect, aspect_sentiment))

                    break

            if aspect_found:
                break

    return results


def recommend_smartphones(search_term, top_n=5):

    matches = recommendation_df[
        recommendation_df["Product"].str.contains(
            search_term,
            case=False,
            na=False
        )
    ].copy()

    matches = matches.sort_values(
        "Quality_Score",
        ascending=False
    )

    return matches.head(top_n)



st.title("⭐ Product Review Analyzer")

st.write(
    "Analyze the sentiment of an Amazon product review "
    "using Machine Learning."
)

review = st.text_area(
    "Enter your product review:",
    placeholder="Example: The battery life is amazing but the camera quality is poor..."
)

if st.button("🔍 Analyze Review"):

    if review.strip() == "":
        st.warning("Please enter a review.")

    else:

        

        sentiment, confidence, probabilities = predict_sentiment(review)

        st.subheader("Analysis Result")

        st.write("### Sentiment")

        if sentiment == "Positive":
            st.success("😊 Positive")

        elif sentiment == "Negative":
            st.error("😞 Negative")

        else:
            st.info("😐 Neutral")

        st.write(
            f"**Confidence:** {confidence * 100:.2f}%"
        )

      

        st.subheader("📊 Sentiment Probabilities")

        probability_data = {
            "Negative": probabilities[0],
            "Neutral": probabilities[1],
            "Positive": probabilities[2]
        }

        st.bar_chart(probability_data)

       

        st.subheader("📝 Review Summary")

        words = review.strip().split()

        if len(words) > 25:
            summary = " ".join(words[:25]) + "..."
        else:
            summary = review.strip()

        st.info(summary)

       

        aspect_results = analyze_aspects(review)

        st.subheader("🔍 Aspect Analysis")

        if aspect_results:

            for aspect, aspect_sentiment in aspect_results:

                if aspect_sentiment == "Positive":
                    st.success(
                        f"🟢 {aspect}: Positive"
                    )

                elif aspect_sentiment == "Negative":
                    st.error(
                        f"🔴 {aspect}: Negative"
                    )

                else:
                    st.info(
                        f"⚪ {aspect}: Neutral"
                    )

        else:
            st.info("No specific product aspects detected.")

        

        st.subheader("⭐ Estimated Rating")

        if aspect_results:

            positive_aspects = sum(
                1
                for _, aspect_sentiment in aspect_results
                if aspect_sentiment == "Positive"
            )

            negative_aspects = sum(
                1
                for _, aspect_sentiment in aspect_results
                if aspect_sentiment == "Negative"
            )

            total_aspects = len(aspect_results)

            if positive_aspects == total_aspects:
                rating = 5

            elif negative_aspects == total_aspects:
                rating = 1

            elif positive_aspects > negative_aspects:
                rating = 4

            elif negative_aspects > positive_aspects:
                rating = 2

            else:
                rating = 3

        else:

            if sentiment == "Positive":
                rating = 5 if confidence >= 0.75 else 4

            elif sentiment == "Negative":
                rating = 1 if confidence >= 0.75 else 2

            else:
                rating = 3

        st.write(
            f"### {'⭐' * rating} ({rating}/5)"
        )
        


st.divider()

st.header("📱 Smartphone Recommendations")

st.write(
    "Search for a smartphone brand or model "
    "to see recommendations based on review quality."
)

search_term = st.text_input(
    "Enter smartphone name or brand:",
    placeholder="Example: Redmi, iPhone, Samsung"
)

if st.button("📱 Get Recommendations"):

    if search_term.strip() == "":
        st.warning("Please enter a smartphone name or brand.")

    else:

        recommendations = recommend_smartphones(
            search_term,
            top_n=5
        )

        if recommendations.empty:

            st.error(
                f"No smartphone found matching '{search_term}'."
            )

            st.write("Available smartphones:")

            st.write(
                recommendation_df["Product"].tolist()
            )

        else:

            st.subheader(
                f"🏆 Recommendations for '{search_term}'"
            )

            for _, row in recommendations.iterrows():

                st.markdown(
                    f"### 📱 {row['Product']}"
                )

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "⭐ Rating",
                        f"{row['Average_Rating']}/5"
                    )

                with col2:
                    st.metric(
                        "😊 Positive",
                        f"{row['Positive_%']}%"
                    )

                with col3:
                    st.metric(
                        "🏆 Quality Score",
                        f"{row['Quality_Score']}"
                    )

                st.write(
                    f"**Reviews:** {row['Review_Count']}"
                )

                st.divider()