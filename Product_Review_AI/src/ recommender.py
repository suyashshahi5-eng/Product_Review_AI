import pandas as pd


def load_data(file_path):
    df = pd.read_csv(file_path)
    return df


def create_product_summary(df):
    product_summary = (
        df.groupby("asin")
        .agg(
            average_rating=("overall", "mean"),
            review_count=("reviewText", "count")
        )
        .reset_index()
    )

    return product_summary


def recommend_products(df, min_reviews=5, top_n=5):

    product_summary = create_product_summary(df)

    # Remove products with very few reviews
    product_summary = product_summary[
        product_summary["review_count"] >= min_reviews
    ]

    # Calculate quality score
    product_summary["quality_score"] = (
        product_summary["average_rating"]
        * product_summary["review_count"].apply(lambda x: min(x / 100, 1))
    )

    # Sort products by quality
    recommendations = (
        product_summary
        .sort_values("quality_score", ascending=False)
        .head(top_n)
    )

    return recommendations