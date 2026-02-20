"""Preprocess the raw Twitter Customer Support CSV into conversation pairs."""

import os
import re

import pandas as pd

RAW_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "twcs.csv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
OUT_ALL = os.path.join(OUT_DIR, "conversations_all.csv")
OUT_SAMPLE = os.path.join(OUT_DIR, "conversations.csv")

SAMPLE_SIZE = 10_000
RANDOM_STATE = 42
MIN_TEXT_LEN = 10

USERNAME_RE = re.compile(r"^(@\S+\s*)+")


def clean_text(text: str) -> str:
    """Strip leading @mentions, collapse whitespace, strip edges."""
    text = USERNAME_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main() -> None:
    print("Loading raw CSV...")
    df = pd.read_csv(RAW_CSV)
    print(f"  Loaded {len(df):,} rows")

    # Split into customer (inbound) and brand (outbound) tweets
    customers = df[df["inbound"] == True].copy()
    brands = df[df["inbound"] == False].copy()
    print(f"  Customer tweets: {len(customers):,}")
    print(f"  Brand tweets:    {len(brands):,}")

    # Resolve response_tweet_id: take the first ID if comma-separated
    customers["first_response_id"] = (
        customers["response_tweet_id"]
        .astype(str)
        .str.split(",")
        .str[0]
        .str.strip()
    )

    # Drop rows with no response
    customers = customers[
        customers["first_response_id"].notna()
        & (customers["first_response_id"] != "")
        & (customers["first_response_id"] != "nan")
    ]

    # Ensure tweet_id is string for joining
    brands["tweet_id"] = brands["tweet_id"].astype(str).str.strip()
    customers["first_response_id"] = customers["first_response_id"].astype(str).str.strip()

    # Join: customer tweet -> brand reply
    pairs = customers.merge(
        brands[["tweet_id", "text", "author_id"]],
        left_on="first_response_id",
        right_on="tweet_id",
        suffixes=("_customer", "_brand"),
    )

    # Build output dataframe
    # After merge with suffixes=("_customer", "_brand"):
    #   customer side: tweet_id_customer, text_customer, author_id_customer
    #   brand side:    tweet_id_brand, text_brand, author_id_brand
    pairs["customer_text"] = pairs["text_customer"].astype(str).apply(clean_text)
    pairs["brand_text"] = pairs["text_brand"].astype(str).apply(clean_text)
    pairs["brand_author"] = pairs["author_id_brand"]
    pairs["pair_id"] = (
        pairs["tweet_id_customer"].astype(str) + "_" + pairs["tweet_id_brand"].astype(str)
    )

    # Drop pairs where either side is too short after cleaning
    pairs = pairs[
        (pairs["customer_text"].str.len() >= MIN_TEXT_LEN)
        & (pairs["brand_text"].str.len() >= MIN_TEXT_LEN)
    ]

    # Select final columns
    result = pairs[["pair_id", "customer_text", "brand_text", "brand_author", "created_at"]].copy()

    # Drop any rows with NaN
    result = result.dropna()

    # Drop duplicate pair_ids (keep first)
    result = result.drop_duplicates(subset="pair_id")

    result = result.reset_index(drop=True)

    print(f"\nTotal conversation pairs: {len(result):,}")

    # Top-10 brands
    print("\nTop 10 brands by pair count:")
    top_brands = result["brand_author"].value_counts().head(10)
    for brand, count in top_brands.items():
        print(f"  {brand}: {count:,}")

    # Write outputs
    os.makedirs(OUT_DIR, exist_ok=True)

    result.to_csv(OUT_ALL, index=False)
    print(f"\nWrote all pairs to {OUT_ALL}")

    sample = result.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE)
    sample.to_csv(OUT_SAMPLE, index=False)
    print(f"Wrote {SAMPLE_SIZE:,} sampled pairs to {OUT_SAMPLE}")


if __name__ == "__main__":
    main()
