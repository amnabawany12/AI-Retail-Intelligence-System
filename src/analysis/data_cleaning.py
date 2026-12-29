
import pandas as pd
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FOLDER = PROJECT_ROOT / "data" / "raw"
PROCESSED_FOLDER = PROJECT_ROOT / "data" / "processed"

PROCESSED_FOLDER.mkdir(parents=True, exist_ok=True)

# Load datasets
orders = pd.read_csv(RAW_FOLDER / "orders.csv")
products = pd.read_csv(RAW_FOLDER / "products.csv")
reviews = pd.read_csv(RAW_FOLDER / "reviews.csv")

print("\n========== ORIGINAL DATA ==========")
print("Orders:", orders.shape)
print("Products:", products.shape)
print("Reviews:", reviews.shape)

# Remove duplicate records
orders = orders.drop_duplicates()
products = products.drop_duplicates()
reviews = reviews.drop_duplicates()

# Clean orders
orders["order_date"] = pd.to_datetime(
    orders["order_date"], errors="coerce"
)

orders = orders.dropna(
    subset=["order_id", "order_date", "product_id", "units"]
)

orders = orders[
    (orders["units"] > 0) &
    (orders["discount_pct"].between(0, 100))
]

# Clean products
products = products.dropna(
    subset=["product_id", "product_name", "price_pkr"]
)

products = products[products["price_pkr"] > 0]

# Clean reviews
reviews = reviews.dropna(
    subset=["review_id", "order_id", "review_text"]
)

reviews["review_text"] = reviews["review_text"].astype(str).str.strip()
reviews = reviews[reviews["review_text"] != ""]

# Save cleaned datasets
orders.to_csv(
    PROCESSED_FOLDER / "cleaned_orders.csv", index=False
)

products.to_csv(
    PROCESSED_FOLDER / "cleaned_products.csv", index=False
)

reviews.to_csv(
    PROCESSED_FOLDER / "cleaned_reviews.csv", index=False
)

print("\n========== CLEANING COMPLETE ==========")
print("Cleaned orders:", orders.shape)
print("Cleaned products:", products.shape)
print("Cleaned reviews:", reviews.shape)

print("\nCleaned files saved in data/processed/")
