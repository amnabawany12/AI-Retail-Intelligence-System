
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FOLDER = PROJECT_ROOT / "data" / "processed"
OUTPUT_FOLDER = PROJECT_ROOT / "visualizations"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

# Load datasets
reviews = pd.read_csv(DATA_FOLDER / "cleaned_reviews.csv")
orders = pd.read_csv(DATA_FOLDER / "cleaned_orders.csv")
products = pd.read_csv(DATA_FOLDER / "cleaned_products.csv")

# Classification function
def classify_review(review):

    text = str(review).lower()

    # Product Defect
    defect_keywords = [
        "cracked",
        "switching off",
        "power button",
        "broken",
        "overheats",
        "stopped working",
        "defective",
        "damaged",
        "not working"
    ]

    # Delivery
    delivery_keywords = [
        "tracking",
        "arrived three days late",
        "late",
        "postponed",
        "courier",
        "wrong address",
        "delivery"
    ]

    # Billing
    billing_keywords = [
        "charged",
        "refund",
        "invoice",
        "discount was not applied",
        "billing",
        "additional fee"
    ]

    # Order Fulfillment
    fulfillment_keywords = [
        "missing",
        "empty",
        "different colour",
        "wrong product",
        "incorrect item",
        "part of my order"
    ]

    # Positive Feedback
    positive_keywords = [
        "perfectly",
        "great value",
        "excellent",
        "very satisfied",
        "purchase again"
    ]

    if any(word in text for word in defect_keywords):
        return "Product Defect"

    elif any(word in text for word in delivery_keywords):
        return "Delivery"

    elif any(word in text for word in billing_keywords):
        return "Billing"

    elif any(word in text for word in fulfillment_keywords):
        return "Order Fulfillment"

    elif any(word in text for word in positive_keywords):
        return "Positive Feedback"

    return "Uncategorized"


# Classify all reviews
reviews["category"] = reviews["review_text"].apply(
    classify_review
)

# Connect reviews to orders and products
classified = reviews.merge(
    orders[["order_id", "product_id"]],
    on="order_id",
    how="left"
)

classified = classified.merge(
    products[["product_id", "product_name"]],
    on="product_id",
    how="left"
)

# Save classified reviews
classified.to_csv(
    DATA_FOLDER / "classified_reviews.csv",
    index=False
)

# Category summary
category_summary = (
    classified["category"]
    .value_counts()
    .reindex([
        "Delivery",
        "Product Defect",
        "Billing",
        "Order Fulfillment",
        "Positive Feedback",
        "Uncategorized"
    ], fill_value=0)
)

print("\n========== REVIEW CLASSIFICATION ==========")
print(category_summary)

print("\nTotal reviews:", len(classified))

print(
    "Uncategorized reviews:",
    (classified["category"] == "Uncategorized").sum()
)

# Category distribution chart
plt.figure(figsize=(10, 6))

sns.countplot(
    data=classified,
    x="category",
    order=[
        "Delivery",
        "Product Defect",
        "Billing",
        "Order Fulfillment",
        "Positive Feedback"
    ]
)

plt.title("Customer Review Category Distribution")
plt.xlabel("Review Category")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=25)
plt.tight_layout()

plt.savefig(
    OUTPUT_FOLDER / "review_category_distribution.png",
    dpi=300
)

plt.close()

# Product defect analysis
defect_reviews = classified[
    classified["category"] == "Product Defect"
].copy()

product_reviews = classified.dropna(
    subset=["product_name"]
)

total_reviews = (
    product_reviews.groupby("product_name")
    .size()
)

defect_counts = (
    defect_reviews.dropna(subset=["product_name"])
    .groupby("product_name")
    .size()
)

defect_analysis = pd.DataFrame({
    "total_reviews": total_reviews,
    "defect_complaints": defect_counts
}).fillna(0)

defect_analysis["defect_complaints"] = (
    defect_analysis["defect_complaints"].astype(int)
)

defect_analysis["defect_complaint_rate_pct"] = (
    defect_analysis["defect_complaints"] /
    defect_analysis["total_reviews"] * 100
).round(2)

defect_analysis = defect_analysis.sort_values(
    "defect_complaint_rate_pct",
    ascending=False
)

print("\n========== PRODUCT DEFECT ANALYSIS ==========")
print(defect_analysis.to_string())

defect_analysis.to_csv(
    DATA_FOLDER / "product_defect_analysis.csv"
)

# Defect complaint visualization
plt.figure(figsize=(12, 6))

sns.barplot(
    data=defect_analysis.reset_index(),
    x="product_name",
    y="defect_complaint_rate_pct"
)

plt.title("Product Defect Complaint Rates")
plt.xlabel("Product")
plt.ylabel("Defect Complaint Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    OUTPUT_FOLDER / "product_defect_rates.png",
    dpi=300
)

plt.close()

print("\n========== CLASSIFICATION COMPLETE ==========")
print("Classified reviews saved.")
print("Defect analysis saved.")
print("Visualizations saved.")
