
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FOLDER = PROJECT_ROOT / "data" / "processed"


def test_processed_files_exist():
    required_files = [
        "cleaned_orders.csv",
        "cleaned_products.csv",
        "cleaned_reviews.csv",
        "classified_reviews.csv",
        "product_sales_summary.csv",
        "monthly_sales_summary.csv",
        "city_sales_summary.csv",
        "product_defect_analysis.csv",
    ]

    for filename in required_files:
        assert (DATA_FOLDER / filename).exists(), f"Missing file: {filename}"


def test_orders_data():
    orders = pd.read_csv(DATA_FOLDER / "cleaned_orders.csv")

    assert len(orders) == 5000
    assert not orders.empty


def test_classified_reviews():
    reviews = pd.read_csv(DATA_FOLDER / "classified_reviews.csv")

    expected_categories = {
        "Delivery",
        "Product Defect",
        "Billing",
        "Order Fulfillment",
        "Positive Feedback",
    }

    assert len(reviews) == 1200
    assert set(reviews["category"].unique()).issubset(expected_categories)


def test_product_sales_data():
    sales = pd.read_csv(DATA_FOLDER / "product_sales_summary.csv")

    assert not sales.empty
    assert "net_revenue" in sales.columns
    assert (sales["net_revenue"] >= 0).all()
