
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FOLDER = PROJECT_ROOT / "data" / "processed"
OUTPUT_FOLDER = PROJECT_ROOT / "visualizations"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

# Load cleaned datasets
orders = pd.read_csv(DATA_FOLDER / "cleaned_orders.csv")
products = pd.read_csv(DATA_FOLDER / "cleaned_products.csv")

orders["order_date"] = pd.to_datetime(orders["order_date"])

# Merge product prices into orders
sales = orders.merge(
    products[["product_id", "product_name", "category", "price_pkr"]],
    on="product_id",
    how="left",
    validate="many_to_one"
)

# Check for missing product prices
if sales["price_pkr"].isna().any():
    raise ValueError("Some orders have no matching product price.")

# Calculate revenue
sales["gross_revenue"] = (
    sales["units"] * sales["price_pkr"]
)

sales["discount_amount"] = (
    sales["gross_revenue"] *
    sales["discount_pct"] / 100
)

sales["net_revenue"] = (
    sales["gross_revenue"] - sales["discount_amount"]
)

# Business overview
print("\n========== BUSINESS OVERVIEW ==========")

print("Total orders:", sales["order_id"].nunique())
print("Total units sold:", sales["units"].sum())

print("Gross revenue:",
      round(sales["gross_revenue"].sum(), 2), "PKR")

print("Discount amount:",
      round(sales["discount_amount"].sum(), 2), "PKR")

print("Net revenue:",
      round(sales["net_revenue"].sum(), 2), "PKR")

# Top-performing products
product_sales = (
    sales.groupby(["product_id", "product_name"])
    .agg(
        units_sold=("units", "sum"),
        gross_revenue=("gross_revenue", "sum"),
        net_revenue=("net_revenue", "sum")
    )
    .reset_index()
    .sort_values("net_revenue", ascending=False)
)

print("\n========== TOP PRODUCTS ==========")
print(product_sales.to_string(index=False))

product_sales.to_csv(
    DATA_FOLDER / "product_sales_summary.csv",
    index=False
)

# Monthly sales trends
sales["month"] = sales["order_date"].dt.to_period("M").astype(str)

monthly_sales = (
    sales.groupby("month")
    .agg(
        orders=("order_id", "nunique"),
        revenue=("net_revenue", "sum")
    )
    .reset_index()
)

print("\n========== MONTHLY SALES ==========")
print(monthly_sales.to_string(index=False))

monthly_sales.to_csv(
    DATA_FOLDER / "monthly_sales_summary.csv",
    index=False
)

# City sales
city_sales = (
    sales.groupby("city")["net_revenue"]
    .sum()
    .sort_values(ascending=False)
)

print("\n========== SALES BY CITY ==========")
print(city_sales.to_string())

city_sales.to_csv(
    DATA_FOLDER / "city_sales_summary.csv"
)

# Product revenue chart
plt.figure(figsize=(12, 6))

sns.barplot(
    data=product_sales,
    x="product_name",
    y="net_revenue"
)

plt.title("Net Revenue by Product")
plt.xlabel("Product")
plt.ylabel("Revenue (PKR)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    OUTPUT_FOLDER / "product_revenue.png",
    dpi=300
)

plt.close()

# Monthly sales chart
plt.figure(figsize=(10, 5))

sns.lineplot(
    data=monthly_sales,
    x="month",
    y="revenue",
    marker="o"
)

plt.title("Monthly Net Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue (PKR)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    OUTPUT_FOLDER / "monthly_sales_trend.png",
    dpi=300
)

plt.close()

# Save complete sales data
sales.to_csv(
    DATA_FOLDER / "sales_with_revenue.csv",
    index=False
)

print("\n========== SALES ANALYSIS COMPLETE ==========")
print("CSV summaries saved in data/processed/")
print("Charts saved in visualizations/")
