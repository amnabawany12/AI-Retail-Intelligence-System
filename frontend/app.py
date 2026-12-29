
import streamlit as st
import pandas as pd
import plotly.express as px
import sys
from pathlib import Path

# ==================================================
# PROJECT SETTINGS AND AGENT CONNECTION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

sys.path.insert(0, str(ROOT / "src"))

from agents.multi_agent_system import (
    manager_agent,
    create_vector_database
)

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Retail Intelligence",
    page_icon="📊",
    layout="wide"
)

# ==================================================
# DESIGN
# ==================================================

st.markdown("""
<style>
    .stApp {
        background: #F5F7FB;
        color: #14213D;
    }

    section[data-testid="stSidebar"] {
        background: #14213D;
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF !important;
    }

    .block-container {
        padding: 2rem 3rem;
        max-width: 1600px;
    }

    .main-title {
        font-size: 36px;
        font-weight: 800;
        color: #14213D;
    }

    .subtitle {
        font-size: 16px;
        color: #52647A;
        margin-bottom: 28px;
    }

    h1, h2, h3 {
        color: #14213D !important;
    }

    p, label {
        color: #263B53;
    }

    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #DCE4EF;
        padding: 20px;
        border-radius: 14px;
    }

    [data-testid="stMetricLabel"] {
        color: #52647A !important;
        font-size: 14px;
    }

    [data-testid="stMetricValue"] {
        color: #176B9A !important;
        font-size: 26px;
        font-weight: 800;
    }

    [data-testid="stChatMessage"] {
        background: #FFFFFF;
        border: 1px solid #E1E7F0;
        border-radius: 12px;
    }

    hr {
        border-color: #DCE4EF;
    }
</style>
""", unsafe_allow_html=True)

# ==================================================
# LOAD DATA
# ==================================================

@st.cache_data
def load_csv(filename):
    path = DATA / filename

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()


products = load_csv("product_sales_summary.csv")
monthly = load_csv("monthly_sales_summary.csv")
cities = load_csv("city_sales_summary.csv")
defects = load_csv("product_defect_analysis.csv")
reviews = load_csv("classified_reviews.csv")


# ==================================================
# CHART STYLING
# ==================================================

def style_chart(fig):
    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Arial",
            color="#14213D",
            size=13
        ),
        margin=dict(l=20, r=20, t=50, b=20)
    )

    fig.update_xaxes(
        showgrid=False,
        tickfont=dict(color="#52647A")
    )

    fig.update_yaxes(
        gridcolor="#E8EDF4",
        tickfont=dict(color="#52647A")
    )

    return fig


# ==================================================
# INITIALIZE RAG DATABASE FOR AI ASSISTANT
# ==================================================

@st.cache_resource
def get_vector_db():
    return create_vector_database()


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.markdown(
    "<h2 style='color:white;'>RETAIL INTELLIGENCE</h2>",
    unsafe_allow_html=True
)

st.sidebar.markdown(
    "<p style='color:#B9C9DA;'>Business Analytics Platform</p>",
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Sales Analytics",
        "Customer Reviews",
        "Product Quality",
        "AI Business Assistant"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Pakistan Retail Market")
st.sidebar.caption("Currency: PKR")


# ==================================================
# HEADER
# ==================================================

st.markdown(
    '<div class="main-title">Retail Intelligence Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Business performance, customer insights and product quality</div>',
    unsafe_allow_html=True
)


# ==================================================
# OVERVIEW
# ==================================================

if page == "Overview":

    st.header("Business Overview")

    revenue = (
        products["net_revenue"].sum()
        if not products.empty else 0
    )

    units = (
        products["units_sold"].sum()
        if not products.empty else 0
    )

    review_count = len(reviews)

    top_product = (
        products.loc[
            products["net_revenue"].idxmax(),
            "product_name"
        ]
        if not products.empty else "N/A"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("NET REVENUE", f"PKR {revenue:,.0f}")
    c2.metric("UNITS SOLD", f"{units:,.0f}")
    c3.metric("CUSTOMER REVIEWS", f"{review_count:,}")
    c4.metric("TOP REVENUE PRODUCT", top_product)

    st.markdown("---")

    st.subheader("Revenue by Product")

    if not products.empty:

        chart = px.bar(
            products.sort_values(
                "net_revenue",
                ascending=True
            ),
            x="net_revenue",
            y="product_name",
            orientation="h",
            labels={
                "net_revenue": "Net Revenue (PKR)",
                "product_name": "Product"
            },
            color_discrete_sequence=["#2786B8"]
        )

        chart.update_traces(
            texttemplate="%{x:,.0f}",
            textposition="outside"
        )

        st.plotly_chart(
            style_chart(chart),
            use_container_width=True
        )

    st.subheader("Products Requiring Quality Attention")

    if not defects.empty:
        st.dataframe(
            defects.sort_values(
                "defect_complaint_rate_pct",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )


# ==================================================
# SALES ANALYTICS
# ==================================================

elif page == "Sales Analytics":

    st.header("Sales Analytics")

    if not monthly.empty:

        st.subheader("Monthly Net Revenue")

        chart = px.line(
            monthly,
            x="month",
            y="net_revenue",
            markers=True,
            labels={
                "month": "Month",
                "net_revenue": "Net Revenue (PKR)"
            }
        )

        chart.update_traces(
            line=dict(color="#168AAD", width=3),
            marker=dict(size=9)
        )

        st.plotly_chart(
            style_chart(chart),
            use_container_width=True
        )

    if not cities.empty:

        st.subheader("Revenue by City")

        chart = px.bar(
            cities.sort_values(
                "net_revenue",
                ascending=False
            ),
            x="city",
            y="net_revenue",
            text_auto=".2s",
            labels={
                "city": "City",
                "net_revenue": "Net Revenue (PKR)"
            },
            color_discrete_sequence=["#2786B8"]
        )

        st.plotly_chart(
            style_chart(chart),
            use_container_width=True
        )

    if not products.empty:

        st.subheader("Product Sales Details")

        st.dataframe(
            products,
            use_container_width=True,
            hide_index=True
        )


# ==================================================
# CUSTOMER REVIEWS
# ==================================================

elif page == "Customer Reviews":

    st.header("Customer Review Analysis")

    if not reviews.empty and "category" in reviews.columns:

        counts = (
            reviews["category"]
            .value_counts()
            .rename_axis("Category")
            .reset_index(name="Reviews")
        )

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Review Categories")

            chart = px.pie(
                counts,
                names="Category",
                values="Reviews",
                hole=0.55,
                color_discrete_sequence=[
                    "#168AAD",
                    "#277DA1",
                    "#48CAE4",
                    "#4361EE",
                    "#90E0EF"
                ]
            )

            chart.update_layout(
                paper_bgcolor="#FFFFFF",
                font=dict(color="#14213D")
            )

            st.plotly_chart(
                chart,
                use_container_width=True
            )

        with col2:

            st.subheader("Category Summary")

            st.dataframe(
                counts,
                use_container_width=True,
                hide_index=True
            )

        st.markdown("---")

        st.subheader("Review Records")

        category = st.selectbox(
            "Filter reviews",
            ["All"] + sorted(
                reviews["category"].dropna().unique().tolist()
            )
        )

        filtered = reviews.copy()

        if category != "All":
            filtered = filtered[
                filtered["category"] == category
            ]

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("Review data is unavailable.")


# ==================================================
# PRODUCT QUALITY
# ==================================================

elif page == "Product Quality":

    st.header("Product Quality Analysis")

    if not defects.empty:

        defects_sorted = defects.sort_values(
            "defect_complaint_rate_pct",
            ascending=False
        )

        st.subheader("Defect Complaint Rate by Product")

        chart = px.bar(
            defects_sorted,
            x="product_name",
            y="defect_complaint_rate_pct",
            text="defect_complaint_rate_pct",
            labels={
                "product_name": "Product",
                "defect_complaint_rate_pct":
                    "Defect Complaint Rate (%)"
            },
            color_discrete_sequence=["#2786B8"]
        )

        chart.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        st.plotly_chart(
            style_chart(chart),
            use_container_width=True
        )

        st.subheader("Detailed Quality Data")

        st.dataframe(
            defects_sorted,
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "Defect complaint rate represents the percentage of customer "
            "reviews classified as Product Defect for each product. "
            "It is not the percentage of defective units sold."
        )

    else:
        st.warning("Product quality data is unavailable.")


# ==================================================
# AI BUSINESS ASSISTANT
# ==================================================

elif page == "AI Business Assistant":

    st.header("AI Business Assistant")

    st.markdown(
        "Ask questions about sales, customer complaints, "
        "product quality, warranty policies and business decisions."
    )

    st.info(
        "Your questions are handled by the existing multi-agent "
        "system and policy knowledge database."
    )

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display previous messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Clear conversation
    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

    # User input
    question = st.chat_input(
        "Ask your retail business question..."
    )

    if question:

        # Display user message
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        # Generate AI response
        with st.chat_message("assistant"):

            with st.spinner(
                "AI agents are analyzing your question..."
            ):

                try:
                    vector_db = get_vector_db()

                    answer = manager_agent(
                        question,
                        vector_db
                    )

                    answer = str(answer)

                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as error:

                    error_message = (
                        f"Unable to generate a response: {error}"
                    )

                    st.error(error_message)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_message
                    })


# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.markdown(
    "<p style='text-align:center;color:#52647A;'>"
    "AI Retail Intelligence System | 2026"
    "</p>",
    unsafe_allow_html=True
)
