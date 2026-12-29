
# AI Retail Intelligence System

An AI-powered retail business intelligence system designed to analyze sales, understand customer feedback, investigate product complaints, and answer business policy questions.

## Features

### 1. Data Analysis
- Cleans and processes retail datasets.
- Analyzes sales and revenue.
- Compares product and city performance.
- Tracks monthly revenue trends.

### 2. Customer Review Classification

Classifies 1,200 customer reviews into five categories:
- Delivery
- Product Defect
- Billing
- Order Fulfillment
- Positive Feedback

The classifier uses keyword-based rules.

### 3. Product Quality Analysis
- Identifies products with higher defect complaint rates.
- Compares complaint patterns across products.
- Displays results through charts and tables.

Note: Defect complaint rates represent the percentage of reviews classified as Product Defect for each product. They do not represent the percentage of defective units sold.

### 4. Retrieval-Augmented Generation (RAG)
- Loads company policy documents.
- Splits documents into searchable chunks.
- Stores embeddings in ChromaDB.
- Retrieves relevant information to answer policy questions.
- Provides source document references.

### 5. Multi-Agent AI System

The system includes five agents:

- **Manager Agent:** Routes questions to the appropriate agent.
- **Data Analyst Agent:** Analyzes sales and revenue.
- **Classification Agent:** Analyzes customer reviews and complaints.
- **Knowledge Agent:** Retrieves information from policy documents.
- **Recommendation Agent:** Combines findings into business recommendations.

### 6. Streamlit Dashboard

The dashboard includes:
- Business Overview
- Sales Analytics
- Customer Reviews
- Product Quality
- AI Business Assistant

## Technologies Used

- Python
- Pandas
- Streamlit
- Plotly
- Groq API
- LangChain
- ChromaDB
- FastEmbed
- Retrieval-Augmented Generation (RAG)
- Multi-Agent AI

## Project Structure

```text
AI_Retail_Intelligence_System/
├── data/
│   ├── raw/
│   ├── processed/
│   └── chroma_db/
├── documents/
├── src/
│   ├── agents/
│   ├── rag/
│   ├── analysis/
│   └── classification/
├── visualizations/
├── frontend/
├── tests/
├── .github/
├── requirements.txt
└── README.md
```

## Installation

### 1. Download the project

Download the project ZIP from GitHub and extract it, or open the project folder if you already have it locally.

### 2. Open the project directory

```bash
cd AI_Retail_Intelligence_System
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment on Windows

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Keep your API key private. Never upload your `.env` file to GitHub.

## Run the Application

Start the Streamlit dashboard:

```bash
streamlit run frontend/app.py
```

## Data and Policy Limitations

- Review classification is keyword-based and may not understand every review correctly.
- Defect complaint rates are calculated from classified customer reviews.
- Policy answers are limited to the information contained in the supplied policy documents.
- Recommendations depend on the available dataset and retrieved information.

## Project Goal

To demonstrate how data analysis, customer feedback classification, RAG, and multi-agent AI can work together to support retail business intelligence and management decisions.
