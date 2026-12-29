
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_groq import ChatGroq

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.rag_system import create_vector_database, ask_question


# ---------------- PROJECT SETTINGS ----------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FOLDER = PROJECT_ROOT / "data" / "processed"

load_dotenv(PROJECT_ROOT / ".env")

MODEL_NAME = "openai/gpt-oss-120b"

llm = ChatGroq(
    model=MODEL_NAME,
    temperature=0
)


def ask_llm(role, question, information):
    prompt = f"""
You are a professional retail business intelligence agent.

YOUR ROLE:
{role}

INFORMATION:
{information}

USER QUESTION:
{question}

Instructions:
- Use the supplied information.
- Do not invent figures, policies, or facts.
- Clearly explain your findings.
- Use PKR for revenue figures.
"""
    response = llm.invoke(prompt)
    return response.content


# ---------------- DATA ANALYST AGENT ----------------

def data_analyst_agent(question):
    sales = pd.read_csv(
        DATA_FOLDER / "product_sales_summary.csv"
    )

    monthly = pd.read_csv(
        DATA_FOLDER / "monthly_sales_summary.csv"
    )

    cities = pd.read_csv(
        DATA_FOLDER / "city_sales_summary.csv"
    )

    information = f"""
PRODUCT SALES:
{sales.to_string(index=False)}

MONTHLY SALES:
{monthly.to_string(index=False)}

CITY SALES:
{cities.to_string(index=False)}
"""

    return ask_llm(
        "Data Analyst Agent: Analyze sales, revenue, products, cities and trends.",
        question,
        information
    )


# ---------------- CLASSIFICATION AGENT ----------------

def classification_agent(question):
    defects = pd.read_csv(
        DATA_FOLDER / "product_defect_analysis.csv"
    )

    reviews = pd.read_csv(
        DATA_FOLDER / "classified_reviews.csv"
    )

    category_counts = (
        reviews["category"]
        .value_counts()
        .to_string()
    )

    information = f"""
PRODUCT DEFECT ANALYSIS:
{defects.to_string(index=False)}

REVIEW CATEGORY COUNTS:
{category_counts}

TOTAL CLASSIFIED REVIEWS: {len(reviews)}
"""

    return ask_llm(
        "Classification Agent: Analyze customer feedback and product complaints.",
        question,
        information
    )


# ---------------- KNOWLEDGE AGENT ----------------

def knowledge_agent(question, vector_db):
    return ask_question(vector_db, question)


# ---------------- RECOMMENDATION AGENT ----------------

def recommendation_agent(question, findings):
    return ask_llm(
        """
Recommendation Agent:
Combine the supplied business findings and suggest practical
improvements for retail management.

Prioritize recommendations using the evidence.
Do not invent company policies or claim unsupported causes.
""",
        question,
        findings
    )


# ---------------- MANAGER AGENT ----------------

def manager_agent(question, vector_db):
    print("\n[Manager Agent] Reviewing your question...")

    routing_prompt = f"""
Choose the most appropriate agent for this retail business question.

Return exactly ONE label:
SALES
CLASSIFICATION
KNOWLEDGE
RECOMMENDATION
COMBINED

Rules:
- Revenue, sales, top-selling products or cities: SALES
- Reviews, complaints or defective products: CLASSIFICATION
- Warranty, delivery, replacement or company policies: KNOWLEDGE
- Suggestions, improvements or management priorities: RECOMMENDATION
- Questions needing more than one of these areas: COMBINED

Question: {question}
"""

    route = llm.invoke(routing_prompt).content.strip().upper()

    if "COMBINED" in route:
        route = "COMBINED"
    elif "RECOMMENDATION" in route:
        route = "RECOMMENDATION"
    elif "CLASSIFICATION" in route:
        route = "CLASSIFICATION"
    elif "KNOWLEDGE" in route:
        route = "KNOWLEDGE"
    elif "SALES" in route:
        route = "SALES"
    else:
        route = "COMBINED"

    print(f"[Manager Agent] Assigned task: {route}")

    if route == "SALES":
        print("[Data Analyst Agent] Analyzing sales...")
        return data_analyst_agent(question)

    if route == "CLASSIFICATION":
        print("[Classification Agent] Analyzing reviews...")
        return classification_agent(question)

    if route == "KNOWLEDGE":
        print("[Knowledge Agent] Searching policy documents...")
        return knowledge_agent(question, vector_db)

    if route == "RECOMMENDATION":
        print("[Classification Agent] Gathering complaint evidence...")
        complaints = classification_agent(
            "Identify products with the highest defect complaint rates."
        )

        print("[Recommendation Agent] Preparing recommendations...")
        return recommendation_agent(question, complaints)

    # Combined task
    findings = []

    print("[Data Analyst Agent] Analyzing sales...")
    sales = data_analyst_agent(question)
    findings.append("SALES FINDINGS:\n" + str(sales))

    print("[Classification Agent] Analyzing customer complaints...")
    complaints = classification_agent(question)
    findings.append("CLASSIFICATION FINDINGS:\n" + str(complaints))

    policy_keywords = [
        "policy", "warranty", "delivery", "refund",
        "replacement", "repair", "return"
    ]

    if any(word in question.lower() for word in policy_keywords):
        print("[Knowledge Agent] Searching policy documents...")
        policy = knowledge_agent(question, vector_db)
        findings.append("POLICY FINDINGS:\n" + str(policy))

    print("[Recommendation Agent] Combining findings...")
    return recommendation_agent(
        question,
        "\n\n".join(findings)
    )


# ---------------- MAIN APPLICATION ----------------

if __name__ == "__main__":

    if not os.getenv("GROQ_API_KEY"):
        raise ValueError(
            "GROQ_API_KEY was not found in the project .env file."
        )

    print("=" * 55)
    print("       AI RETAIL INTELLIGENCE SYSTEM")
    print("              MULTI-AGENT AI")
    print("=" * 55)

    print("\n[System] Initializing policy knowledge database...")

    vector_db = create_vector_database()

    print("\n[System] All agents are ready!")
    print("Enter 'exit' to close the application.")

    while True:
        question = input("\nAsk your retail business question: ").strip()

        if question.lower() == "exit":
            print("\nMulti-Agent System closed.")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:
            answer = manager_agent(question, vector_db)

            print("\n" + "=" * 55)
            print("FINAL BUSINESS INTELLIGENCE REPORT")
            print("=" * 55)
            print(answer)
            print("=" * 55)

        except Exception as error:
            print("\nAn error occurred:", error)
