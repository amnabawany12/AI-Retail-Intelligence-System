
import shutil
from pathlib import Path

from dotenv import load_dotenv
from fastembed import TextEmbedding
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS_FOLDER = PROJECT_ROOT / "documents"
VECTOR_DB_FOLDER = PROJECT_ROOT / "data" / "chroma_db"

load_dotenv(PROJECT_ROOT / ".env")


class FastEmbedWrapper(Embeddings):
    def __init__(self):
        self.model = TextEmbedding(
            model_name="BAAI/bge-small-en-v1.5"
        )

    def embed_documents(self, texts):
        vectors = self.model.embed(texts)
        return [vector.tolist() for vector in vectors]

    def embed_query(self, text):
        vector = next(self.model.query_embed(text))
        return vector.tolist()


def load_documents():
    documents = []

    for file_path in DOCUMENTS_FOLDER.glob("*.txt"):
        content = file_path.read_text(encoding="utf-8").strip()

        if content:
            documents.append(
                Document(
                    page_content=content,
                    metadata={"source": file_path.name}
                )
            )

    if not documents:
        raise ValueError("No policy documents found.")

    print(f"Loaded {len(documents)} policy documents.")
    return documents


def create_vector_database():
    documents = load_documents()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} document chunks.")

    embeddings = FastEmbedWrapper()

    # Rebuild the generated database from the current policy files.
    if VECTOR_DB_FOLDER.exists():
        shutil.rmtree(VECTOR_DB_FOLDER)

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(VECTOR_DB_FOLDER),
        collection_name="retail_policies"
    )

    print("Vector database created successfully.")
    return vector_db


def ask_question(vector_db, question):
    results = vector_db.similarity_search(question, k=3)

    if not results:
        return "The provided policy documents do not contain sufficient information."

    context = "\n\n".join(
        f"Source: {doc.metadata.get('source', 'Unknown')}\n"
        f"{doc.page_content}"
        for doc in results
    )

    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0
    )

    prompt = f"""
You are a retail company policy assistant.

Answer using ONLY the supplied policy context.
Never invent or assume policy information.
If the context does not contain enough information, say so clearly.

Include the relevant source filenames in your answer.

POLICY CONTEXT:
{context}

QUESTION:
{question}
"""

    response = llm.invoke(prompt)
    return response.content


if __name__ == "__main__":
    vector_db = create_vector_database()

    print("\nRetail Policy Assistant is ready!")
    print("Type 'exit' to stop.")

    while True:
        question = input("\nEnter a policy question: ")

        if question.lower().strip() == "exit":
            break

        answer = ask_question(vector_db, question)

        print("\nAnswer:\n")
        print(answer)
