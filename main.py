"""
Advanced PDF Retrieval-Augmented Generation (RAG) System using Gemini

This script builds a RAG pipeline that:
1. Loads a PDF document
2. Splits the document into semantic chunks
3. Converts chunks into vector embeddings
4. Stores embeddings in a Chroma vector database
5. Retrieves relevant chunks when a user asks a question
6. Uses Google's Gemini model to generate answers based only on retrieved context
"""

# IMPORT REQUIRED LIBRARIES


import os
from dotenv import load_dotenv

# PDF loader
from langchain_community.document_loaders import PyPDFLoader

# Text splitter for chunking documents
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Vector database
from langchain_community.vectorstores import Chroma

# Embedding model
from langchain_huggingface import HuggingFaceEmbeddings

# Gemini LLM integration
from langchain_google_genai import ChatGoogleGenerativeAI

# Prompt templating
from langchain_core.prompts import PromptTemplate



# ENVIRONMENT CONFIGURATION
# Load environment variables (e.g., GOOGLE_API_KEY)
load_dotenv()

# Path to the PDF file used for knowledge retrieval
PDF_PATH = "ITI_AgenticAI_Final.pdf"

# Directory where the vector database will be stored
CHROMA_DIR = "chroma_db"




# MODEL CONFIGURATION
# Gemini model used for answering questions
LLM_MODEL = "gemini-flash-lite-latest"



# LOAD PDF DOCUMENT
def load_documents():
    """
    Loads the PDF file and converts each page into a LangChain document object.

    Returns:
        List[Document]: List of document objects representing each page.
    """

    loader = PyPDFLoader(PDF_PATH)

    # Load pages
    docs = loader.load()

    print(f"\nLoaded {len(docs)} pages")

    return docs



# DOCUMENT CHUNKING
def split_documents(documents):
    """
    Splits large documents into smaller chunks for better retrieval accuracy.

    Why chunking?
    - Embedding models work better with smaller text segments.
    - Improves semantic search precision.

    Parameters:
        documents (list): Raw documents loaded from the PDF.

    Returns:
        List[Document]: List of smaller document chunks.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,     # Maximum characters per chunk
        chunk_overlap=150   # Overlap to preserve context between chunks
    )

    chunks = splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks")

    return chunks



# EMBEDDING MODEL
def get_embeddings():
    """
    Loads a HuggingFace sentence embedding model.

    Embeddings convert text into numerical vectors that capture semantic meaning.

    These vectors allow similarity search inside the vector database.
    """

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )



# VECTOR DATABASE (CHROMA)
def get_vectorstore(chunks, embeddings):
    """
    Creates or loads a Chroma vector database.

    If a database already exists:
        it loads the existing database.

    If not:
        it creates a new one from document chunks.

    Parameters:
        chunks: Split document segments
        embeddings: Embedding model

    Returns:
        Chroma vector store
    """

    if os.path.exists(CHROMA_DIR):

        print("Loading existing Chroma DB...")

        return Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=embeddings
        )

    print("Creating new Chroma DB...")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )

    return vectorstore



# RETRIEVER CONFIGURATION
def get_retriever(vectorstore):
    """
    Creates a retriever that searches the vector database.

    Using MMR (Maximum Marginal Relevance):
    - Balances relevance and diversity
    - Prevents retrieving very similar chunks

    Parameters:
        vectorstore: Chroma vector database

    Returns:
        Retriever object
    """

    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 8,        # Number of results returned
            "fetch_k": 30  # Initial candidate pool before filtering
        }
    )



# LOAD GEMINI LLM
def get_llm():
    """
    Initializes the Gemini language model.

    Temperature controls randomness:
    - Lower value → more deterministic answers
    """

    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        temperature=0.2
    )



# QUERY REWRITING PROMPT
QUERY_REWRITE_PROMPT = PromptTemplate(
    input_variables=["question"],
    template="""
Rewrite the user's question to make it clearer and more precise
for searching inside a technical document.

Only return the improved search query.

Question:
{question}
"""
)


def rewrite_query(llm, question):
    """
    Improves the user's question before performing retrieval.

    This increases retrieval accuracy by:
    - Removing ambiguity
    - Making the query more descriptive

    Returns:
        Improved search query
    """

    prompt = QUERY_REWRITE_PROMPT.format(question=question)

    response = llm.invoke(prompt)

    return response.content.strip()



# CONTEXT BUILDER
def build_context(docs, max_chars=4000):
    """
    Builds the final context passed to the LLM.

    Limits context size to avoid exceeding model token limits.

    Also extracts source page numbers.

    Returns:
        context (str)
        sources (list)
    """

    context = ""
    sources = []

    for doc in docs:
        text = doc.page_content

        if len(context) + len(text) > max_chars:
            break

        context += text + "\n\n"

        page = doc.metadata.get("page", "N/A")
        sources.append(f"Page {page}")

    return context, sources



# MAIN RAG PROMPT
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are an expert AI assistant answering questions from a document.

Rules:
- Use ONLY the provided context.
- If the answer is not present say:
  "The document does not contain this information."
- Be concise but informative.
- When possible reference the section meaningfully.

Context:
{context}

Question:
{question}

Answer:
"""
)



# RAG SYSTEM CLASS
class GeminiRAG:
    """
    Main class responsible for managing the entire RAG pipeline.
    """

    def __init__(self):

        # Step 1: Load PDF
        docs = load_documents()

        # Step 2: Split documents into chunks
        chunks = split_documents(docs)

        # Step 3: Load embedding model
        embeddings = get_embeddings()

        # Step 4: Create or load vector database
        vectorstore = get_vectorstore(chunks, embeddings)

        # Step 5: Create retriever
        self.retriever = get_retriever(vectorstore)

        # Step 6: Initialize Gemini model
        self.llm = get_llm()


    def ask(self, question):
        """
        Main query pipeline.

        Steps:
        1. Rewrite query
        2. Retrieve relevant chunks
        3. Build context
        4. Generate answer
        """

        # Step 1 — Rewrite query
        improved_query = rewrite_query(self.llm, question)

        print("\nImproved query:", improved_query)

        # Step 2 — Retrieve documents
        retrieved_docs = self.retriever.invoke(improved_query)

        print(f"\nRetrieved {len(retrieved_docs)} chunks")

        # Step 3 — Build context safely
        context, sources = build_context(retrieved_docs)

        # Step 4 — Build final prompt
        prompt = RAG_PROMPT.format(
            context=context,
            question=question
        )

        # Step 5 — Generate answer using Gemini
        response = self.llm.invoke(prompt)

        return response.content, sources



# CLI INTERFACE
def main():
    """
    Command-line interface allowing users to ask questions interactively.
    """

    print("Advanced Gemini PDF RAG System")
    print("==============================")

    rag = GeminiRAG()

    print("\nAsk questions about the PDF.")
    print("Type 'exit' to quit.\n")

    while True:

        query = input("Your question: ")

        if query.lower() in ["exit", "quit"]:
            print("\nGoodbye.")
            break

        answer, sources = rag.ask(query)

        print("\nAnswer:\n")
        print(answer)

        print("\nSources:")
        print(", ".join(sources))
        print()



# ENTRY POINT
if __name__ == "__main__":
    main()