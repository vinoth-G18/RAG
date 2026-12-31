
# ==========================================
# 1. IMPORTS
# ==========================================

import os
import chromadb
import numpy as np

from pathlib import Path
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
from ollama import chat

from langchain_community.document_loaders import (
    DirectoryLoader,
    CSVLoader
)


# ==========================================
# 2. FAQ HELPER FUNCTION
# ==========================================

def get_faq_field(document, field_name):

    for line in document.page_content.splitlines():

        prefix = field_name + ":"

        if line.startswith(prefix):
            return line.split(":", 1)[1].strip()

    return ""


# ==========================================
# 3. EMBEDDING MANAGER
# ==========================================

class EmbeddingManager:

    def __init__(self, model_name="all-MiniLM-L6-v2"):

        self.model_name = model_name
        self.model = None

        self._load_model()

    def _load_model(self):

        try:
            print(f"Loading embedding model: {self.model_name}")

            self.model = SentenceTransformer(self.model_name)

            print(
                "Embedding model loaded successfully.",
                "Dimensions:",
                self.model.get_sentence_embedding_dimension()
            )

        except Exception as e:
            print("Error loading embedding model:", e)
            raise

    def generate_embedding(self, texts: List[str]) -> np.ndarray:

        if self.model is None:
            raise RuntimeError("Embedding model not loaded")

        print(f"Generating embeddings for {len(texts)} texts...")

        embeddings = self.model.encode(
            texts,
            show_progress_bar=True
        )

        print("Embedding shape:", embeddings.shape)

        return embeddings


# ==========================================
# 4. VECTOR STORE
# ==========================================

class VectorStore:

    def __init__(
        self,
        collection_name="paypal_faq_cosine_v2",
        persist_directory=None
    ):

        self.collection_name = collection_name

        base_dir = Path(__file__).resolve().parent

        if persist_directory is None:
            persist_directory = (
                base_dir / "data" / "vector_store"
            )

        self.persist_directory = str(persist_directory)

        self.client = None
        self.collection = None

        self._initialize_store()

    def _initialize_store(self):

        try:

            os.makedirs(
                self.persist_directory,
                exist_ok=True
            )

            self.client = chromadb.PersistentClient(
                path=self.persist_directory
            )

            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={
                    "description": "PayPal FAQ database"
                },
                configuration={
                    "hnsw": {
                        "space": "cosine"
                    }
                }
            )

            print("Vector store initialized")
            print("Collection:", self.collection_name)
            print("Existing records:", self.collection.count())

        except Exception as e:

            print("Error initializing vector store:", e)
            raise

    def add_documents(
        self,
        documents: List[Any],
        embeddings: np.ndarray
    ):

        if len(documents) != len(embeddings):

            raise ValueError(
                "Number of documents must match embeddings"
            )

        ids = []
        metadatas = []
        documents_text = []
        embeddings_list = []

        for doc, embedding in zip(documents, embeddings):

            # Extract FAQ fields
            faq_id = get_faq_field(doc, "id")
            category = get_faq_field(doc, "category")
            question = get_faq_field(doc, "user_query")
            solution = get_faq_field(doc, "official_solution")

            if not faq_id or not question or not solution:
                raise ValueError(
                    "An FAQ record is missing required fields"
                )

            # Use original FAQ ID
            ids.append(faq_id)

            # Prepare metadata
            metadata = dict(doc.metadata)

            metadata["faq_id"] = faq_id
            metadata["category"] = category
            metadata["user_query"] = question
            metadata["official_solution"] = solution

            metadatas.append(metadata)

            # Store complete FAQ text
            documents_text.append(doc.page_content)

            # Store corresponding embedding
            embeddings_list.append(embedding.tolist())

        try:

            # Insert or update records using stable IDs
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings_list,
                metadatas=metadatas,
                documents=documents_text
            )

            print(
                "FAQ records inserted or updated:",
                len(ids)
            )

            print(
                "Total records:",
                self.collection.count()
            )

        except Exception as e:

            print("Error adding FAQ records:", e)
            raise


# ==========================================
# 5. RAG RETRIEVER
# ==========================================

class RAGRetriever:

    def __init__(self, vectorstore, embedding_manager):

        self.vector_store = vectorstore
        self.embedding_manager = embedding_manager

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        score_threshold: float = 0.30
    ):

        # Check empty query
        if not query or not query.strip():
            return []

        collection_count = self.vector_store.collection.count()

        if collection_count == 0:
            return []

        # Generate query embedding
        query_embedding = self.embedding_manager.generate_embedding(
            [query]
        )[0]

        try:

            # Search ChromaDB
            results = self.vector_store.collection.query(
                query_embeddings=[
                    query_embedding.tolist()
                ],
                n_results=min(top_k, collection_count)
            )

            retrieved_docs = []

            if results["documents"] and results["documents"][0]:

                documents = results["documents"][0]
                metadatas = results["metadatas"][0]
                distances = results["distances"][0]
                ids = results["ids"][0]

                for i, (doc_id, document, metadata, distance) in enumerate(
                    zip(ids, documents, metadatas, distances)
                ):

                    # Convert cosine distance into similarity
                    similarity_score = 1 - distance

                    print(
                        f"FAQ: {doc_id}, "
                        f"Similarity: {similarity_score:.4f}"
                    )

                    # Apply similarity threshold
                    if similarity_score >= score_threshold:

                        retrieved_docs.append({
                            "id": doc_id,
                            "content": document,
                            "metadata": metadata or {},
                            "similarity_score": similarity_score,
                            "distance": distance,
                            "rank": i + 1
                        })

            print(
                "Relevant FAQ records:",
                len(retrieved_docs)
            )

            return retrieved_docs

        except Exception as e:

            print("Retrieval error:", e)
            raise


# ==========================================
# 6. LLM MANAGER
# ==========================================

class LLMManager:

    def __init__(self, model_name="llama3.2:1b"):

        self.model_name = model_name

    def generate_answer(self, question, context):

        system_prompt = """
        You are an expert PayPal FAQ assistant.

        Your responsibility is to provide detailed,
        accurate and easy-to-understand answers.

        Follow these rules:

        1. Answer the user's question directly.

        2. Use the FAQ context as your primary source.

        3. Explain the solution step by step whenever
           the context provides enough information.

        4. Explain important terms in simple language.

        5. Include relevant conditions, requirements
           and precautions mentioned in the FAQ.

        6. Use numbered steps when explaining procedures.

        7. Use bullet points when explaining multiple
           important details.

        8. Do not repeat the user's question.

        9. Do not display retrieved context,
           FAQ IDs or metadata.

        10. Never invent PayPal policies, fees,
            processing times or procedures.

        11. If the FAQ does not contain enough
            information, clearly mention what is missing.

        12. Return only the final answer.

        Make your answer detailed but avoid
        unnecessary repetition.
        """

        user_prompt = f"""
        FAQ INFORMATION:

        {context}

        USER QUESTION:

        {question}

        Provide a detailed and clear answer based
        on the FAQ information.
        """

        response = chat(
            model=self.model_name,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            options={
                "temperature": 0.2
            }
        )

        return response.message.content


# ==========================================
# 7. RAG PIPELINE
# ==========================================

class RAGPipeline:

    def __init__(self, retriever, llm_manager):

        self.retriever = retriever
        self.llm_manager = llm_manager

    def ask(self, question):

        # Check empty question
        if not question or not question.strip():
            return "Please enter your PayPal question."

        question = question.strip()

        # Handle greetings
        if question.lower() in ["hi", "hello", "hey"]:
            return (
                "Hello! I am your PayPal FAQ assistant. "
                "How can I help you?"
            )

        if question.lower() in ["bye", "goodbye"]:
            return "Thank you for using PayPal FAQ Assistant!"

        # Retrieve relevant FAQs
        retrieved_docs = self.retriever.retrieve(
            query=question,
            top_k=3,
            score_threshold=0.30
        )

        if not retrieved_docs:
            return (
                "I couldn't find a relevant answer "
                "in the available PayPal FAQs."
            )

        # Prepare context
        context_parts = []

        for doc in retrieved_docs:

            metadata = doc.get("metadata") or {}

            context_parts.append(
                f"FAQ ID: {metadata.get('faq_id', 'Unknown')}\n"
                f"Category: {metadata.get('category', 'Unknown')}\n"
                f"Question: {metadata.get('user_query', '')}\n"
                f"Official Solution: "
                f"{metadata.get('official_solution', '')}"
            )

        context = "\n\n".join(context_parts)

        # Generate answer using LLM
        answer = self.llm_manager.generate_answer(
            question=question,
            context=context
        )

        return answer


# ==========================================
# 8. BUILD COMPLETE RAG PIPELINE
# ==========================================

def build_rag_pipeline():

    # Get project folder
    base_dir = Path(__file__).resolve().parent

    # Load CSV files
    csv_path = base_dir / "data" / "csv"

    dir_loader = DirectoryLoader(
        path=str(csv_path),
        glob="**/*.csv",
        loader_cls=CSVLoader,
        show_progress=False
    )

    documents = dir_loader.load()

    if not documents:
        raise ValueError(
            f"No FAQ records found in {csv_path}"
        )

    print("Total FAQ records loaded:", len(documents))

    # Create embedding manager
    embedding_manager = EmbeddingManager()

    # Create vector store
    vectorstore = VectorStore(
        collection_name="paypal_faq_cosine_v2"
    )

    # Extract FAQ questions
    faq_questions = [
        get_faq_field(doc, "user_query")
        for doc in documents
    ]

    if any(not question for question in faq_questions):
        raise ValueError("One or more FAQ questions are empty")

    # Generate embeddings for FAQ questions
    embeddings = embedding_manager.generate_embedding(
        faq_questions
    )

    # Insert or update FAQ records
    vectorstore.add_documents(
        documents,
        embeddings
    )

    # Create retriever
    retriever = RAGRetriever(
        vectorstore,
        embedding_manager
    )

    # Create LLM manager
    llm_manager = LLMManager()

    # Create RAG pipeline
    rag_pipeline = RAGPipeline(
        retriever,
        llm_manager
    )

    return rag_pipeline
