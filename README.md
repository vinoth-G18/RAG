# PayPal FAQ Chatbot using RAG and LLM

## Project Overview

This project is an AI-powered PayPal FAQ chatbot developed using Retrieval-Augmented Generation (RAG).

It retrieves relevant FAQ information from a PayPal FAQ dataset and uses an LLM to generate clear, detailed answers.

## Technologies Used

- Python
- LangChain Community
- Sentence Transformers
- ChromaDB
- Ollama
- Llama 3.2
- Streamlit

## Project Architecture

1. Data Loading – Loads PayPal FAQ records from CSV.
2. Embedding Generation – Converts FAQ questions into numerical vectors.
3. Vector Storage – Stores FAQ records and embeddings in ChromaDB.
4. Retrieval – Finds relevant FAQ records using semantic similarity.
5. Answer Generation – Uses Llama 3.2 through Ollama to generate answers.
6. User Interface – Streamlit provides an interactive chatbot.

## Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

Install Ollama separately from https://ollama.com/download.

Download the model:

```bash
ollama pull llama3.2:1b
```

## Dataset

Place the permitted PayPal FAQ CSV dataset inside:

`data/csv/`

## Run the Application

```bash
streamlit run app.py
```

## Project Structure

- `app.py` – Streamlit frontend.
- `rag_backend.py` – RAG backend classes and pipeline.
- `notebooks/document.ipynb` – Development and experimentation notebook.
- `requirements.txt` – Python dependencies.

## Note

This is an educational RAG and LLM project. Responses depend on the available FAQ dataset and should not be treated as official PayPal support advice.
