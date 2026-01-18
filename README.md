# RAG System using LangChain + Pinecone + Gemini

This project demonstrates a simple Retrieval-Augmented Generation (RAG) pipeline using:

* LangChain
* Pinecone Vector Database
* Google Gemini embeddings

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-username/rag-pinecone-langchain.git
cd rag-pinecone-langchain
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add environment variables

Create a `.env` file:

```
PINECONE_API_KEY=your_key_here
GOOGLE_API_KEY=your_key_here
```

### 4. Ingest data

```bash
python ingest.py
```

### 5. Run search

```bash
python app.py
```

## Notes

* `.env` is ignored via `.gitignore`
* `.env.example` shows required variables
