from pinecone import Pinecone
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
import config

# Init Pinecone

pc = Pinecone(api_key=config.PINECONE_API_KEY)
index = pc.Index(config.INDEX_NAME)

# Embeddings

embeddings = GoogleGenerativeAIEmbeddings(
model="models/gemini-embedding-001",
google_api_key=config.GOOGLE_API_KEY,
)

# Vector store

vector_store = PineconeVectorStore(index=index, embedding=embeddings)

# Similarity search

results = vector_store.similarity_search(
"LangChain provides abstractions to make working with LLMs easy",
k=2,
filter={"source": "tweet"},
)

print("\n🔍 Similarity Search Results:")
for res in results:
print(f"- {res.page_content} [{res.metadata}]")

# Retriever

retriever = vector_store.as_retriever(
search_type="similarity_score_threshold",
search_kwargs={"k": 1, "score_threshold": 0.4},
)

print("\n📌 Retriever Output:")
print(retriever.invoke("Stealing from the bank is a crime", filter={"source": "news"}))
