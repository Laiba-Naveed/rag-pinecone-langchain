from pinecone import Pinecone, ServerlessSpec
from uuid import uuid4
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document
import config

# Initialize Pinecone

pc = Pinecone(api_key=config.PINECONE_API_KEY)

# Create index (safe check)

if config.INDEX_NAME not in [i["name"] for i in pc.list_indexes()]:
pc.create_index(
name=config.INDEX_NAME,
dimension=config.DIMENSION,
metric="cosine",
spec=ServerlessSpec(cloud="aws", region="us-east-1"),
)

index = pc.Index(config.INDEX_NAME)

# Embeddings

embeddings = GoogleGenerativeAIEmbeddings(
model="models/gemini-embedding-001",
google_api_key=config.GOOGLE_API_KEY,
)

# Vector store

vector_store = PineconeVectorStore(index=index, embedding=embeddings)

# Documents

documents = [
Document("I had chocolate chip pancakes and scrambled eggs for breakfast this morning.", {"source": "tweet"}),
Document("The weather forecast for tomorrow is cloudy and overcast, with a high of 62 degrees.", {"source": "news"}),
Document("Building an exciting new project with LangChain - come check it out!", {"source": "tweet"}),
Document("Robbers broke into the city bank and stole $1 million in cash.", {"source": "news"}),
Document("Wow! That was an amazing movie. I can't wait to see it again.", {"source": "tweet"}),
Document("Is the new iPhone worth the price? Read this review to find out.", {"source": "website"}),
Document("The top 10 soccer players in the world right now.", {"source": "website"}),
Document("LangGraph is the best framework for building stateful, agentic applications!", {"source": "tweet"}),
Document("The stock market is down 500 points today due to fears of a recession.", {"source": "news"}),
Document("I have a bad feeling I am going to get deleted :(", {"source": "tweet"}),
]

ids = [str(uuid4()) for _ in documents]
vector_store.add_documents(documents=documents, ids=ids)

print("✅ Documents ingested successfully")
