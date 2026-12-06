import os

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

load_dotenv()


QDRANT_URL = os.getenv(
    "QDRANT_URL"
)

COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION"
)


# Embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Qdrant client
qdrant_client = QdrantClient(
    url=QDRANT_URL
)


def get_vector_store():

    if qdrant_client.collection_exists(COLLECTION_NAME):

        vector_store = QdrantVectorStore.from_existing_collection(
            url=QDRANT_URL,
            collection_name=COLLECTION_NAME,
            embedding=embedding_model
        )

    else:

        vector_store = None

    return vector_store