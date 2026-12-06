import os
import tempfile

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore

from .vectorstore import (
    embedding_model,
    qdrant_client,
    QDRANT_URL,
    COLLECTION_NAME
)


def load_document(file_path):

    extension = os.path.splitext(file_path)[1].lower()

    if extension == ".pdf":

        loader = PyPDFLoader(file_path)

    elif extension == ".docx":

        loader = Docx2txtLoader(file_path)

    elif extension == ".txt":

        loader = TextLoader(
            file_path,
            encoding="utf-8"
        )

    else:

        raise ValueError(
            f"Unsupported file type: {extension}"
        )

    return loader.load()


def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(
        documents
    )

    return chunks


def add_document(uploaded_file):

    
    suffix = os.path.splitext(
        uploaded_file.name
    )[1]

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=suffix
    ) as temp_file:

        temp_file.write(
            uploaded_file.getvalue()
        )

        temp_file_path = temp_file.name


    try:
        documents = load_document(
            temp_file_path
        )

        
        for document in documents:

            document.metadata["source"] = uploaded_file.name

        
        chunks = split_documents(
            documents
        )

        
        if qdrant_client.collection_exists(
            COLLECTION_NAME
        ):

            vector_store = QdrantVectorStore.from_existing_collection(
                url=QDRANT_URL,
                collection_name=COLLECTION_NAME,
                embedding=embedding_model
            )

            vector_store.add_documents(
                chunks
            )

        else:

            QdrantVectorStore.from_documents(
                documents=chunks,
                embedding=embedding_model,
                url=QDRANT_URL,
                collection_name=COLLECTION_NAME
            )

        return len(chunks)

    finally:
        os.remove(temp_file_path)