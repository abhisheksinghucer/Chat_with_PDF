from langchain_chroma import Chroma
from embeddings.embedding_model import embeddings

DB_PATH = "db"

def load_vector_store():
    return Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings
    )

def create_vector_store(chunks):

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_PATH
    )