import os
import shutil

from loaders.pdf_loader import load_pdf
from chunking.text_splitter import split_documents

from vectorstore.chroma_store import (
    create_vector_store,
    load_vector_store
)

from retrieval.retriever import create_retriever

from prompts.rag_prompt import rag_prompt
from chains.rag_chain import llm, parser

from utils.hash_utils import calculate_file_hash
from utils.metadata_utils import (
    load_metadata,
    save_metadata,
    create_metadata
)

PDF_PATH = "data/java.pdf"
DB_PATH = "db"


def initialize_vector_store():

    current_hash = calculate_file_hash(PDF_PATH)

    metadata = load_metadata()

    if (
        os.path.exists(DB_PATH)
        and metadata is not None
        and metadata["file_hash"] == current_hash
    ):

        print("✅ Existing Vector Store Loaded")
        print(f"📄 File: {metadata['file_name']}")
        print(f"🧩 Chunks: {metadata['chunk_count']}")
        print(f"🤖 Embedding Model: {metadata['embedding_model']}")
        print(f"🕒 Indexed At: {metadata['indexed_at']}")

        vector_store = load_vector_store()

    else:

        print("📄 PDF Changed or First Run")
        print("🚀 Creating Embeddings...")

        if os.path.exists(DB_PATH):
            shutil.rmtree(DB_PATH)

        documents = load_pdf(PDF_PATH)

        chunks = split_documents(documents)

        vector_store = create_vector_store(chunks)

        metadata = create_metadata(
            file_name=os.path.basename(PDF_PATH),
            file_hash=current_hash,
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            chunk_count=len(chunks)
        )

        save_metadata(metadata)

        print("✅ Indexing Completed")

    print(f"Total Vectors : {vector_store._collection.count()}")

    return vector_store


# Initialize only once
vector_store = initialize_vector_store()

retriever = create_retriever(vector_store)

chain = rag_prompt | llm | parser


def chat(question):

    docs = retriever.invoke(question)

    print(f"\nRetrieved Docs: {len(docs)}")

    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

    print(f"Context Length: {len(context)}\n")

    response = chain.invoke(
        {
            "context": context,
            "question": question
        }
    )

    return response