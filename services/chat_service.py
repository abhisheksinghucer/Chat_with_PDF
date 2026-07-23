import os

from loaders.pdf_loader import load_pdf
from chunking.text_splitter import split_documents
from vectorstore.chroma_store import (
    create_vector_store,
    load_vector_store
)
from retrieval.retriever import retrieve_documents
from prompts.rag_prompt import rag_prompt
from chains.rag_chain import llm, parser

from utils.hash_utils import calculate_file_hash
from utils.metadata_utils import (
    load_metadata,
    save_metadata,
    create_metadata,
    get_metadata_by_filename
)

DB_PATH = "db"
PDF_FOLDER = "data"


# ----------------------------------------
# Initialize / Update Vector Store
# ----------------------------------------

def initialize_vector_store():

    if os.path.exists(DB_PATH):
        print("✅ Loading existing Chroma DB...")
        vector_store = load_vector_store()
    else:
        print("🆕 Creating new Chroma DB...")
        vector_store = None

    metadata = load_metadata()

    pdf_files = [
        file
        for file in os.listdir(PDF_FOLDER)
        if file.endswith(".pdf")
    ]

    for pdf in pdf_files:

        pdf_path = os.path.join(PDF_FOLDER, pdf)

        current_hash = calculate_file_hash(pdf_path)

        existing_metadata = get_metadata_by_filename(pdf)

        # Skip unchanged PDFs
        if (
            existing_metadata is not None
            and existing_metadata["file_hash"] == current_hash
        ):
            print(f"✅ Skipping {pdf} (Already Indexed)")
            continue

        print(f"\n📄 Indexing {pdf}...")

        documents = load_pdf(pdf_path)

        chunks = split_documents(documents)

        # Add metadata to every chunk
        for index, chunk in enumerate(chunks):

            chunk.metadata["source"] = pdf
            chunk.metadata["chunk"] = index

        if vector_store is None:

            vector_store = create_vector_store(chunks)

        else:

            vector_store.add_documents(chunks)

        # Remove old metadata if present
        metadata = [
            document
            for document in metadata
            if document["file_name"] != pdf
        ]

        # Save new metadata
        metadata.append(
            create_metadata(
                file_name=pdf,
                file_hash=current_hash,
                embedding_model="bge-small-en-v1.5",
                chunk_count=len(chunks)
            )
        )

        save_metadata(metadata)

        print(f"✅ Indexed {len(chunks)} chunks")

    if vector_store:
        print(f"\n📦 Total vectors : {vector_store._collection.count()}")

    return vector_store


# ----------------------------------------
# Initialize Once
# ----------------------------------------

vector_store = initialize_vector_store()

chain = rag_prompt | llm | parser


# ----------------------------------------
# Chat
# ----------------------------------------

def chat(question, source=None):

    results = retrieve_documents(
        vector_store=vector_store,
        query=question,
        source=source
    )

    print(f"\nRetrieved Docs : {len(results)}")

    if not results:
        return "❌ No relevant documents found."

    # -----------------------------
    # Best Similarity Score
    # -----------------------------

    best_score = results[0][1]

    confidence = round(best_score * 100, 2)

    print(f"Confidence : {confidence}%")

    # -----------------------------
    # Threshold
    # -----------------------------

    if best_score < 0.40:
        return (
            "❌ I couldn't find relevant information "
            "inside the indexed PDFs."
        )

    # -----------------------------
    # Context
    # -----------------------------

    context = "\n\n".join(
        doc.page_content
        for doc, score in results
    )

    # -----------------------------
    # LLM
    # -----------------------------

    answer = chain.invoke(
        {
            "context": context,
            "question": question
        }
    )

    # -----------------------------
    # Sources
    # -----------------------------

    sources = set()

    for doc, score in results:

        file_name = doc.metadata.get("source", "Unknown")

        page = doc.metadata.get("page", "Unknown")

        sources.add(
            f"{file_name} (Page {page})"
        )

    source_text = "\n".join(sorted(sources))

    # -----------------------------
    # Response
    # -----------------------------

    return f"""
🤖 Answer

{answer}

---------------------------------------

📊 Confidence

{confidence:.2f}%

---------------------------------------

📚 Sources

{source_text}
"""