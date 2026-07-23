import os

from loaders.pdf_loader import load_pdf
from chunking.text_splitter import split_documents

from vectorstore.chroma_store import (
    create_vector_store,
    load_vector_store
)

from prompts.rag_prompt import rag_prompt

from chains.rag_chain import (
    llm,
    parser
)

from chains.query_chain import query_chain

from retrieval.multi_query import retrieve_multi_query

from utils.hash_utils import calculate_file_hash

from utils.metadata_utils import (
    load_metadata,
    save_metadata,
    create_metadata,
    get_metadata_by_filename
)

DB_PATH = "db"
PDF_FOLDER = "data"


# -------------------------------------------------
# Initialize / Update Vector Store
# -------------------------------------------------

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

        existing = get_metadata_by_filename(pdf)

        # Already indexed
        if (
            existing is not None
            and existing["file_hash"] == current_hash
        ):
            print(f"✅ Skipping {pdf}")
            continue

        print(f"\n📄 Indexing {pdf}")

        documents = load_pdf(pdf_path)

        chunks = split_documents(documents)

        for index, chunk in enumerate(chunks):

            chunk.metadata["source"] = pdf
            chunk.metadata["chunk"] = index

        if vector_store is None:

            vector_store = create_vector_store(chunks)

        else:

            vector_store.add_documents(chunks)

        metadata = [
            item
            for item in metadata
            if item["file_name"] != pdf
        ]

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

    print(
        f"\n📦 Total Vectors : {vector_store._collection.count()}"
    )

    return vector_store


# -------------------------------------------------
# Initialize Once
# -------------------------------------------------

vector_store = initialize_vector_store()

chain = rag_prompt | llm | parser


# -------------------------------------------------
# Chat
# -------------------------------------------------

def chat(question, source=None):

    # ----------------------------------------
    # Query Expansion
    # ----------------------------------------

    expanded_query = query_chain.invoke(
        {
            "question": question
        }
    )

    print("\nExpanded Query")
    print(expanded_query)

    # ----------------------------------------
    # Multi Query Retrieval
    # ----------------------------------------

    results = retrieve_multi_query(
        vector_store=vector_store,
        question=expanded_query,
        source=source,
        per_query_k=5,
        final_k=5
    )

    print(f"\nRetrieved Documents : {len(results)}")

    if not results:

        return "❌ No relevant information found."

    # ----------------------------------------
    # Confidence
    # ----------------------------------------

    best_score = results[0][1]

    confidence = round(best_score * 100, 2)

    print(f"Confidence : {confidence}%")

    # ----------------------------------------
    # Build Context
    # ----------------------------------------

    context = "\n\n".join(
        document.page_content
        for document, score in results
    )

    # ----------------------------------------
    # Ask Gemini
    # ----------------------------------------

    answer = chain.invoke(
        {
            "context": context,
            "question": question
        }
    )

    # ----------------------------------------
    # Sources
    # ----------------------------------------

    sources = sorted({
        f"{document.metadata.get('source')} "
        f"(Page {document.metadata.get('page', '?')})"
        for document, score in results
    })

    return f"""
🤖 Answer

{answer}

----------------------------------------

📊 Confidence

{confidence:.2f}%

----------------------------------------

📚 Sources

{chr(10).join(sources)}
"""