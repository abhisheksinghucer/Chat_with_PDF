from typing import List, Optional, Tuple

from langchain_core.documents import Document

from chains.multi_query_chain import multi_query_chain
from retrieval.retriever import retrieve_documents


def retrieve_multi_query(
    vector_store,
    question: str,
    source: Optional[str] = None,
    per_query_k: int = 5,
    final_k: int = 5
) -> List[Tuple[Document, float]]:
    """
    Generate multiple search queries, retrieve documents,
    remove duplicates and return the highest scoring chunks.
    """

    # -------------------------
    # Generate search queries
    # -------------------------

    output = multi_query_chain.invoke(
        {
            "question": question
        }
    )

    queries = [
        query.strip()
        for query in output.split("\n")
        if query.strip()
    ]

    # Add the original question
    queries.append(question)

    print("\nGenerated Queries")

    for query in queries:
        print("-", query)

    # -------------------------
    # Retrieve
    # -------------------------

    all_results = []

    for query in queries:

        results = retrieve_documents(
            vector_store=vector_store,
            query=query,
            source=source,
            k=per_query_k
        )

        all_results.extend(results)

    # -------------------------
    # Remove duplicates
    # -------------------------

    unique_results = {}

    for document, score in all_results:

        key = (
            document.metadata.get("source"),
            document.metadata.get("page"),
            document.metadata.get("chunk")
        )

        # Keep highest score
        if (
            key not in unique_results
            or score > unique_results[key][1]
        ):
            unique_results[key] = (
                document,
                score
            )

    # -------------------------
    # Sort
    # -------------------------

    results = list(unique_results.values())

    results.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return results[:final_k]