from typing import List, Optional, Tuple

from langchain_core.documents import Document


def retrieve_documents(
    vector_store,
    query: str,
    source: Optional[str] = None,
    k: int = 5,
    score_threshold: float = 0.40
) -> List[Tuple[Document, float]]:
    """
    Retrieve documents from Chroma with relevance scores.

    Returns:
        List[(Document, Score)]
    """

    search_kwargs = {
        "k": k
    }

    # Optional metadata filter
    if source:

        search_kwargs["filter"] = {
            "source": source
        }

    results = vector_store.similarity_search_with_relevance_scores(
        query=query,
        k=k,
        filter=search_kwargs.get("filter")
    )

    filtered_results = []

    for document, score in results:

        if score >= score_threshold:
            filtered_results.append(
                (
                    document,
                    score
                )
            )

    return filtered_results