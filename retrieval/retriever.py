def retrieve_documents(
    vector_store,
    query,
    source=None
):

    search_kwargs = {
        "k":3
    }

    if source:

        search_kwargs["filter"] = {
            "source": source
        }

    return vector_store.similarity_search_with_relevance_scores(
        query=query,
        **search_kwargs
    )