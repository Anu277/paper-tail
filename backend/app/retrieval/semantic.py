from app.agent.state import Evidence
from app.knowledge.vector_store import get_embeddings, load_index
from app.observability import traced


@traced("load_faiss_index", capture_output=False)
def _load_index():
    return load_index()


@traced("embed_query", capture_output=False)
def _embed_query(query: str) -> list[float]:
    return get_embeddings().embed_query(query)


@traced("faiss_search", capture_output=False)
def _search_by_vector(index, vector: list[float], k: int):
    return index.similarity_search_by_vector(vector, k=k)


@traced("semantic_search")
def search(query: str, k: int = 4) -> list[Evidence]:
    """Fig.01 stage 4.1 — semantic search over the vector index.

    Same as index.similarity_search(query), split into its two halves (embed
    the query, then search by vector) so the trace times each separately.
    """
    index = _load_index()
    results = _search_by_vector(index, _embed_query(query), k)
    return [
        Evidence(
            paper_id=doc.metadata["paper_id"],
            chunk_id=doc.metadata["chunk_id"],
            text=doc.page_content,
            section=doc.metadata.get("section", ""),
            source="semantic",
        )
        for doc in results
    ]
