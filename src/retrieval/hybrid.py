
from src.retrieval.bm25 import search_movies
from src.retrieval.semantic import search_movies_semantic


# ==========================================
# 1. Hybrid retrieval function
# ==========================================

def hybrid_search(query, top_k=5, rrf_k=60):
    """
    Combine BM25 and semantic retrieval using
    Reciprocal Rank Fusion (RRF).

    Args:
        query (str): Natural-language search query.
        top_k (int): Number of results to return.
        rrf_k (int): RRF smoothing constant.

    Returns:
        list[dict]: Movies ranked by combined RRF score.
    """

    if not query.strip() or top_k <= 0:
        return []

    if rrf_k < 0:
        raise ValueError("rrf_k must be non-negative.")

    # Retrieve candidate movies from both systems
    candidate_k = max(50, top_k)

    bm25_results = search_movies(
        query, top_k=candidate_k
    )

    semantic_results = search_movies_semantic(
        query, top_k=candidate_k
    )

    combined_results = {}

    # ======================================
    # Add BM25 ranking contributions
    # ======================================

    for rank, movie in enumerate(bm25_results, start=1):

        movie_id = movie["id"]
        rrf_score = 1 / (rrf_k + rank)

        combined_results[movie_id] = movie.copy()
        combined_results[movie_id]["score"] = rrf_score

    # ======================================
    # Add semantic ranking contributions
    # ======================================

    for rank, movie in enumerate(semantic_results, start=1):

        movie_id = movie["id"]
        rrf_score = 1 / (rrf_k + rank)

        if movie_id in combined_results:

            # Movie appeared in both retrieval systems
            combined_results[movie_id]["score"] += rrf_score

        else:

            # Movie appeared only in semantic retrieval
            combined_results[movie_id] = movie.copy()
            combined_results[movie_id]["score"] = rrf_score

    # ======================================
    # Sort by combined RRF score
    # ======================================

    ranked_results = sorted(
        combined_results.values(),
        key=lambda movie: movie["score"],
        reverse=True
    )

    return ranked_results[:top_k]


# ==========================================
# 2. Interactive search loop
# ==========================================

if __name__ == "__main__":

    while True:

        query = input(
            "\nEnter a movie query (or 'quit'): "
        ).strip()

        if query.lower() == "quit":
            break

        if not query:
            continue

        results = hybrid_search(query)

        if not results:
            print("No matching movies found.")
            continue

        for rank, movie in enumerate(results, start=1):

            print(f"\n{rank}. {movie['title']}")
            print(f"RRF Score: {movie['score']:.6f}")
            print(f"Genres: {movie['genres']}")
            print(f"Overview: {movie['overview'][:250]}...")
