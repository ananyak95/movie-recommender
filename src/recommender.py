
from src.query.expansion import expand_query
from src.retrieval.hybrid import hybrid_search
from src.ranking.reranker import rerank_movies


# ==========================================
# 1. Main recommendation pipeline
# ==========================================

def recommend_movies(
    query,
    top_k=5,
    preference_weight=0.4
):

    expanded = expand_query(query)

    result = {
        "original_query": query,
        "query_type": expanded["query_type"],
        "reference_movie": expanded["reference_movie"],
        "preferences": expanded["preferences"],
        "expanded_query": expanded["expanded_query"],
        "recommendations": [],
        "error": expanded["error"]
    }

    # Handle invalid queries.
    if not query.strip():

        result["error"] = "Please enter a movie query."

        return result

    if top_k <= 0:

        result["error"] = "Number of recommendations must be positive."

        return result

    # Handle query expansion errors.
    if expanded["error"] is not None:
        return result

    # Retrieve a larger candidate pool.
    candidate_k = max(50, top_k + 1)

    candidates = hybrid_search(
        expanded["expanded_query"],
        top_k=candidate_k
    )

    # Exclude the reference movie itself.
    reference_movie = expanded["reference_movie"]

    if reference_movie is not None:

        reference_id = reference_movie["id"]

        candidates = [
            movie for movie in candidates
            if movie["id"] != reference_id
        ]

    # Apply preference-aware reranking.
    ranked_candidates = rerank_movies(
        candidates,
        expanded["preferences"],
        reference_movie=reference_movie,
        preference_weight=preference_weight
    )

    # Return only the requested number of movies.
    result["recommendations"] = (
        ranked_candidates[:top_k]
    )

    return result


# ==========================================
# 2. Display recommendations
# ==========================================

def print_results(results):

    if not results:

        print("No movies found.")

        return

    for rank, movie in enumerate(results, start=1):

        print(f"\n{rank}. {movie['title']}")

        print(f"   Genres: {movie['genres']}")

        print(f"   RRF Score: {movie['score']:.6f}")

        if "final_score" in movie:

            print(
                f"   Relevance Score: "
                f"{movie['relevance_score']:.4f}"
            )

            print(
                f"   Preference Score: "
                f"{movie['preference_score']:.4f}"
            )

            print(
                f"   Final Score: "
                f"{movie['final_score']:.4f}"
            )


# ==========================================
# 3. Interactive testing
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

        # Run the complete recommendation pipeline.
        result = recommend_movies(
            query,
            top_k=5
        )

        if result["error"]:

            print(result["error"])

            continue

        print("\n--- QUERY INFORMATION ---")

        print(
            f"Query type: {result['query_type']}"
        )

        if result["reference_movie"]:

            print(
                "Reference movie: "
                f"{result['reference_movie']['title']}"
            )

        print(
            f"Preferences: {result['preferences']}"
        )

        print(
            f"Expanded query: {result['expanded_query']}"
        )

        # Original hybrid retrieval baseline.
        print("\n--- BASELINE: HYBRID RETRIEVAL ---")

        baseline = hybrid_search(
            query,
            top_k=5
        )

        print_results(baseline)

        # Complete recommendation system.
        print("\n--- FINAL RECOMMENDATIONS ---")

        print_results(
            result["recommendations"]
        )
