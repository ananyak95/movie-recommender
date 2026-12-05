import math

from src.ranking.attributes import score_attribute


# ==========================================
# 1. Normalize retrieval scores
# ==========================================

def normalize_relevance(candidates):

    if not candidates:
        return []

    scores = [
        movie["score"]
        for movie in candidates
    ]

    min_score = min(scores)
    max_score = max(scores)

    normalized = []

    for movie in candidates:

        candidate = movie.copy()

        if max_score == min_score:
            relevance = 1.0
        else:
            relevance = (
                (movie["score"] - min_score)
                / (max_score - min_score)
            )

        candidate["relevance_score"] = relevance

        normalized.append(candidate)

    return normalized


# ==========================================
# 2. Individual preference satisfaction
# ==========================================

def calculate_preference_score(
    movie,
    preference,
    reference_scores=None
):

    attribute = preference["attribute"]
    direction = preference["direction"]

    movie_score = score_attribute(
        movie,
        attribute
    )["attribute_score"]

    # Comparative preference.
    if reference_scores is not None:

        reference_score = reference_scores[attribute]

        difference = movie_score - reference_score

        if direction == "decrease":
            difference = -difference

        # Sigmoid comparative scoring.
        sensitivity = 10.0

        satisfaction = 1.0 / (
            1.0 + math.exp(-sensitivity * difference)
        )

    # Ordinary preference.
    else:

        if direction == "increase":
            satisfaction = movie_score
        else:
            satisfaction = 1.0 - movie_score

    return satisfaction
# ==========================================
# 3. Multiple preference satisfaction
# ==========================================

def calculate_total_preference_score(
    movie,
    preferences,
    reference_scores=None
):

    if not preferences:
        return 0.0

    scores = []

    for preference in preferences:

        satisfaction = calculate_preference_score(
            movie,
            preference,
            reference_scores
        )

        scores.append(satisfaction)

    return sum(scores) / len(scores)


# ==========================================
# 4. Main reranking function
# ==========================================

def rerank_movies(
    candidates,
    preferences,
    reference_movie=None,
    preference_weight=0.4
):

    if not 0 <= preference_weight <= 1:
        raise ValueError(
            "Preference weight must be between 0 and 1."
        )

    if not candidates:
        return []

    # Preserve the original ranking when
    # there are no preferences.
    if not preferences:
        return [movie.copy() for movie in candidates]

    normalized = normalize_relevance(candidates)

    # Compute reference attribute scores once.
    reference_scores = None

    if reference_movie is not None:

        reference_scores = {}

        for preference in preferences:

            attribute = preference["attribute"]

            if attribute not in reference_scores:

                reference_scores[attribute] = (
                    score_attribute(
                        reference_movie,
                        attribute
                    )["attribute_score"]
                )

    reranked = []

    for movie in normalized:

        preference_score = (
            calculate_total_preference_score(
                movie,
                preferences,
                reference_scores
            )
        )

        final_score = (
            (1.0 - preference_weight)
            * movie["relevance_score"]
            + preference_weight
            * preference_score
        )

        movie["preference_score"] = preference_score
        movie["final_score"] = final_score

        reranked.append(movie)

    reranked.sort(
        key=lambda movie: movie["final_score"],
        reverse=True
    )

    return reranked



if __name__ == "__main__":

    from src.query.expansion import expand_query
    from src.retrieval.hybrid import hybrid_search

    while True:

        query = input(
            "\nEnter a movie query (or 'quit'): "
        ).strip()

        if query.lower() == "quit":
            break

        if not query:
            continue

        expanded = expand_query(query)

        if expanded["error"]:
            print(expanded["error"])
            continue

        candidates = hybrid_search(
            expanded["expanded_query"],
            top_k=50
        )

        reference = expanded["reference_movie"]

        if reference is not None:

            candidates = [
                movie for movie in candidates
                if movie["id"] != reference["id"]
            ]

        print("\n--- BEFORE RERANKING ---")

        for rank, movie in enumerate(
            candidates[:5], start=1
        ):

            print(
                f"{rank}. {movie['title']} "
                f"(RRF: {movie['score']:.6f})"
            )

            print(f"   Genres: {movie['genres']}")

        reranked = rerank_movies(
            candidates,
            expanded["preferences"],
            reference_movie=reference
        )

        print("\n--- AFTER RERANKING ---")

        for rank, movie in enumerate(
            reranked[:5], start=1
        ):

            print(f"{rank}. {movie['title']}")
            print(f"   Genres: {movie['genres']}")

            if "final_score" in movie:

                print(
                    f"   Relevance: "
                    f"{movie['relevance_score']:.4f}"
                )

                print(
                    f"   Preference: "
                    f"{movie['preference_score']:.4f}"
                )

                print(
                    f"   Final: "
                    f"{movie['final_score']:.4f}"
                )

            else:
                print(
                    f"   RRF: {movie['score']:.6f}"
                )