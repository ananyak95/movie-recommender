import re

from src.retrieval.bm25 import movies


# ==========================================
# 1. Normalize movie titles
# ==========================================

def normalize_title(title):
    """
    Normalize movie titles for case-insensitive
    and punctuation-insensitive matching.
    """

    title = title.lower().strip()
    title = re.sub(r"[^\w\s]", "", title)
    title = re.sub(r"\s+", " ", title)

    return title


# ==========================================
# 2. Prepare searchable movie titles
# ==========================================

normalized_titles = movies["title"].apply(
    normalize_title
)


# ==========================================
# 3. Local movie lookup
# ==========================================

def lookup_movie_local(title):
    """
    Find a reference movie in the local dataset.

    Returns:
        dict: Movie metadata if found.
        None: If the movie is not found.
    """

    if not title or not title.strip():
        return None

    normalized_query = normalize_title(title)

    matches = movies[
        normalized_titles == normalized_query
    ]

    if matches.empty:
        return None

    movie = matches.iloc[0]

    return {
        "id": int(movie["id"]),
        "title": movie["title"],
        "overview": movie["overview"],
        "genres": movie["genres_text"],
        "keywords": movie["keywords_text"],
        "source": "local"
    }


# ==========================================
# 4. Interactive testing
# ==========================================

if __name__ == "__main__":

    import json

    while True:

        title = input(
            "\nEnter a movie title (or 'quit'): "
        ).strip()

        if title.lower() == "quit":
            break

        if not title:
            continue

        result = lookup_movie_local(title)

        if result is None:
            print("Movie not found in local dataset.")
        else:
            print(json.dumps(result, indent=4))