import re
import json
import numpy as np

from functools import lru_cache

from src.retrieval.semantic import model
from src.query.movie_lookup import lookup_movie_local


ATTRIBUTE_PROFILES = {
    "scary": {
        "genres": {
            "Horror": 1.0,
            "Thriller": 0.5,
            "Mystery": 0.2
        },
        "keywords": [
            "ghost", "haunting", "supernatural",
            "terror", "fear", "demon", "monster",
            "nightmare", "serial killer", "horror"
        ],
        "description": (
            "A frightening horror movie involving fear, "
            "dread, disturbing events, supernatural threats "
            "or terrifying situations."
        )
    },

    "funny": {
        "genres": {
            "Comedy": 1.0
        },
        "keywords": [
            "humor", "comedy", "satire", "parody",
            "funny", "hilarious", "prank", "absurd"
        ],
        "description": (
            "A humorous and entertaining movie with jokes, "
            "funny situations, witty dialogue and comedy."
        )
    },

    "romantic": {
        "genres": {
            "Romance": 1.0
        },
        "keywords": [
            "love", "romance", "relationship",
            "dating", "marriage", "falling in love",
            "couple", "love story"
        ],
        "description": (
            "A romantic movie focused on love, "
            "relationships, intimacy and romantic connections."
        )
    },

    "emotional": {
        "genres": {
            "Drama": 0.7,
            "Romance": 0.5
        },
        "keywords": [
            "grief", "loss", "death", "sacrifice",
            "family relationships", "heartbreak",
            "tragedy", "redemption", "terminal illness"
        ],
        "description": (
            "An emotionally moving and heartfelt movie "
            "about grief, love, loss, sacrifice, family "
            "relationships and personal struggles."
        )
    },

    "dark": {
        "genres": {
            "Crime": 0.6,
            "Horror": 0.8,
            "Thriller": 0.5
        },
        "keywords": [
            "revenge", "violence", "corruption",
            "murder", "dystopia", "trauma",
            "sadism", "disturbing", "psychological"
        ],
        "description": (
            "A dark, gritty and disturbing movie with "
            "bleak themes, moral ambiguity, violence "
            "or psychological struggles."
        )
    },

    "action": {
        "genres": {
            "Action": 1.0,
            "Adventure": 0.6
        },
        "keywords": [
            "chase", "combat", "battle", "explosion",
            "fight", "martial arts", "war",
            "rescue", "superhero"
        ],
        "description": (
            "An action-packed movie featuring exciting "
            "chases, fights, battles, dangerous missions "
            "and physical conflict."
        )
    },

    "suspenseful": {
        "genres": {
            "Thriller": 1.0,
            "Mystery": 0.8,
            "Crime": 0.4
        },
        "keywords": [
            "conspiracy", "investigation", "mystery",
            "tension", "danger", "kidnapping",
            "detective", "race against time"
        ],
        "description": (
            "A tense and suspenseful movie involving "
            "uncertainty, mystery, danger, investigation "
            "and unexpected twists."
        )
    },

    "lighthearted": {
        "genres": {
            "Comedy": 0.8,
            "Family": 0.7
        },
        "keywords": [
            "friendship", "feel-good", "uplifting",
            "heartwarming", "happy ending",
            "celebration", "holiday"
        ],
        "description": (
            "A cheerful, cozy and uplifting movie "
            "with warmth, friendship, humor and "
            "feel-good moments."
        )
    },

    "fast-paced": {
        "genres": {
            "Action": 0.8,
            "Adventure": 0.5,
            "Thriller": 0.5
        },
        "keywords": [
            "chase", "race against time", "escape",
            "battle", "pursuit", "mission",
            "explosion"
        ],
        "description": (
            "A fast-paced and energetic movie with "
            "constant action, rapid developments, "
            "urgent situations and exciting events."
        )
    },

    "slow-paced": {
        "genres": {
            "Drama": 0.3
        },
        "keywords": [
            "contemplation", "introspection",
            "daily life", "solitude",
            "self discovery", "slice of life"
        ],
        "description": (
            "A slow-paced, contemplative movie focused "
            "on introspection, quiet moments, everyday "
            "life and gradual character development."
        )
    }
}


# ==========================================
# 1. Phrase matching
# ==========================================

def contains_phrase(text, phrase):

    pattern = r"\b" + re.escape(phrase) + r"\b"

    return re.search(
        pattern,
        text,
        re.IGNORECASE
    ) is not None


# ==========================================
# 2. Genre scoring
# ==========================================

def genre_score(movie, attribute):

    profile = ATTRIBUTE_PROFILES[attribute]

    genres = movie["genres"]

    score = 0.0

    for genre, weight in profile["genres"].items():

        if contains_phrase(genres, genre):
            score = max(score, weight)

    return score


# ==========================================
# 3. Keyword scoring
# ==========================================

def keyword_score(movie, attribute):

    profile = ATTRIBUTE_PROFILES[attribute]

    text = (
        movie["keywords"] + " " + movie["overview"]
    ).lower()

    matches = 0

    for keyword in profile["keywords"]:

        if contains_phrase(text, keyword):
            matches += 1

    # Three matching keywords give the maximum score.
    return min(matches / 3.0, 1.0)

# ==========================================
# 4. Attribute embeddings
# ==========================================

@lru_cache(maxsize=None)
def get_attribute_embedding(attribute):

    description = ATTRIBUTE_PROFILES[
        attribute
    ]["description"]

    return model.encode(
        description,
        normalize_embeddings=True
    )


# ==========================================
# 5. Movie embeddings
# ==========================================

@lru_cache(maxsize=512)
def get_movie_embedding(title, genres, keywords, overview):

    text = " ".join([
        title,
        genres,
        keywords,
        overview
    ])

    return model.encode(
        text,
        normalize_embeddings=True
    )


# ==========================================
# 6. Semantic scoring
# ==========================================

def semantic_score(movie, attribute):

    attribute_embedding = get_attribute_embedding(
        attribute
    )

    movie_embedding = get_movie_embedding(
        movie["title"],
        movie["genres"],
        movie["keywords"],
        movie["overview"]
    )

    similarity = float(
        np.dot(movie_embedding, attribute_embedding)
    )

    # Rescale cosine similarity from [-1, 1] to [0, 1].
    score = (similarity + 1.0) / 2.0

    return float(np.clip(score, 0.0, 1.0))

# ==========================================
# 7. Combined attribute score
# ==========================================

def score_attribute(movie, attribute):

    if attribute not in ATTRIBUTE_PROFILES:
        raise ValueError(
            f"Unsupported attribute: {attribute}"
        )

    g_score = genre_score(movie, attribute)
    k_score = keyword_score(movie, attribute)
    s_score = semantic_score(movie, attribute)

    final_score = (
        0.3 * g_score
        + 0.3 * k_score
        + 0.4 * s_score
    )

    return {
        "attribute": attribute,
        "genre_score": g_score,
        "keyword_score": k_score,
        "semantic_score": s_score,
        "attribute_score": final_score
    }


# ==========================================
# 8. Interactive testing
# ==========================================

if __name__ == "__main__":

    print("\nSupported attributes:")

    print(", ".join(ATTRIBUTE_PROFILES.keys()))

    while True:

        title = input(
            "\nEnter a movie title (or 'quit'): "
        ).strip()

        if title.lower() == "quit":
            break

        movie = lookup_movie_local(title)

        if movie is None:
            print("Movie not found.")
            continue

        attribute = input(
            "Enter an attribute (or 'all'): "
        ).strip().lower()

        if attribute == "all":

            results = []

            for name in ATTRIBUTE_PROFILES:

                results.append(
                    score_attribute(movie, name)
                )

            results.sort(
                key=lambda x: x["attribute_score"],
                reverse=True
            )

            print(f"\nAttribute scores for {movie['title']}:")

            for result in results:

                print(
                    f"{result['attribute']:15s} "
                    f"{result['attribute_score']:.4f}"
                )

        elif attribute in ATTRIBUTE_PROFILES:

            result = score_attribute(movie, attribute)

            print(json.dumps(result, indent=4))

        else:
            print("Unsupported attribute.")