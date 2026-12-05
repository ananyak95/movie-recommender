
import re
import json

from src.query.parser import parse_query, ATTRIBUTE_ALIASES
from src.query.movie_lookup import lookup_movie_local


# ==========================================
# 1. Positive preference expansion terms
# ==========================================

ATTRIBUTE_EXPANSIONS = {
    "scary": "horror frightening supernatural fear",
    "funny": "comedy humorous entertaining satire",
    "romantic": "romance love romantic relationships",
    "emotional": "heartfelt moving emotional drama",
    "dark": "dark gritty bleak psychological",
    "action": "action adventure exciting battles",
    "suspenseful": "thriller mystery suspense tension",
    "lighthearted": "heartwarming uplifting feel-good comedy family",
    "fast-paced": "energetic action adventure exciting",
    "slow-paced": "contemplative introspective quiet character development"
}


# ==========================================
# 2. Reference movie expansion
# ==========================================

def build_reference_query(movie):

    parts = [
        movie["genres"],
        movie["keywords"],
        movie["overview"]
    ]

    expanded_query = " ".join(
        part.strip()
        for part in parts
        if part and part.strip()
    )

    return expanded_query


# ==========================================
# 3. Remove negative preference phrases
# ==========================================

def remove_negative_preferences(query, preferences):

    text = query.lower().replace("’", "'")

    contractions = {
        "isn't": "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "don't": "do not",
        "doesn't": "does not",
        "can't": "cannot",
        "shouldn't": "should not"
    }

    for contraction, expanded in contractions.items():
        text = text.replace(contraction, expanded)

    for preference in preferences:

        if preference["direction"] != "decrease":
            continue

        attribute = preference["attribute"]

        aliases = ATTRIBUTE_ALIASES[attribute]

        # Match longer phrases first.
        aliases = sorted(
            aliases,
            key=len,
            reverse=True
        )

        alias_pattern = "|".join(
            re.escape(alias)
            for alias in aliases
        )

        pattern = (
            r"\b(?:less|not|without|avoid|no|fewer)"
            r"(?:\s+(?:too|very|much|so|as|any|really))*"
            r"\s+(?:" + alias_pattern + r")\b"
        )

        text = re.sub(pattern, " ", text)

    # Remove dangling connecting phrases.
    text = re.sub(
        r"\b(?:that|which)\s+(?:is|are|was|were)\b",
        " ",
        text
    )

    text = re.sub(
        r"\b(?:and|but|with|that|which)\s*$",
        "",
        text
    )

    text = re.sub(r"\s+", " ", text)

    return text.strip(" ,.;")


# ==========================================
# 4. Preference query expansion
# ==========================================

def build_preference_query(query, preferences):

    cleaned_query = remove_negative_preferences(
        query,
        preferences
    )

    parts = [cleaned_query]

    added_attributes = set()

    for preference in preferences:

        attribute = preference["attribute"]
        direction = preference["direction"]

        if direction != "increase":
            continue

        if attribute in added_attributes:
            continue

        expansion = ATTRIBUTE_EXPANSIONS.get(
            attribute,
            ""
        )

        if expansion:
            parts.append(expansion)

        added_attributes.add(attribute)

    expanded_query = " ".join(
        part.strip()
        for part in parts
        if part and part.strip()
    )

    return expanded_query


# ==========================================
# 5. Main query expansion function
# ==========================================

def expand_query(query):

    parsed = parse_query(query)

    result = {
        "original_query": parsed["original_query"],
        "query_type": parsed["query_type"],
        "reference_movie": None,
        "preferences": parsed["preferences"],
        "expanded_query": parsed["original_query"],
        "error": None
    }

    reference_title = parsed["reference_movie"]

    # General or preference query.
    if reference_title is None:

        if parsed["preferences"]:

            result["expanded_query"] = (
                build_preference_query(
                    parsed["original_query"],
                    parsed["preferences"]
                )
            )

            if not result["expanded_query"]:

                result["error"] = (
                    "Please provide a movie theme, genre, "
                    "or positive preference to search for."
                )

        return result

    # Reference or comparative query.
    movie = lookup_movie_local(reference_title)

    if movie is None:

        result["error"] = (
            f"Reference movie '{reference_title}' "
            "was not found in our movie collection."
        )

        result["expanded_query"] = None

        return result

    result["reference_movie"] = movie

    result["expanded_query"] = build_reference_query(
        movie
    )

    return result


# ==========================================
# 6. Interactive testing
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

        result = expand_query(query)

        print(json.dumps(result, indent=4))
