import re
import json


# ==========================================
# 1. Supported movie attributes
# ==========================================

ATTRIBUTE_ALIASES = {
    "scary": [
        "scary", "scarier", "frightening",
        "terrifying", "horror", "creepy"
    ],
    "funny": [
        "funny", "funnier", "humorous",
        "comedic", "comedy", "hilarious"
    ],
    "romantic": [
        "romantic", "romance"
    ],
    "emotional": [
        "emotional", "moving", "sad", "sadder",
        "heartbreaking", "tearjerking"
    ],
    "dark": [
        "dark", "darker", "gritty", "grittier",
        "disturbing", "bleak"
    ],
    "action": [
        "action", "action-packed", "exciting"
    ],
    "suspenseful": [
        "suspenseful", "tense", "thrilling"
    ],
    "lighthearted": [
        "lighthearted", "light-hearted",
        "uplifting", "feel-good", "heartwarming",
        "cozy", "lighter"
    ],
    "fast-paced": [
        "fast-paced", "fast paced", "faster"
    ],
    "slow-paced": [
        "slow-paced", "slow paced", "slower", "slow"
    ],
}


# ==========================================
# 2. Reference movie extraction
# ==========================================

def extract_reference_movie(query):
    """
    Extract a reference movie and the remaining
    preferences from a natural-language query.
    """

    pattern = (
        r"\b(?:like|similar to)\s+"
        r"(.+?)"
        r"(?=\s*,?\s+\b(?:but|with|except)\b|$)"
    )

    match = re.search(pattern, query, re.IGNORECASE)

    if not match:
        return None, query

    reference_movie = match.group(1).strip(
        " \t.,!?\"'"
    )

    remaining_query = query[match.end():].strip(
        " \t,."
    )

    return reference_movie, remaining_query


# ==========================================
# 3. Preference extraction
# ==========================================


def extract_preferences(text):
    """
    Identify supported attributes and whether
    the user wants more or less of each attribute.
    """

    preferences = []

    text = text.lower().replace("’", "'")

    # Normalize common negative contractions.
    contractions = {
        "isn't": "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "don't": "do not",
        "doesn't": "does not",
        "can't": "cannot",
        "shouldn't": "should not",
    }

    for contraction, expanded in contractions.items():
        text = text.replace(contraction, expanded)

    # Split text into preference clauses.
    clauses = re.split(
        r"\b(?:and|but|except)\b|,|;",
        text
    )

    for clause in clauses:

        for attribute, aliases in ATTRIBUTE_ALIASES.items():

            matched_alias = None
            matched_position = None

            for alias in aliases:

                pattern = (
                    r"\b" + re.escape(alias) + r"\b"
                )

                match = re.search(pattern, clause)

                if match:
                    matched_alias = alias
                    matched_position = match.start()
                    break

            if matched_alias is None:
                continue

            # Examine the text immediately before
            # the matched attribute.
            preceding_text = clause[:matched_position]

            negative_pattern = (
                r"\b(?:less|not|without|avoid|no|fewer)"
                r"(?:\s+(?:too|very|much|so|as|any|really))*"
                r"\s*$"
            )

            if re.search(negative_pattern, preceding_text):
                direction = "decrease"
            else:
                direction = "increase"

            preference = {
                "attribute": attribute,
                "direction": direction,
                "matched_text": matched_alias
            }

            if preference not in preferences:
                preferences.append(preference)

    return preferences


# ==========================================
# 4. Main query parser
# ==========================================

def parse_query(query):
    """
    Convert a natural-language movie query
    into a structured representation.
    """

    query = query.strip()

    reference_movie, remaining_query = (
        extract_reference_movie(query)
    )

    preferences = extract_preferences(
        remaining_query
    )

    if reference_movie and preferences:
        query_type = "comparative"

    elif reference_movie:
        query_type = "reference"

    elif preferences:
        query_type = "preference"

    else:
        query_type = "general"

    return {
        "original_query": query,
        "query_type": query_type,
        "reference_movie": reference_movie,
        "remaining_query": remaining_query,
        "preferences": preferences
    }


# ==========================================
# 5. Interactive testing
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

        parsed_query = parse_query(query)

        print(json.dumps(parsed_query, indent=4))