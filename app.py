import json
import re
from pathlib import Path

import streamlit as st


# ==========================================
# 1. Search settings and movie metadata
# ==========================================

CAT_PATH = Path(__file__).resolve().parent / "movie_cat.gif"

METHODS = ["Full recommender", "Hybrid (RRF)", "Semantic search", "BM25"]

EXAMPLE_QUERIES = [
    "Like Inception, but more emotional",
    "Like The Dark Knight, but less dark",
    "A cozy romantic comedy that isn't too slow",
    "A suspenseful mystery about a detective",
]


def extract_names(value):
    try:
        return [item["name"] for item in json.loads(value)]
    except (TypeError, ValueError, KeyError):
        return []


@st.cache_resource(show_spinner=False)
def load_movie_details():
    # Reuse the dataset that the retrieval modules already load.
    from src.retrieval.bm25 import movies

    details = {}
    for _, movie in movies.iterrows():
        date = str(movie.get("release_date", ""))
        year = date[:4] if date[:4].isdigit() else ""

        details[int(movie["id"])] = {
            "year": year,
            "genres": extract_names(movie["genres"]),
            "keywords": extract_names(movie["keywords"]),
        }

    return details


# ==========================================
# 2. Connect the UI to the existing backend
# ==========================================


def run_search(query, method, top_k):
    # Import the backend only when needed, so the page can open
    # before the semantic model and embeddings finish loading.
    if method == "Full recommender":
        from src.recommender import recommend_movies

        return recommend_movies(query, top_k=top_k)

    if method == "Hybrid (RRF)":
        from src.retrieval.hybrid import hybrid_search

        recommendations = hybrid_search(query, top_k=top_k)
    elif method == "Semantic search":
        from src.retrieval.semantic import search_movies_semantic

        recommendations = search_movies_semantic(query, top_k=top_k)
    else:
        from src.retrieval.bm25 import search_movies

        recommendations = search_movies(query, top_k=top_k)

    # Give the baseline methods the same result format as the
    # full recommender so they can use the same UI.
    return {
        "original_query": query,
        "query_type": "baseline",
        "reference_movie": None,
        "preferences": [],
        "expanded_query": query,
        "recommendations": recommendations,
        "error": None,
    }


# ==========================================
# 3. Explain recommendations using real data
# ==========================================


def matching_words(query, text):
    stop_words = {
        "a", "an", "the", "i", "me", "my", "want", "to", "watch",
        "movie", "movies", "film", "something", "like", "with", "and",
        "or", "but", "more", "less", "not", "too", "is", "it", "about",
        "that", "in", "of", "for", "on", "this", "be", "as", "no",
        "without", "avoid", "fewer", "very", "do", "does", "than",
    }
    query_words = re.findall(r"[a-z0-9]+", query.lower())
    movie_words = set(re.findall(r"[a-z0-9]+", text.lower()))
    matches = []
    for word in query_words:
        if word in movie_words and word not in stop_words and word not in matches:
            matches.append(word)
    return matches[:5]


def explain_movie(movie, result, method, details, reference_scores):
    explanation = []
    reference = result["reference_movie"]
    metadata = details.get(movie["id"], {})

    if reference is not None:
        reference_metadata = details.get(reference["id"], {})
        shared_genres = [
            genre for genre in metadata.get("genres", [])
            if genre in reference_metadata.get("genres", [])
        ]
        shared_keywords = [
            keyword for keyword in metadata.get("keywords", [])
            if keyword in reference_metadata.get("keywords", [])
        ]
        if shared_genres:
            explanation.append("Shared genres: " + ", ".join(shared_genres) + ".")
        if shared_keywords:
            explanation.append("Shared themes: " + ", ".join(shared_keywords[:4]) + ".")
    else:
        text = " ".join([movie["genres"], movie["keywords"], movie["overview"]])
        matches = matching_words(result["original_query"], text)
        if matches:
            # These are actual words in the metadata, not proof of a preference.
            explanation.append("Words from your search found in the metadata: " + ", ".join(matches) + ".")

    if result["preferences"]:
        from src.ranking.attributes import score_attribute

        for preference in result["preferences"]:
            attribute = preference["attribute"]
            increase = preference["direction"] == "increase"
            direction = "More" if increase else "Less"
            score = score_attribute(movie, attribute)["attribute_score"]

            if reference is not None:
                reference_score = reference_scores[attribute]
                difference = score - reference_score
                if abs(difference) < 0.0005:
                    comparison = "about the same as the reference"
                elif (increase and difference > 0) or (not increase and difference < 0):
                    comparison = "moves in your requested direction"
                else:
                    comparison = "does not move in your requested direction"
                explanation.append(
                    f"{direction} {attribute}: estimated score {score:.3f} vs. "
                    f"{reference_score:.3f} for {reference['title']} ({comparison})."
                )
            else:
                preferred = "higher" if increase else "lower"
                explanation.append(
                    f"{direction} {attribute}: estimated attribute score "
                    f"{score:.3f} out of 1 ({preferred} is preferred)."
                )

    if not explanation:
        if method == "BM25":
            explanation.append("Ranked by keyword relevance to your query.")
        elif method == "Semantic search":
            explanation.append("Ranked by semantic similarity to your query.")
        else:
            explanation.append("Ranked using a combination of keyword and semantic similarity.")

    return explanation


def add_explanations(result, method, details):
    # Calculate explanations once per search, not on every page rerun.
    reference_scores = {}
    if result["reference_movie"] and result["preferences"]:
        from src.ranking.attributes import score_attribute

        for preference in result["preferences"]:
            attribute = preference["attribute"]
            reference_scores[attribute] = score_attribute(
                result["reference_movie"], attribute
            )["attribute_score"]

    for movie in result["recommendations"]:
        movie["explanation"] = explain_movie(
            movie, result, method, details, reference_scores
        )


# ==========================================
# 4. Display the movie recommendations
# ==========================================


def show_query_info(result):
    with st.expander("How we understood your search"):
        st.write("Query type:", result["query_type"].replace("_", " ").title())
        if result["reference_movie"]:
            st.write("Reference movie:", result["reference_movie"]["title"])

        if result["preferences"]:
            st.write("**Detected preferences**")
            for preference in result["preferences"]:
                direction = "More" if preference["direction"] == "increase" else "Less"
                st.write(f"- {direction} {preference['attribute']}")
        else:
            st.write("No specific more/less preferences detected.")

        st.write("**Expanded retrieval query**")
        st.write(result["expanded_query"])


def show_movie(movie, rank, method, details):
    metadata = details.get(movie["id"], {})
    year = metadata.get("year", "")
    genres = " · ".join(metadata.get("genres", [])) or movie["genres"]
    title = movie["title"]
    if year:
        title += f" ({year})"

    with st.container(border=True):
        st.subheader(f"{rank:02d}. {title}")
        st.caption(genres or "Genre not available")
        st.write(movie["overview"] or "No plot description available.")

        st.markdown("**Why this movie?**")
        for reason in movie["explanation"]:
            st.write(reason)

        with st.expander("Ranking details"):
            if method == "BM25":
                score_name = "BM25 score"
            elif method == "Semantic search":
                score_name = "Cosine similarity"
            else:
                score_name = "RRF score"
            st.write(f"{score_name}: {movie['score']:.6f}")

            if "final_score" in movie:
                st.write(f"Relevance score: {movie['relevance_score']:.4f}")
                st.write(f"Preference score: {movie['preference_score']:.4f}")
                st.write(f"Final score: {movie['final_score']:.4f}")
                st.caption("Final score = 0.6 × relevance + 0.4 × preference.")

            keywords = metadata.get("keywords", [])
            if keywords:
                st.write("**Dataset keywords:** " + ", ".join(keywords[:12]))
            st.caption("Scores are ranking signals, not probabilities or viewer ratings.")


# ==========================================
# 5. Main Streamlit page
# ==========================================


def fill_query(query):
    st.session_state["query"] = query


def add_styles():
    # A cozy movie-night theme using local, rounded font fallbacks.
    st.markdown("""
        <style>
        :root {
            --movie-font: "Avenir Next", "Trebuchet MS", "Verdana", sans-serif;
            --movie-cream: #FFF9F3;
            --movie-rose: #AD4967;
            --movie-brown: #49302F;
            --movie-border: #F0D8CF;
        }

        .stApp {
            background-color: var(--movie-cream);
        }

        .stApp h1, .stApp h2, .stApp h3,
        .stApp .stMarkdown p, .stApp .stCaptionContainer,
        .stApp label p, .stApp button p, .stApp input,
        .stApp [data-baseweb="select"] {
            font-family: var(--movie-font);
        }

        .stApp h1, .stApp h2, .stApp h3 {
            color: var(--movie-brown);
            font-weight: 750;
            letter-spacing: -0.035em;
        }

        .stApp h1 {
            font-size: clamp(2.15rem, 4.2vw, 3.3rem);
            line-height: 1.12;
            padding-top: 0;
            padding-bottom: 0.6rem;
        }

        .movie-kicker {
            color: #98516A;
            font-family: var(--movie-font);
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.13em;
            text-transform: uppercase;
            margin-bottom: 0.8rem;
        }

        .movie-tagline {
            color: var(--movie-rose);
            font-family: var(--movie-font);
            font-size: 1.28rem;
            font-weight: 700;
            margin-bottom: 0.55rem;
        }

        .stMainBlockContainer, .main .block-container {
            padding-top: 3rem;
            padding-bottom: 2rem;
            max-width: 900px;
        }

        [data-testid="stSidebar"] {
            background-color: #FBEAE5;
        }

        [data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 20px;
            border-color: var(--movie-border);
        }

        [data-testid="stForm"] {
            background-color: #FFFDFB;
            padding: 1.25rem;
        }

        .stButton button, .stFormSubmitButton button {
            border-radius: 14px;
            min-height: 2.8rem;
            font-weight: 600;
            transition: background-color 0.15s, border-color 0.15s;
        }

        .stButton button[kind="secondary"] {
            color: var(--movie-brown);
            background-color: #FFF3ED;
            border: 1px solid var(--movie-border);
        }

        .stButton button[kind="secondary"]:hover {
            background-color: #FBE2E5;
            color: #81364D;
            border-color: #D998A9;
        }

        .stFormSubmitButton button {
            background-color: var(--movie-rose);
            color: #FFFFFF;
            border: 1px solid var(--movie-rose);
        }

        .stFormSubmitButton button:hover {
            background-color: #8C3853;
            border-color: #8C3853;
            color: #FFFFFF;
        }

        [data-testid="stTextInput"] [data-baseweb="input"] {
            border-radius: 12px;
        }

        [data-testid="stImage"] img {
            border-radius: 22px;
        }

        [data-testid="stExpander"] details {
            border-radius: 12px;
            border-color: var(--movie-border);
        }
        </style>
    """, unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="Movie Recommender", layout="centered")
    add_styles()

    # Keep the mascot in the project folder so no image URL is needed.
    intro, mascot = st.columns([3, 2])
    with intro:
        st.markdown('<div class="movie-kicker">Your little movie-night guide</div>', unsafe_allow_html=True)
        st.title("Movie Recommender")
        st.markdown('<div class="movie-tagline">What are you in the mood for?</div>', unsafe_allow_html=True)
        st.write("Tell us what you feel like watching, and find a movie worth making popcorn for.")
    with mascot:
        if CAT_PATH.exists():
            st.image(str(CAT_PATH), width=270)

    with st.sidebar:
        st.header("Search settings")
        method = st.selectbox("Retrieval method", METHODS)
        top_k = st.selectbox("Number of results", [5, 10, 20], index=1)
        st.caption("The full recommender uses query expansion, hybrid retrieval, and preference-aware reranking. The other methods are baselines for comparison.")
        st.divider()
        st.subheader("About the project")
        st.write("An information retrieval project using the local TMDB 5000 movie dataset.")
        st.caption("The first semantic search may take longer while the model and movie embeddings are loaded. No movie API key is required.")

    with st.form("search_form"):
        query = st.text_input(
            "Describe your ideal movie",
            key="query",
            placeholder="Like Inception, but more emotional",
        )
        submitted = st.form_submit_button("Find movies", type="primary", use_container_width=True)

    st.markdown("**Need a little inspiration?**")
    st.caption("Pick an example, then click Find movies.")
    columns = st.columns(2)
    for i, example in enumerate(EXAMPLE_QUERIES):
        columns[i % 2].button(
            example,
            key=f"example_{i}",
            on_click=fill_query,
            args=(example,),
            use_container_width=True,
        )

    if submitted:
        st.session_state.pop("last_search", None)
        if not query.strip():
            st.warning("Please enter a movie query first.")
        else:
            try:
                with st.spinner("Picking movies for your movie night..."):
                    result = run_search(query.strip(), method, top_k)
                    if result["error"]:
                        st.warning(result["error"])
                    else:
                        details = load_movie_details()
                        add_explanations(result, method, details)
                        st.session_state["last_search"] = {
                            "result": result,
                            "method": method,
                        }
            except Exception as error:
                st.error(f"Something went wrong while searching: {error}")

    if "last_search" in st.session_state:
        search = st.session_state["last_search"]
        result = search["result"]
        used_method = search["method"]
        recommendations = result["recommendations"]

        st.divider()
        st.header("Your recommendations")
        st.write("Results for:", result["original_query"])
        st.caption(f"{len(recommendations)} movies · {used_method}")

        if used_method == "Full recommender":
            show_query_info(result)
            if result["preferences"]:
                st.caption("Preference scores are estimates based on movie genres, keywords, and descriptions, not guarantees.")

        if not recommendations:
            st.info("No movies found. Try a different title, theme, or genre.")
        else:
            details = load_movie_details()
            for rank, movie in enumerate(recommendations, start=1):
                show_movie(movie, rank, used_method, details)

    elif not submitted:
        st.caption("Your next movie night starts with a search!")

    st.divider()
    st.caption("Movie data: TMDB 5000 dataset · The collection does not include every movie or live streaming availability.")


if __name__ == "__main__":
    main()
