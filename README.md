# Movie Recommender

CS 410: Information Retrieval | Fall 2026 | University of Illinois Urbana-Champaign

## Project overview

Finding a movie to watch can be difficult when traditional search tools only let users select genres or enter keywords. A user might know that they want something like Inception, but scarier, or a cozy movie that isn't too slow. These preferences are not always easy to express using standard filters.

Our project is a content-based movie recommendation system that allows users to describe what they want to watch in natural language. We combine BM25, semantic retrieval, Reciprocal Rank Fusion (RRF), query expansion, and preference-aware reranking to find movies that are both relevant to the query and aligned with the user's preferences.

The application has a Streamlit interface that displays ranked movie recommendations, explanations, detected preferences, and retrieval scores. Users can also compare different retrieval methods directly in the interface.

## Team members and work distribution

| Team member | Contributions |
| --- | --- |
| Ananya Kalidindi (`ananyak9`) — Project coordinator | Project organization and system integration, reusable BM25 and semantic retrieval, embedding caching, final hybrid retrieval using RRF, query expansion, and integration of the recommendation pipeline. |
| Mayu Nakazato (`mayuan2`) | Movie data preparation and retrieval development, initial hybrid retrieval, local reference movie lookup, and movie attribute scoring. |
| Michelle Sun (`msun55`) | Dataset setup and initial BM25 retrieval, query parser and reranker contributions, Streamlit frontend design and implementation, frontend integration, and user-interface testing. |

All team members collaborated on the system design, testing, debugging, documentation, and presentation. The components were developed and refined together rather than completely independently.

## Getting started

### Requirements

- Python 3 and pip
- A terminal (for example, the terminal in VS Code)
- Internet access for installing dependencies and downloading the pretrained embedding model on the first semantic search, if it is not already cached

The application uses the movie CSV files in the repository. No separate database, REST API server, or TMDB API key is required.

### 1. Clone the repository

```bash
git clone https://github.com/ananyak95/movie-recommender.git
cd movie-recommender
```

If the repository is already cloned, open the existing folder. Run the following commands from the project root, where `app.py` and `requirements.txt` are located.

### 2. Set up a virtual environment and install dependencies

**macOS or Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows PowerShell:**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If the virtual environment already exists, activate it instead of recreating it. Install all requirements, even if Streamlit is already installed.

### 3. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, usually `http://localhost:8501`. Streamlit may open the page automatically.

The homepage can load before the retrieval modules initialize. The first search using semantic retrieval (including the full recommender and hybrid retrieval) may take longer because the model needs to load and the movie embeddings may need to be generated. The embeddings are cached locally for future runs.

To stop the application, press `Ctrl+C` in the terminal.

### Troubleshooting

If the page loads but searching gives `No module named 'rank_bm25'`, stop Streamlit, activate the virtual environment, and run:

```bash
python -m pip install -r requirements.txt
```

If the BM25 package is still missing, install it directly and check the imports:

```bash
python -m pip install rank-bm25
python -c "import streamlit; import rank_bm25; print('Imports OK')"
python -m streamlit run app.py
```

The package is installed as `rank-bm25` and imported as `rank_bm25`. Using `python -m pip` and `python -m streamlit` helps ensure that installation and execution use the same Python environment.

If a semantic search fails during model initialization, verify internet access on the first download and check that `sentence-transformers` and the other dependencies are installed. If movie data cannot be loaded, check that `data/tmdb_5000_movies.csv` exists in the project.

For the intended appearance, keep `movie_cat.gif` next to `app.py` and `.streamlit/config.toml` in the project root's `.streamlit` folder. The GIF and theme configuration are visual assets; they do not affect retrieval. Restart Streamlit after changing its configuration.

## Using the application

1. Type a movie description in the search box, or click one of the example queries to fill it in.
2. Open the sidebar using the arrow in the upper-left corner if it is collapsed.
3. Select a retrieval method and the number of results (5, 10, or 20). The default is Full recommender with 10 results.
4. Click **Find movies**. Submit a new search after changing the query or settings.
5. Read the ranked movie titles, release years, genres, plot descriptions, and explanations.
6. In Full recommender mode, expand **How we understood your search** to view the query type, reference movie, detected preferences, and expanded retrieval query.
7. Expand **Ranking details** on any result to view its retrieval score, available preference and final scores, and dataset keywords.

### Retrieval modes

| Method | Description |
| --- | --- |
| Full recommender | The complete pipeline, including query parsing, reference lookup, query expansion, hybrid retrieval, and preference-aware reranking when preferences are present. |
| Hybrid (RRF) | Combines BM25 and semantic rankings using Reciprocal Rank Fusion on the original query. |
| Semantic search | Ranks movies by cosine similarity between the query embedding and movie embeddings. |
| BM25 | Ranks movies by lexical relevance to the query. |

The three baseline methods search the original query directly. They do not interpret comparative preferences or exclude a reference movie. This makes them useful for comparing retrieval approaches.

### Example queries

| Query | Purpose |
| --- | --- |
| `Detective murder mystery` | General keyword-based search |
| `A lonely person finding connection through technology` | Descriptive, semantic search |
| `Something like Interstellar` | Reference movie similarity |
| `Like Inception, but scarier` | Comparative increase |
| `Like Interstellar, but less emotional` | Comparative decrease |
| `A cozy movie that isn't too slow` | Positive and negative preferences |
| `Like Inception, but less scary and funnier` | Multiple comparative preferences |

## Dataset and preprocessing

We use the TMDB 5000 Movie Dataset, which contains metadata for 4,803 movies. The primary file is `data/tmdb_5000_movies.csv`. The repository also includes `tmdb_5000_credits.csv`, but the implemented retrieval pipeline primarily uses the movie metadata file.

We use the movie ID to identify movies and the title, overview, genres, and keywords for retrieval. We handle missing text values and extract genre and keyword names from their JSON-formatted fields. We then construct a searchable text representation for each movie:

```text
Search text = Title + Overview + Genres + Keywords
```

Both BM25 and semantic retrieval use this same corpus. The frontend also reads release years and individual genre and keyword names from the movie metadata.

We chose to use the local dataset instead of making live TMDB API calls to simplify setup, avoid API keys and rate limits, and make the retrieval corpus reproducible. The tradeoff is that newer titles such as Knives Out and Barbie are not available in our collection. We do not provide live streaming availability.

## System architecture

```text
Natural-language query
        |
        v
Query parsing and reference movie lookup
        |
        v
Query expansion
        |
        +-------------------------+
        v                         v
      BM25                 Semantic retrieval
        |                         |
        +-----------+-------------+
                    v
         Reciprocal Rank Fusion
                    |
                    v
        Candidate pool (~50 movies)
                    |
                    v
       Exclude reference movie, if any
                    |
                    v
       Preference-aware reranking
       (if preferences are detected)
                    |
                    v
         Top-K recommendations
                    |
                    v
          Streamlit user interface
```

### 1. BM25 lexical retrieval

**File:** `src/retrieval/bm25.py`

We tokenize the movie search text and build a BM25 index using `rank_bm25`. BM25 considers term frequency, inverse document frequency, and document length normalization to find movies whose metadata contains relevant query terms. This is useful for queries with distinctive titles, genres, keywords, or plot details. The search returns positively scored movies ranked by BM25 relevance.

### 2. Semantic retrieval

**File:** `src/retrieval/semantic.py`

BM25 can miss relevant movies when users describe a concept using different words from the dataset. We address this using the pretrained `sentence-transformers/all-MiniLM-L6-v2` model, which creates 384-dimensional embeddings for the movie text and user queries.

We normalize the embeddings and calculate cosine similarity using a dot product. Movie embeddings are cached in `data/cache/movie_embeddings.npy` along with a SHA-256 fingerprint of the searchable corpus. If the cache is valid, we reuse it; otherwise, we regenerate the embeddings.

### 3. Hybrid retrieval (Reciprocal Rank Fusion)

**File:** `src/retrieval/hybrid.py`

We combine lexical and semantic retrieval because the two methods capture complementary information. Their raw scores have different scales, so we combine ranking positions instead of adding raw scores directly.

```text
RRF(movie) = sum(1 / (60 + rank))
```

The sum includes each retrieval method in which the movie appears. Ranks start at 1. We retrieve at least 50 candidates per method, combine records by unique movie ID, and sort by the fused score. This is also the baseline used in the full recommendation pipeline.

### 4. Query understanding and reference lookup

**Files:** `src/query/parser.py`, `src/query/movie_lookup.py`

The rule-based parser uses regular expressions and a vocabulary of supported attributes to classify queries into four types:

| Type | Example |
| --- | --- |
| General | Detective murder mystery |
| Reference | Something like Interstellar |
| Preference | A funny movie without romance |
| Comparative | Like Inception, but scarier |

The parser extracts reference titles and detects whether the user wants more or less of a supported attribute. It recognizes common aliases, contractions, and negative expressions such as `less`, `not`, and `without`.

The ten supported attributes are scary, funny, romantic, emotional, dark, action, suspenseful, lighthearted, fast-paced, and slow-paced.

Reference titles are looked up in the local dataset after converting them to lowercase, removing punctuation, and normalizing whitespace. If a title is not found, the full recommender displays an error rather than guessing a different movie.

### 5. Query expansion

**File:** `src/query/expansion.py`

For reference and comparative queries, we construct a new query from the reference movie's genres, keywords, and overview. This retrieves movies based on their characteristics rather than simply matching the reference title. The reference movie is excluded from the final recommendations.

For comparative queries, requested changes are stored separately and applied during reranking. For example, `Like Inception, but scarier` first retrieves movies similar to Inception, then rewards candidates with higher estimated scariness.

For ordinary preference queries, we remove negative preference phrases from the retrieval text while retaining them for reranking. We also expand positive attributes with related words. For example, `cozy` is expanded with terms such as `heartwarming`, `uplifting`, `feel-good`, `comedy`, and `family`. This helps avoid retrieving movies just because their metadata includes a word that the user wanted to avoid.

### 6. Attribute scoring

**File:** `src/ranking/attributes.py`

The dataset does not provide explicit measurements of how scary, funny, or emotional a movie is. We define an attribute profile for each supported attribute, consisting of weighted genres, keywords, and a semantic description.

Each score is calculated using three signals:

- Genre score: the maximum weight of a matching genre in the attribute profile.
- Keyword score: the number of matching profile terms in the keywords and overview, divided by 3 and capped at 1.
- Semantic score: cosine similarity between the movie text and attribute description, rescaled to the range 0–1.

```text
Attribute score = 0.3 * Genre score
                + 0.3 * Keyword score
                + 0.4 * Semantic score
```

We cache attribute embeddings and recently computed movie embeddings to avoid repeated computations. The resulting scores are heuristic estimates, not human ratings or probabilities.

### 7. Preference-aware reranking

**File:** `src/ranking/reranker.py`

The full pipeline retrieves a candidate pool of approximately 50 movies. We min-max normalize their RRF scores to the range 0–1. If all RRF scores are equal, each movie is assigned a normalized relevance score of 1.

For ordinary preferences, satisfaction is the attribute score if the user wants more of it, or `1 - attribute score` if the user wants less.

For comparative preferences, we calculate the difference between the candidate movie's attribute score and the reference movie's score. We reverse the difference for a decreasing preference so that a positive difference always favors the requested direction.

```text
Preference satisfaction = 1 / (1 + exp(-10 * Difference))
```

The sigmoid makes comparative differences around the reference movie more influential. For multiple preferences, we average the individual satisfaction scores.

The final ranking uses the default weights of 60% relevance and 40% preference satisfaction:

```text
Final score = 0.6 * Normalized relevance + 0.4 * Preference satisfaction
```

If no preferences are detected, we preserve the hybrid ranking for the retrieval query. Preferences are soft ranking signals, not strict filters, so a highly relevant movie may still rank well even if it does not satisfy every preference.

### 8. Backend integration

**File:** `src/recommender.py`

The `recommend_movies(query, top_k=5, preference_weight=0.4)` function connects all the backend components. It returns the original query, query type, reference movie, detected preferences, expanded query, ranked recommendations, and error information when applicable.

Each recommended movie includes its ID, title, overview, genres, keywords, and RRF score. If preference-aware reranking was applied, the result also includes normalized relevance, preference satisfaction, and final scores.

### 9. Frontend implementation

**Files:** `app.py`, `.streamlit/config.toml`, `movie_cat.gif`

The frontend is built in Python using Streamlit. It calls the existing retrieval and recommendation functions directly, without requiring a separate backend server or external API.

The interface supports a natural-language search box, clickable example queries, retrieval-method and result-count controls, ranked recommendation cards, query interpretation, and expandable ranking details. It also handles empty searches, missing reference movies, and runtime errors.

Movie explanations use actual dataset metadata, including shared genres and keywords, words found in movie metadata, and the backend's estimated attribute scores. For comparative queries, the explanation also compares each movie's estimated attribute score with the reference movie's score. It can indicate when a recommendation does not move in the requested direction.

The app imports backend modules on demand, caches movie display metadata, and saves search results in Streamlit session state. This allows results to remain visible during interface interactions without running the search again. The interface uses a cream and rose color palette, rounded styling, local system fonts, and a local animated cat mascot.

## Repository structure

```text
movie-recommender/
├── app.py                         # Streamlit application
├── movie_cat.gif                   # Local UI mascot
├── .streamlit/
│   └── config.toml                 # Theme settings
├── data/
│   ├── tmdb_5000_movies.csv
│   ├── tmdb_5000_credits.csv
│   └── cache/                      # Generated embedding cache
├── src/
│   ├── query/
│   │   ├── parser.py
│   │   ├── movie_lookup.py
│   │   └── expansion.py
│   ├── ranking/
│   │   ├── attributes.py
│   │   └── reranker.py
│   ├── retrieval/
│   │   ├── bm25.py
│   │   ├── semantic.py
│   │   └── hybrid.py
│   └── recommender.py
├── evaluation/
├── tests/
├── requirements.txt
└── README.md
```

## Testing and evaluation

### Qualitative backend testing

During development, we completed nine backend smoke tests covering general queries, reference queries, positive and negative preferences, multiple preferences, missing reference movies, and semantic retrieval. All nine executed successfully in the team's reported backend tests. These are functional and qualitative checks, not a formal measurement of retrieval effectiveness.

Some examples from our backend testing are shown below. Exact rankings can vary with changes to the dataset, model, or implementation.

| Query | Observed result |
| --- | --- |
| `Detective murder mystery` | BM25 returned movies including Sherlock Holmes and Insomnia. Hybrid retrieval placed Murder by Numbers first. |
| `A lonely person finding connection through technology` | Hybrid retrieval and the full recommender returned Her as the top result. |
| `Something like Interstellar` | Reference expansion returned Mission to Mars, 2001: A Space Odyssey, and Lost in Space among the top results. |
| `Like The Dark Knight, but funnier` | The reference-expanded ranking contained no Comedy-genre movies in the top five before preference-aware reranking. The final reranker promoted two Comedy-genre movies, Batman and Defendor, to the top two positions. |
| `Like Inception, but scarier` | Four of the top five final recommendations had higher estimated scariness than Inception. The top result, The Net, remained less scary by our estimator because retrieval relevance also influenced the ranking. |
| `Like Interstellar, but less emotional` | All five top recommendations received comparative preference satisfaction scores above 0.96 in the reported test. |
| `A cozy movie that isn't too slow` | Negative preference removal and positive expansion removed misleading top title matches such as Slow Burn and Slow West. Some results were still imperfect matches for coziness. |

The tests suggest that separating reference similarity from requested modifications is useful. We do not claim that the sigmoid alone caused all improvements, because we also changed the preference weight during development.

### Manual frontend testing

Set the result count to 5 for the following checks unless otherwise indicated. Click **Find movies** after changing the query or method. Use **Ranking details** to inspect the scores and, for the full recommender, **How we understood your search** to verify interpretation.

| Retrieval method | Query or action | Expected behavior |
| --- | --- | --- |
| BM25 | `Detective murder mystery` | Keyword-relevant movies; positive BM25 scores in descending order. |
| Semantic search | `A lonely person finding connection through technology` | Thematically related movies; cosine similarity scores in descending order. |
| Hybrid (RRF) | `A lonely person finding connection through technology` | Fused rankings, no duplicate movie IDs, descending RRF scores. Her was first in the reported test. |
| Full recommender | `A lonely person finding connection through technology` | General query, no reference or preferences; same ranking as Hybrid (RRF) for the same query. |
| Full recommender | `Something like Interstellar` | Reference query; metadata-expanded query; Interstellar is excluded. |
| Full recommender | `Like The Dark Knight` | Reference-only query; no preference-aware score. Record the top five for the next comparison. |
| Full recommender | `Like The Dark Knight, but funnier` | Comparative query, more funny; same expanded retrieval query as the reference-only search, but preference-aware scores and an adjusted ranking. |
| Full recommender | `Like Inception, but scarier` | Comparative query, more scary; explanations compare candidates with Inception. |
| Full recommender | `Like Interstellar, but less emotional` | Comparative query, less emotional; explanations compare candidates with Interstellar. |
| Full recommender | `A cozy movie that isn't too slow` | Preference query; more lighthearted and less slow-paced; negative phrase is removed from the expanded text and preserved for reranking. |
| Full recommender | `Like Inception, but less scary and funnier` | Comparative query; two detected preferences and explanations for both. |
| Full recommender | `A science fiction movie with less action` | Preference query, less action; softer preference ranking, not guaranteed exclusion of Action movies. |
| Full recommender | `Like Knives Out, but scarier` | Missing reference movie warning; no stale recommendations displayed. |
| BM25 | `zzzxxyyqqq` | No matching movies message; no crash. |
| Full recommender | Submit an empty or whitespace-only query | Helpful warning; previous search results cleared. |
| Any mode | Switch from 5 to 10 to 20 results and submit a new search each time | Up to the requested number of results; displayed count matches the number of cards. |
| Any mode | Click an example query button, then Find movies | Example fills the search input and the submitted results correspond to that query. |
| Any mode | Expand ranking details and adjust sidebar settings | Prior results remain visible until a new search is submitted; results retain the method used for that search. |

Also verify that the mascot and theme display, the site starts from a fresh clone, and the first semantic search completes after dependencies and model assets are installed. Ranking scores should not be interpreted as user ratings, match percentages, or probabilities.

### Formal evaluation plan

Our proposal includes measuring Precision@10 (the proportion of the top ten movies judged relevant) and NDCG@10 (ranking quality using graded relevance judgments). We plan to compare BM25, semantic retrieval, hybrid retrieval, hybrid retrieval with query expansion, and the full preference-aware system using human judgments of both relevance and preference satisfaction.

The backend report documents qualitative results and the planned formal evaluation; no completed Precision@10 or NDCG@10 values are reported here.

## Limitations and future work

- The local dataset does not contain every movie, especially recent releases. A future TMDB API integration could expand coverage.
- The rule-based parser supports a limited set of attributes and phrasing patterns. Fuzzy title matching, broader negation handling, and more complex language interpretation could improve it.
- Attribute estimates rely on available genres, keywords, and overviews. Subjective properties such as humor, coziness, and pacing may not match every viewer's interpretation.
- Reranking can only reorder retrieved candidates. High relevance can outweigh weak preference satisfaction, and averaging multiple preferences can hide poor satisfaction of an individual preference.
- Our ranking weights were selected heuristically. Formal evaluation and controlled experiments could help tune these weights.
- Future versions could support conversational follow-up queries, user-specific preferences, feedback-based personalization, and additional movie metadata.

## Conclusion

Our system combines traditional lexical retrieval with semantic similarity and explicit query understanding. By separating candidate retrieval from preference-aware reranking, we can support movie searches that go beyond ordinary keyword matching, including comparative and negative preferences. The Streamlit frontend makes these techniques accessible and shows how each query is interpreted and ranked.
