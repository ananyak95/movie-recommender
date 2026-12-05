# Movie Recommender — Tutorial Video: Setup and First Search

CS410 course project | Software usage tutorial

## Setup narration

**On screen:** Open the GitHub repository and then show the terminal in the root of the local project. If demonstrating a fresh installation, show:

```bash
git clone https://github.com/ananyak95/movie-recommender.git
cd movie-recommender
```

**Say:** “To run our movie recommender, start by cloning our GitHub repository and opening the project folder. Our application is built in Python using Streamlit. We use the TMDB 5000 movie dataset that is already included in the repository, so you don't need a separate database, a movie API key, or another backend server.”

**On screen:** Show the environment and installation commands (macOS/Linux):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Say:** “Next, create and activate a virtual environment, then install the required Python packages from requirements.txt. If you've already created the environment, you can just activate it. This installs Streamlit for our interface, as well as the packages needed for keyword and semantic retrieval.”

**On screen:** Start the app:

```bash
python -m streamlit run app.py
```

Open the local address shown in the terminal, usually `http://localhost:8501`.

**Say:** “Now run app.py through Streamlit. The website will open locally in your browser. The first search may take longer because the semantic model might need to be downloaded and the movie embeddings need to be generated. Once those are cached, later searches should be faster.”

## Transition into the demonstration

**On screen:** Open the sidebar if it is collapsed, leave the retrieval method on Full recommender and the number of results on 10, then enter `Like Inception, but more emotional` and click **Find movies**.

**Say:** “Here is our main search page. Instead of selecting from a list of genres, users can describe the kind of movie they want in their own words. For example, I'll search for something like Inception, but more emotional. Our application interprets that request, retrieves and ranks relevant movies, and displays recommendations with explanations.”

**On screen:** Once the actual results appear, show the reference movie, detected preferences, and expanded query under **How we understood your search**. Open one movie's **Ranking details**. Use the actual results produced by the application rather than promising any specific movie will appear.

## Troubleshooting note for the tutorial

Include this as a short on-screen note, or narrate it if helpful:

> “If the page opens but you get a missing-module error, make sure you installed all the requirements in the same Python environment. For example, if rank_bm25 is missing, stop the app, activate your virtual environment, and reinstall the requirements. You can also install rank-bm25 directly.”

```bash
python -m pip install -r requirements.txt
# If rank_bm25 is still missing:
python -m pip install rank-bm25
python -m streamlit run app.py
```

## Before recording (team checklist, not narration)

- [ ] Pull the final backend and frontend changes and run the setup from the repository root.
- [ ] Confirm the virtual environment can import Streamlit and BM25 and that the first full-recommender search actually returns results.
- [ ] Run a first semantic search ahead of recording to initialize the model and cache embeddings; mention that a new user may need internet access for this initial setup.
- [ ] Confirm `movie_cat.png` is next to `app.py` and `.streamlit/config.toml` is in place for the intended cream and rose movie-night theme; neither changes the retrieval logic.
- [ ] Test the comparative queries with more and less emotional, a general query, and a nonexistent reference title.
- [ ] Test the retrieval-method selector and result count, submitting a new search after each change.
- [ ] Confirm the final README links to the setup instructions in `FRONTEND.md` or includes the equivalent commands.

The recorded test should show a successful search, not only a successfully loaded homepage. The missing-package error was observed in initial testing; confirm the installation fix locally before recording.
