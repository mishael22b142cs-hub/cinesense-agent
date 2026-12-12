# CineSense Agent

A tool-calling LLM agent (Groq `openai/gpt-oss-120b`) over the TMDB 5000 dataset: it
answers movie questions, recommends similar movies, ranks top movies by genre, and
predicts a hypothetical movie's rating — deciding for itself which of 4 tools to call
and chaining them across multiple steps.

## Architecture

- **Agent loop** (`steps3_agent.py`): a standard tool-calling loop against Groq's
  OpenAI-compatible chat completions API — the model picks tools, gets JSON results
  back, and keeps going until it has a final answer (max 6 steps).
- **Recommender = real vector search, not keyword matching.** `build_embeddings.py`
  encodes each movie's overview/genres/keywords/cast/director into a sentence with
  `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dim) and indexes it with **FAISS**
  (`IndexFlatIP` over L2-normalized vectors = exact cosine-similarity search). The
  agent's `recommend_similar` tool queries that index directly. The earlier version
  (`build_models.py`, kept for comparison) used `CountVectorizer` bag-of-words +
  `sklearn.metrics.pairwise.cosine_similarity` — exact keyword overlap only, no
  semantic understanding (e.g. it wouldn't connect "heist" and "robbery").
- **Rating predictor = PyTorch MLP vs. Random Forest baseline.** `train_rating_model.py`
  trains a small 2-hidden-layer `nn.Module` (64→32→1) on budget/runtime/year/genre,
  and prints the same R²/MAE for a Random Forest on the identical train/test split as
  a baseline comparison. On this dataset the Random Forest wins (R² 0.295, MAE 0.545
  vs. the MLP's R² -0.012, MAE 0.582 on the same held-out split) — with only 4 features
  and ~3,200 training rows, the MLP has no structural advantage over a tree ensemble
  and the comparison is kept in the repo on purpose, as evidence, not a sales pitch.
- **API** (`api.py`): minimal FastAPI wrapper (`POST /ask`) so the agent is a deployable
  HTTP service, not just a local script.
- **Streamlit UI** (`app.py`): a chat front-end over the same agent loop, deployed on
  Streamlit Community Cloud.
- **Live TMDB fallback**: `search_movie` and `recommend_similar` fall back to the real
  TMDB API (`TMDB_API_KEY` env var) for movies outside the local 2017 Hollywood
  dataset — other languages/industries, newer releases. Fallback results are tagged
  `"source": "live TMDB API"`. Without a key, the agent just reports what's missing.
- **Deployment**: `Dockerfile` + `.github/workflows/deploy.yml` (GitHub Actions builds
  and pushes the image to Amazon ECR on every push to `main`) + `DEPLOYMENT.md`
  (step-by-step AWS CLI commands to run an AWS App Runner service from that image,
  with auto-redeploy on new pushes — real CI/CD, not a one-off deploy).

## Running locally

```bash
cd cinesense-agent
python -m venv .venv && .venv/Scripts/activate      # or source .venv/bin/activate
pip install -r requirements.txt
# put your real keys in .env: GROQ_API_KEY=...  TMDB_API_KEY=... (optional, free at themoviedb.org/settings/api)
python steps3_agent.py                 # runs the 5 example questions
uvicorn api:app --reload               # or serve it as an API, http://127.0.0.1:8000/docs
```

## Rebuilding the models

The built artifacts (`models/catalog.pkl`, `embeddings.npy`, `movie_index.faiss`,
`rating_model_torch.pt`, `rating_feature_pipeline.pkl`) are committed to this repo,
so a fresh clone works without rebuilding anything. To regenerate them (e.g. after
changing the data or the model code):

```bash
python build_embeddings.py       # -> models/catalog.pkl, embeddings.npy, movie_index.faiss
python train_rating_model.py     # -> models/rating_model_torch.pt, rating_feature_pipeline.pkl
```
`colab_build_models.ipynb` runs the same two steps in Google Colab, for a quick
rebuild without a local Python/torch setup.

## Deploying to AWS

See `DEPLOYMENT.md` for exact AWS CLI commands (ECR + App Runner, auto-deploy via
GitHub Actions on every push to `main`).

## Dashboard (Power BI)

`build_powerbi_export.py` exports a clean, flat CSV of 3,200+ movies with
budget/revenue/ROI/rating/genre/decade for building an actual Power BI dashboard
(pages, visuals and DAX measures kept separately, outside this repo).

## Dataset

[TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) (Kaggle).
