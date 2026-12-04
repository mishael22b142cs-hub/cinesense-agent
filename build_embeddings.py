"""
Builds the real vector-search index for CineSense Agent's recommender.

Replaces the old CountVectorizer + cosine_similarity approach (see build_models.py,
kept for comparison) with:
  - sentence-transformers (all-MiniLM-L6-v2) for semantic embeddings of each movie's
    overview/genres/keywords/cast/director "tags" string
  - FAISS (IndexFlatIP over L2-normalized vectors = cosine similarity, exact search)
    as the actual vector database

Run this once to produce models/catalog.pkl, models/embeddings.npy and
models/movie_index.faiss, which steps3_agent.py loads at startup.

NOTE: torch/sentence-transformers/pandas currently fail to import on this machine
(Windows Application Control policy blocks their compiled DLLs — the same class of
block already seen with scipy in the churn-prediction project). If `python build_embeddings.py`
raises "An Application Control policy has blocked this file", run this script instead
in Google Colab (see colab_build_models.ipynb) and copy the resulting models/ files back here.
"""
import json

import joblib
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "all-MiniLM-L6-v2"


def names(text, limit=None):
    items = [x["name"] for x in json.loads(text)]
    return items[:limit] if limit else items


def director(text):
    for person in json.loads(text):
        if person["job"] == "Director":
            return person["name"]
    return ""


def build_catalog():
    movies = pd.read_csv("data/tmdb_5000_movies.csv")
    credits = pd.read_csv("data/tmdb_5000_credits.csv")
    df = movies.merge(credits[["movie_id", "cast", "crew"]], left_on="id", right_on="movie_id")

    df["genre_list"] = df["genres"].apply(names)
    df["keyword_list"] = df["keywords"].apply(names)
    df["top_cast"] = df["cast"].apply(lambda t: names(t, 3))
    df["director"] = df["crew"].apply(director)
    df["year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year
    df["overview"] = df["overview"].fillna("")

    def make_tags(row):
        # Natural-language sentence (not a bag of hashtag-like tokens) — embedding
        # models are trained on real sentences, so this reads much closer to what
        # all-MiniLM-L6-v2 saw during pretraining than the old underscore-joined tags string.
        parts = [row["overview"]]
        if row["genre_list"]:
            parts.append("Genres: " + ", ".join(row["genre_list"]) + ".")
        if row["keyword_list"]:
            parts.append("Themes: " + ", ".join(row["keyword_list"][:10]) + ".")
        if row["top_cast"]:
            parts.append("Starring " + ", ".join(row["top_cast"]) + ".")
        if row["director"]:
            parts.append("Directed by " + row["director"] + ".")
        return " ".join(p for p in parts if p)

    df["tags"] = df.apply(make_tags, axis=1)

    catalog = df[["id", "title", "year", "genre_list", "vote_average", "vote_count",
                  "overview", "director", "top_cast", "tags"]].reset_index(drop=True)
    return catalog


def main():
    catalog = build_catalog()
    print(f"Loaded {len(catalog)} movies")

    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(
        catalog["tags"].tolist(),
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # L2-normalize so inner product == cosine similarity
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    joblib.dump(catalog.drop(columns=["tags"]), "models/catalog.pkl")
    np.save("models/embeddings.npy", embeddings)
    faiss.write_index(index, "models/movie_index.faiss")

    print(f"Vector index ready: {index.ntotal} movies, dim={embeddings.shape[1]} ({EMBED_MODEL})")
    print("Saved models/catalog.pkl, models/embeddings.npy, models/movie_index.faiss")


if __name__ == "__main__":
    main()
