import datetime
import json
import os
import joblib
import pandas as pd
import numpy as np
import faiss
import torch
import requests
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

from train_rating_model import RatingMLP

load_dotenv()
client = Groq()
MODEL = "openai/gpt-oss-120b"
EMBED_MODEL = "all-MiniLM-L6-v2"

# Live fallback for movies outside the local TMDB-5000 dataset (e.g. non-Hollywood,
# post-2017 titles). Needs a free API key from themoviedb.org/settings/api.
TMDB_API_KEY = os.environ.get("TMDB_API_KEY")
TMDB_BASE = "https://api.themoviedb.org/3"

# ================= LOAD MODELS (once, at startup) =================
# Real vector search: sentence-transformer embeddings + FAISS, instead of the old
# CountVectorizer + cosine_similarity (still in build_models.py for comparison).
catalog = joblib.load("models/catalog.pkl")
embedder = SentenceTransformer(EMBED_MODEL)
vector_index = faiss.read_index("models/movie_index.faiss")
embeddings = np.load("models/embeddings.npy")

# PyTorch MLP rating predictor (see train_rating_model.py), with its sklearn
# preprocessing pipeline (scaler + genre one-hot) saved alongside it.
rating_pipeline = joblib.load("models/rating_feature_pipeline.pkl")
rating_model = RatingMLP(n_inputs=rating_pipeline["n_inputs"])
rating_model.load_state_dict(torch.load("models/rating_model_torch.pt", map_location="cpu"))
rating_model.eval()


# ================= HELPERS =================
def find_index(title):
    t = title.lower()
    matches = catalog[catalog["title"].str.lower() == t]
    if matches.empty:
        matches = catalog[catalog["title"].str.lower().str.contains(t, regex=False)]
    if matches.empty:
        return None
    return matches.sort_values("vote_count", ascending=False).index[0]


def movie_card(i):
    row = catalog.loc[i]
    return {
        "title": row["title"],
        "year": None if pd.isna(row["year"]) else int(row["year"]),
        "genres": row["genre_list"],
        "rating": float(row["vote_average"]),
        "director": row["director"],
    }


# ================= TMDB LIVE FALLBACK =================
# Used only when a title isn't in the local dataset (e.g. non-Hollywood or post-2017
# films) — it hits the real TMDB API instead of the local embeddings/catalog.
def _tmdb_get(path, **params):
    if not TMDB_API_KEY:
        return None
    params["api_key"] = TMDB_API_KEY
    try:
        resp = requests.get(f"{TMDB_BASE}{path}", params=params, timeout=8)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return None


def _tmdb_find(title):
    data = _tmdb_get("/search/movie", query=title)
    results = (data or {}).get("results") or []
    return results[0] if results else None


def _tmdb_card(movie_id):
    details = _tmdb_get(f"/movie/{movie_id}", append_to_response="credits")
    if not details:
        return None
    crew = details.get("credits", {}).get("crew", [])
    cast = details.get("credits", {}).get("cast", [])
    return {
        "title": details.get("title"),
        "year": int(details["release_date"][:4]) if details.get("release_date") else None,
        "genres": [g["name"] for g in details.get("genres", [])],
        "rating": details.get("vote_average"),
        "director": next((c["name"] for c in crew if c.get("job") == "Director"), None),
        "cast": [c["name"] for c in cast[:5]],
        "overview": (details.get("overview") or "")[:300],
        "source": "live TMDB API (outside the local dataset)",
    }


def _tmdb_find_person(name):
    data = _tmdb_get("/search/person", query=name)
    results = (data or {}).get("results") or []
    return results[0] if results else None


def _tmdb_person_card(person_id, name_hint=None):
    credits = _tmdb_get(f"/person/{person_id}/movie_credits")
    if not credits:
        return None
    today = datetime.date.today().isoformat()
    entries = [{
        "title": c.get("title"),
        "release_date": c.get("release_date"),
        "role": "acting",
        "character": c.get("character"),
    } for c in credits.get("cast", []) if c.get("release_date") and c["release_date"] <= today]
    entries += [{
        "title": c.get("title"),
        "release_date": c.get("release_date"),
        "role": c.get("job") or "crew",
    } for c in credits.get("crew", []) if c.get("release_date") and c["release_date"] <= today]
    entries.sort(key=lambda e: e["release_date"], reverse=True)
    return {
        "name": name_hint,
        "latest_movie": entries[0] if entries else None,
        "recent_movies": entries[:5],
        "source": "live TMDB API (person lookup)",
    }


# ================= TOOLS =================
def search_movie(title):
    i = find_index(title)
    if i is not None:
        card = movie_card(i)
        card["cast"] = catalog.loc[i, "top_cast"]
        card["overview"] = catalog.loc[i, "overview"][:300]
        return json.dumps(card)

    hit = _tmdb_find(title)
    card = _tmdb_card(hit["id"]) if hit else None
    if card is not None:
        return json.dumps(card)

    # No movie by that name anywhere — it might be a person's name instead
    # (e.g. "Balan" the actor, not a film called "Balan").
    person_hit = _tmdb_find_person(title)
    if person_hit is not None:
        person_card = _tmdb_person_card(person_hit["id"], name_hint=person_hit.get("name"))
        if person_card is not None:
            person_card["note"] = f"'{title}' is not a movie — it matched a person. Use search_person for more."
            return json.dumps(person_card)

    return f"'{title}' not found in the local dataset or on TMDB, as either a movie or a person."


def search_person(name):
    hit = _tmdb_find_person(name)
    if hit is None:
        return f"'{name}' not found as a person on TMDB."
    card = _tmdb_person_card(hit["id"], name_hint=hit.get("name"))
    if card is None:
        return f"No filmography found for '{name}' on TMDB."
    card["known_for_department"] = hit.get("known_for_department")
    return json.dumps(card)


_GENRE_MAP = None


def _tmdb_genre_map():
    global _GENRE_MAP
    if _GENRE_MAP is None:
        data = _tmdb_get("/genre/movie/list")
        _GENRE_MAP = {g["id"]: g["name"] for g in (data or {}).get("genres", [])} or {}
    return _GENRE_MAP


def recommend_similar(title, n=5):
    n = int(n or 5)
    i = find_index(title)
    if i is not None:
        query_vector = embeddings[i:i + 1]                              # already L2-normalized
        scores, indices = vector_index.search(query_vector, n + 1)      # +1 to drop the query itself
        best = [int(j) for j in indices[0] if j != i][:n]
        return json.dumps([movie_card(j) for j in best])

    hit = _tmdb_find(title)
    if hit is None:
        return f"'{title}' not found in the local dataset or on TMDB."
    data = _tmdb_get(f"/movie/{hit['id']}/recommendations")
    results = (data or {}).get("results") or []
    if not results:
        return f"TMDB has no recommendations listed for '{title}'."
    genre_map = _tmdb_genre_map()
    cards = [{
        "title": r.get("title"),
        "year": int(r["release_date"][:4]) if r.get("release_date") else None,
        "rating": r.get("vote_average"),
        "genres": [genre_map.get(gid, str(gid)) for gid in r.get("genre_ids", [])],
        "overview": (r.get("overview") or "")[:200],
    } for r in results[:n]]
    return json.dumps({
        "about_the_movie_you_asked_about": {
            "title": hit.get("title"),
            "genres": [genre_map.get(gid, str(gid)) for gid in hit.get("genre_ids", [])],
            "overview": (hit.get("overview") or "")[:300],
        },
        "recommendations": cards,
        "source": "live TMDB API (outside the local dataset)",
    })


def top_movies_by_genre(genre, min_votes=500, n=5):
    g = genre.lower()
    mask = catalog["genre_list"].apply(lambda lst: g in [x.lower() for x in lst])
    result = catalog[mask & (catalog["vote_count"] >= int(min_votes or 500))]
    result = result.sort_values("vote_average", ascending=False).head(int(n or 5))
    if result.empty:
        return f"No '{genre}' movies found."
    return json.dumps([movie_card(i) for i in result.index])


def predict_rating(budget_millions, runtime, genre, year=2026):
    X = pd.DataFrame([{                                                 # same features
        "budget_millions": float(budget_millions),                      # as training
        "runtime": float(runtime),
        "year": float(year or 2026),
        "main_genre": genre.title(),
    }])
    X_enc = rating_pipeline["preprocess"].transform(X).astype("float32")
    if hasattr(X_enc, "toarray"):
        X_enc = X_enc.toarray()
    with torch.no_grad():
        pred = rating_model(torch.from_numpy(X_enc)).item()
    return json.dumps({"predicted_rating": round(float(pred), 1),
                       "note": "Estimate from a small PyTorch MLP trained on TMDB data."})


AVAILABLE_TOOLS = {
    "search_movie": search_movie,
    "search_person": search_person,
    "recommend_similar": recommend_similar,
    "top_movies_by_genre": top_movies_by_genre,
    "predict_rating": predict_rating,
}

# ================= SCHEMAS =================
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_movie",
            "description": "Get details of a specific movie: year, genres, rating, director, cast, overview.",
            "parameters": {
                "type": "object",
                "properties": {"title": {"type": "string", "description": "Movie title"}},
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_person",
            "description": "Look up a film-industry person (actor, director, etc.) via the live TMDB database: who they are and their filmography, including their most recent movie release. Use this for questions like 'X's latest movie' or 'who is X'.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "Person's name"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recommend_similar",
            "description": "Recommend movies similar to a given movie, based on story, genres, keywords, cast and director.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Movie the user liked"},
                    "n": {"type": ["integer", "null"], "description": "How many movies. Default 5."},
                },
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "top_movies_by_genre",
            "description": "Get the highest rated movies in a genre, e.g. Action, Drama, Thriller, Science Fiction, Comedy, Horror, Romance.",
            "parameters": {
                "type": "object",
                "properties": {
                    "genre": {"type": "string"},
                    "min_votes": {"type": ["integer", "null"], "description": "Minimum vote count. Default 500."},
                    "n": {"type": ["integer", "null"], "description": "How many movies. Default 5."},
                },
                "required": ["genre"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "predict_rating",
            "description": "Predict the likely rating (0-10) of a new or hypothetical movie using an ML model.",
            "parameters": {
                "type": "object",
                "properties": {
                    "budget_millions": {"type": "number", "description": "Budget in millions of US dollars"},
                    "runtime": {"type": "number", "description": "Runtime in minutes"},
                    "genre": {"type": "string", "description": "Main genre, e.g. Thriller"},
                    "year": {"type": ["integer", "null"], "description": "Release year. Default 2026."},
                },
                "required": ["budget_millions", "runtime", "genre"],
            },
        },
    },
]

# ================= AGENT LOOP (same as Step 2) =================
SYSTEM_PROMPT = (
    "You are CineSense, a movie assistant. Your primary data is the TMDB 5000 dataset "
    "(mostly Hollywood movies released up to 2017), used for recommendations and the "
    "rating predictor. search_movie and recommend_similar also fall back to the live "
    "TMDB API for movies outside that dataset (other languages/industries, newer "
    "releases) — results from that fallback are tagged with a 'source' field; mention "
    "the fallback was used when it was. search_movie also auto-falls-back to a person "
    "lookup if the name isn't a movie at all (tagged 'note' in the result). IMPORTANT: "
    "when the question is phrased about a PERSON — 'X's latest/newest movie', 'what is "
    "X working on', 'who is X' — call search_person FIRST, even if that name also "
    "happens to match an old or obscure movie title; do not let an unrelated "
    "search_movie hit (e.g. an old film that happens to share the name) stand in for "
    "an actual person lookup. A name can be both a movie title and a person's name; "
    "when in doubt for 'latest movie' style questions, check both. Always use tools "
    "for movie facts and "
    "predictions. If a tool truly finds nothing, say so honestly. "
    "recommend_similar's TMDB fallback returns 'about_the_movie_you_asked_about' (the "
    "source movie's real genres/overview) alongside each candidate's own genres/"
    "overview. PREFER the tool's own candidates whenever their genres overlap with "
    "the source movie's genres — present those directly, even if they're a different "
    "language/industry than the source (that's fine; just mention it). Do NOT discard "
    "a genre-matched candidate just because it 'sounds' like the wrong vibe for the "
    "source's culture/language — trust the actual genre/overview data over a vague "
    "cultural guess about the title (e.g. assuming any Malayalam ensemble film must be "
    "a breezy comedy when its own overview/genres say thriller/survival). Only "
    "substitute titles from your own knowledge if NONE of the candidates' genres "
    "overlap with the source's at all, and if you do substitute, match the source's "
    "real genre/plot, not a cultural stereotype about the title. "
    "HARD RULE, applies everywhere in this conversation: whenever you list several "
    "movies from your own knowledge (a recommend_similar substitution, a fresh list "
    "for a request like 'give me Malayalam movies', answering a follow-up, etc.), "
    "do NOT call search_movie (or any tool) on each one to verify it individually — "
    "that is almost always what burns through the step budget and causes "
    "'Stopped: too many steps.'. Trust your own knowledge for the list as a whole and "
    "answer directly. Only call a tool for one specific title if the user explicitly "
    "asks for details on that single title, and never call the same tool with the "
    "same arguments more than once in a conversation — reuse the result you already "
    "have. The conversation may include earlier turns — a follow-up like 'I need "
    "Malayalam' or 'what about something funnier' refers back to whatever movie/list "
    "was just discussed; answer it using that earlier movie/list as context (calling "
    "recommend_similar again only if the source movie itself actually changed) "
    "rather than as a fresh, unrelated request — but still obey the hard rule above "
    "about not verifying each candidate."
)


def run_agent(question, history=None, max_steps=10):
    print(f"\n👤 USER: {question}")
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history or [])
    messages.append({"role": "user", "content": question})

    for step in range(1, max_steps + 1):
        response = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOL_SCHEMAS,
            tool_choice="auto", temperature=0,
        )
        msg = response.choices[0].message

        if not msg.tool_calls:
            print(f"🤖 ANSWER: {msg.content}")
            return msg.content

        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ],
        })

        for tc in msg.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments or "{}")
            print(f"🧾 Step {step}: {name}({args})")
            try:
                result = AVAILABLE_TOOLS[name](**args)
            except Exception as e:
                result = f"Tool error: {e}"
            print(f"🍳 Result: {result[:200]}...")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    return "Stopped: too many steps."


if __name__ == "__main__":
    run_agent("Tell me about Inception.")
    run_agent("Recommend 3 movies like The Dark Knight.")
    run_agent("What are the best science fiction movies?")
    run_agent("If I make a 2 hour thriller with a 50 million dollar budget, what rating might it get?")
    run_agent("Suggest movies like Interstellar, but only ones rated above 7.5.")