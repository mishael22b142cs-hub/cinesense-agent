"""
Pure-stdlib (csv + json only, no pandas/numpy) export of the TMDB 5000 dataset into a
flat, analytics-ready CSV for building a real Power BI / Tableau dashboard on top of
the same CineSense dataset. Deliberately avoids any third-party library so it runs
even where pandas is blocked locally (see README.md).

Output columns are chosen to support concrete dashboard visuals: genre performance,
budget vs. revenue/ROI, rating trends by decade, runtime vs. rating, etc.
"""
import csv
import json

IN_MOVIES = "data/tmdb_5000_movies.csv"
OUT_PATH = "../RESUME_PROJECTS/cinesense_powerbi_data.csv"


def first_name(raw_json):
    try:
        items = json.loads(raw_json)
        return items[0]["name"] if items else ""
    except (ValueError, KeyError, IndexError):
        return ""


def all_names(raw_json, sep="|"):
    try:
        return sep.join(x["name"] for x in json.loads(raw_json))
    except ValueError:
        return ""


def to_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def main():
    rows_out = []
    with open(IN_MOVIES, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            budget = to_float(row["budget"])
            revenue = to_float(row["revenue"])
            runtime = to_float(row["runtime"])
            vote_avg = to_float(row["vote_average"])
            vote_count = to_float(row["vote_count"])
            popularity = to_float(row["popularity"])
            year = row["release_date"][:4] if row["release_date"] else ""

            if budget <= 0 or revenue <= 0 or not year:
                continue  # skip rows with no usable financials for ROI charts

            rows_out.append({
                "title": row["title"],
                "year": int(year),
                "decade": f"{int(year) // 10 * 10}s",
                "main_genre": first_name(row["genres"]) or "Unknown",
                "all_genres": all_names(row["genres"]),
                "budget_millions": round(budget / 1_000_000, 2),
                "revenue_millions": round(revenue / 1_000_000, 2),
                "profit_millions": round((revenue - budget) / 1_000_000, 2),
                "roi": round((revenue - budget) / budget, 3) if budget else 0,
                "runtime_minutes": runtime,
                "vote_average": vote_avg,
                "vote_count": int(vote_count),
                "popularity": round(popularity, 2),
            })

    fieldnames = list(rows_out[0].keys())
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"Wrote {len(rows_out)} movies with budget+revenue to {OUT_PATH}")


if __name__ == "__main__":
    main()
