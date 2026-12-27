"""Completa y corrige la metadata de las películas del modelo con la ficha de Letterboxd.

movies_slug_clean.json se armó buscando en TMDB por título y año: hay películas del modelo sin
metadata y otras con la de una película distinta. La ficha /film/{slug}/ trae el id de TMDB exacto,
así que no hay que buscar nada. Verificado contra el HTML real (dic. 2026):
  - body[data-tmdb-id][data-tmdb-type], a[href*="imdb.com/title/"]
  - script[type="application/ld+json"]: nombre, fecha, sinopsis, géneros, directores, actores,
    idioma, duración y número de ratings

Dos pasos (desde NaRec-pipeline/):
  1. Descarga reanudable a un .jsonl, una línea por película. Baja las que no tienen metadata y las
     sospechosas (título o año distinto del que muestra Letterboxd).
       nohup ~/myenv/bin/python ../recoleccion/scrapper/fetch_film_metadata.py > logs/film_metadata.log 2>&1 &
  2. --merge escribe un archivo NUEVO; el original no se modifica. Agrega las que faltaban y reemplaza
     solo aquellas cuyo id de TMDB no coincide con el de Letterboxd. Si la ficha no trae id de TMDB
     (miniseries: la búsqueda original solo miraba películas), se compara el de IMDb.
       ~/myenv/bin/python ../recoleccion/scrapper/fetch_film_metadata.py --merge

Limitaciones: Letterboxd no trae las palabras clave ni los votos de TMDB. Quedan vacías y en None;
el número de ratings de Letterboxd se guarda aparte en "lbx_ratings".
"""

import argparse
import collections
import json
import os
import random
import re
import sys
import time
import unicodedata

MAX_ACTORS = 5


def norm(t):
    t = unicodedata.normalize("NFKD", (t or "").lower())
    return "".join(c for c in t if c.isalnum())


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def parse_film(html, slug):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    tag = soup.select_one('script[type="application/ld+json"]')
    raw = tag.string if tag else ""
    ld = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    imdb = soup.select_one('a[href*="imdb.com/title/"]')
    imdb = re.search(r"tt\d+", imdb["href"]) if imdb else None
    dur = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?", ld.get("duration") or "")
    tmdb_id = soup.body.get("data-tmdb-id")
    og = soup.select_one('meta[property="og:title"]')
    year = re.search(r"\((\d{4})\)\s*$", og["content"]) if og else None
    names = lambda k: [p["name"] for p in ld.get(k) or [] if p.get("name")]
    return {
        "slug": slug,
        "tmdb_id": int(tmdb_id) if tmdb_id else None,
        "tmdb_type": soup.body.get("data-tmdb-type"),
        "imdb_id": imdb.group(0) if imdb else None,
        "title": (ld.get("name") or "").strip(),
        "year": year.group(1) if year else (ld.get("dateCreated") or "")[:4],
        "overview": (ld.get("description") or "").strip(),
        "runtime": int(dur.group(1) or 0) * 60 + int(dur.group(2) or 0) if dur else None,
        "original_language": (ld.get("inLanguage") or [""])[0],
        "genres": ld.get("genre") or [],
        "directors": names("director"),
        "actors": names("actor")[:MAX_ACTORS],
        "keywords": [],
        "tmdb_rating": None,
        "tmdb_votes": None,
        "lbx_ratings": (ld.get("aggregateRating") or {}).get("ratingCount"),
        "found": True,
        "source": "letterboxd",
    }


def targets(args):
    """{slug: motivo} de las películas del modelo que hay que bajar, por número de usuarios."""
    split, movies = load(args.split), load(args.movies)
    count = collections.Counter(i["movie"] for part in split.values() for i in part)
    shown = {}
    for f in sorted(os.listdir(args.reviews_dir)):
        if f.endswith(".json"):
            for r in load(os.path.join(args.reviews_dir, f)).get("reviews", []):
                shown.setdefault(r.get("movie_slug"), (r.get("movie_title"), str(r.get("movie_year") or "")))
    out = {}
    for slug, _ in sorted(count.items(), key=lambda x: (-x[1], x[0])):
        m = movies.get(slug)
        if not m or not m.get("found"):
            out[slug] = "falta"
            continue
        title, year = shown.get(slug, ("", ""))
        if norm(title) not in (norm(m.get("title")), norm(m.get("original_title"))):
            out[slug] = "titulo"
        elif year and year != m.get("year"):
            out[slug] = "anio"
    return out


def read_done(path):
    done = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                done[r["slug"]] = r
    return done


def merge(args):
    movies, got = load(args.movies), read_done(args.out)
    n = collections.Counter()
    for slug, r in got.items():
        old = movies.get(slug)
        if not r.get("found"):
            n["sin ficha"] += 1
        elif not old or not old.get("found"):
            movies[slug] = r
            n["agregadas"] += 1
            n["agregadas sin sinopsis"] += not r["overview"]
        elif r["tmdb_id"] is None and r["imdb_id"] and r["imdb_id"] == old.get("imdb_id"):
            n["ya eran correctas"] += 1
        elif r["tmdb_type"] == "movie" and r["tmdb_id"] == old.get("tmdb_id"):
            n["ya eran correctas"] += 1
        else:
            movies[slug] = r
            n["reemplazadas"] += 1
    with open(args.merged + ".tmp", "w", encoding="utf-8") as f:
        json.dump(movies, f, indent=2, ensure_ascii=False)
    os.replace(args.merged + ".tmp", args.merged)
    print(f"{args.merged}: {len(movies)} películas ·", dict(n))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reviews-dir", default="data/letterboxd_scraped/reviews")
    ap.add_argument("--movies", default="data/movies/movies_slug_clean.json")
    ap.add_argument("--split", default="data/pilot_runs/pca/data/split.json",
                    help="partición de una corrida: define qué películas usa el modelo")
    ap.add_argument("--out", default="data/movies/letterboxd_film_metadata.jsonl")
    ap.add_argument("--merged", default="data/movies/movies_slug_fixed.json")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="solo contar qué se bajaría")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--min-delay", type=float, default=3.0)
    ap.add_argument("--max-delay", type=float, default=5.0)
    ap.add_argument("--lbx-dir", default=os.environ.get(
        "LBX_DIR", os.path.expanduser("~/gpt_bots/letterboxd/reviews_scraper")))
    args = ap.parse_args()
    if args.merge:
        return merge(args)

    want = targets(args)
    done = read_done(args.out)
    todo = [s for s in want if s not in done][:args.limit]
    print(f"{len(want)} por revisar {dict(collections.Counter(want.values()))} · pendientes {len(todo)}", flush=True)
    if args.dry_run:
        return

    sys.path.insert(0, args.lbx_dir)
    import lbx_http  # noqa: E402

    failed = 0
    with open(args.out, "a", encoding="utf-8") as f:
        for k, slug in enumerate(todo, 1):
            html = lbx_http.fetch(f"/film/{slug}/")
            try:
                rec = parse_film(html, slug) if html else None
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                print(f"  {slug}: no se pudo leer la ficha ({e!r})", flush=True)
                rec = None
            if rec:
                rec["reason"] = want[slug]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                failed = 0
            else:   # no se anota: se reintenta al volver a correr
                failed += 1
                if failed >= 15:
                    sys.exit("15 fallos seguidos: me detengo (¿bloqueo de Letterboxd?)")
            if k % 50 == 0 or k == len(todo):
                print(f"[{k}/{len(todo)}] {slug}", flush=True)
            time.sleep(max(random.uniform(args.min_delay, args.max_delay), lbx_http._delay))
    print("LISTO", flush=True)


if __name__ == "__main__":
    main()
