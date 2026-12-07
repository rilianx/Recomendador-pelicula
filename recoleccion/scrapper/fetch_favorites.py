"""Baja las 4 películas favoritas del perfil y las películas con corazón (likes) de cada usuario de NaRec.

Selectores verificados contra el HTML real (dic. 2026):
  - favoritas: /{usuario}/  ->  section#favourites [data-item-slug]  (en orden, máx. 4)
  - corazón:   /{usuario}/likes/films/page/N/  ->  ul.poster-list li.posteritem [data-item-slug]
               (72 por página; se sigue mientras exista a.next en .pagination)

  - listas:    /{usuario}/lists/page/N/  ->  h2 a[href*="/list/"] (título); contenido con el mismo
               selector de la grilla en /{usuario}/list/{slug}/page/N/  (modo --lists)

Escribe <out>/{usuario}.json = {"username", "favorites": [slug...], "liked": [slug...],
"liked_complete": bool, "fetched_at"}. Usuarios ya bajados se saltan (reanudable).
No toca los datos originales. Usa lbx_http.fetch (curl_cffi + bs4), como refetch_full_reviews.py.

Ejemplo (desde NaRec-pipeline/):
  nohup ~/myenv/bin/python ../recoleccion/scrapper/fetch_favorites.py --out data/favorites > logs/favorites.log 2>&1 &
  ~/myenv/bin/python ../recoleccion/scrapper/fetch_favorites.py --lists --out data/favorite_lists > logs/favorite_lists.log 2>&1
"""

import argparse
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone


def favorites(html):
    from bs4 import BeautifulSoup
    sec = BeautifulSoup(html, "html.parser").select_one("section#favourites")
    if sec is None:
        return []
    return [el["data-item-slug"] for el in sec.select("[data-item-slug]")]


def liked_page(html):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    slugs = [el["data-item-slug"] for el in soup.select("ul.poster-list li.posteritem [data-item-slug]")]
    has_next = soup.select_one(".pagination a.next") is not None
    return slugs, has_next


FAV_LIST_RE = re.compile(
    r"favou?rite|\bfavs?\b|all[\s-]?time|\bgoat\b|comfort|\bmy top\b|that made me|\bfaves?\b",
    re.I)


def list_index(html):
    """[(href, título)] de una página /{usuario}/lists/page/N/, y si hay página siguiente."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    out = [(a["href"], a.get_text(" ", strip=True)) for a in soup.select('h2 a[href*="/list/"]')]
    return out, soup.select_one(".pagination a.next") is not None


def paged_slugs(lbx_http, sleep, base, max_pages):
    """Slugs de una grilla paginada (likes/films o una lista): (slugs, completa)."""
    slugs, page = [], 1
    while page <= max_pages:
        h = lbx_http.fetch(f"{base}page/{page}/")
        sleep()
        if h is None:
            return slugs, False
        s, has_next = liked_page(h)
        slugs.extend(s)
        if not has_next:
            return slugs, True
        page += 1
    return slugs, False


def fetch_lists(lbx_http, sleep, u, max_pages):
    index, page, index_complete = [], 1, False
    while page <= max_pages:
        h = lbx_http.fetch(f"/{u}/lists/page/{page}/")
        sleep()
        if h is None:
            break
        items, has_next = list_index(h)
        index.extend(items)
        if not has_next:
            index_complete = True
            break
        page += 1
    fav = []
    for href, title in index:
        if FAV_LIST_RE.search(title):
            slugs, complete = paged_slugs(lbx_http, sleep, href, max_pages)
            fav.append({"href": href, "title": title, "films": slugs, "complete": complete})
    return {"username": u, "index_complete": index_complete, "all_lists": [{"href": h, "title": t} for h, t in index], "favorite_lists": fav}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reviews-dir", default="data/letterboxd_scraped/reviews")
    ap.add_argument("--out", required=True)
    ap.add_argument("--users", nargs="*", help="solo estos usuarios")
    ap.add_argument("--lists", action="store_true",
                    help="en vez de favoritas/corazón: títulos de todas las listas y contenido de las que "
                         "suenan a favoritas (FAV_LIST_RE); escribe <out>/{usuario}.json")
    ap.add_argument("--redo-incomplete", action="store_true",
                    help="volver a bajar usuarios cuyo archivo quedó con liked_complete=false o lista incompleta "
                         "(típicamente por errores 503 de Letterboxd)")
    ap.add_argument("--no-likes", action="store_true", help="solo favoritas")
    ap.add_argument("--max-pages", type=int, default=200)
    ap.add_argument("--min-delay", type=float, default=3.0)
    ap.add_argument("--max-delay", type=float, default=5.0)
    ap.add_argument("--lbx-dir", default=os.environ.get(
        "LBX_DIR", os.path.expanduser("~/gpt_bots/letterboxd/reviews_scraper")))
    args = ap.parse_args()

    sys.path.insert(0, args.lbx_dir)
    import lbx_http  # noqa: E402

    def sleep():
        time.sleep(max(random.uniform(args.min_delay, args.max_delay), lbx_http._delay))

    users = args.users or sorted(f[:-5] for f in os.listdir(args.reviews_dir) if f.endswith(".json"))
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    for k, u in enumerate(users, 1):
        path = os.path.join(args.out, f"{u}.json")
        if os.path.exists(path):
            if not args.redo_incomplete:
                continue
            with open(path, encoding="utf-8") as f:
                old = json.load(f)
            done = (old.get("index_complete") and all(x["complete"] for x in old["favorite_lists"]) if args.lists
                    else old.get("liked_complete") or args.no_likes)
            if done:
                continue
        if args.lists:
            rec = fetch_lists(lbx_http, sleep, u, args.max_pages)
            rec["fetched_at"] = datetime.now(timezone.utc).isoformat()
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False, indent=1)
            os.replace(path + ".tmp", path)
            print(f"[{k}/{len(users)}] {u}: {len(rec['all_lists'])} listas"
                  f"{'' if rec['index_complete'] else ' (índice incompleto)'}, favoritas: "
                  + "; ".join(f"{x['title']} ({len(x['films'])})" for x in rec["favorite_lists"]), flush=True)
            continue
        html = lbx_http.fetch(f"/{u}/")
        sleep()
        if html is None:
            print(f"[{k}/{len(users)}] {u}: perfil no disponible", flush=True)
            continue
        rec = {"username": u, "favorites": favorites(html), "liked": [], "liked_complete": False}
        if not args.no_likes:
            page, complete = 1, False
            while page <= args.max_pages:
                h = lbx_http.fetch(f"/{u}/likes/films/page/{page}/")
                sleep()
                if h is None:
                    break
                slugs, has_next = liked_page(h)
                rec["liked"].extend(slugs)
                if not has_next:
                    complete = True
                    break
                page += 1
            rec["liked_complete"] = complete
        rec["fetched_at"] = datetime.now(timezone.utc).isoformat()
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
        print(f"[{k}/{len(users)}] {u}: {len(rec['favorites'])} favoritas, {len(rec['liked'])} con corazón"
              f"{'' if rec['liked_complete'] or args.no_likes else ' (incompleto)'} · {time.time() - t0:.0f}s",
              flush=True)


if __name__ == "__main__":
    main()
