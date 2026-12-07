"""Baja las 4 películas favoritas del perfil y las películas con corazón (likes) de cada usuario de NaRec.

Selectores verificados contra el HTML real (dic. 2026):
  - favoritas: /{usuario}/  ->  section#favourites [data-item-slug]  (en orden, máx. 4)
  - corazón:   /{usuario}/likes/films/page/N/  ->  ul.poster-list li.posteritem [data-item-slug]
               (72 por página; se sigue mientras exista a.next en .pagination)

Escribe <out>/{usuario}.json = {"username", "favorites": [slug...], "liked": [slug...],
"liked_complete": bool, "fetched_at"}. Usuarios ya bajados se saltan (reanudable).
No toca los datos originales. Usa lbx_http.fetch (curl_cffi + bs4), como refetch_full_reviews.py.

Ejemplo (desde NaRec-pipeline/):
  nohup ~/myenv/bin/python ../recoleccion/scrapper/fetch_favorites.py --out data/favorites > logs/favorites.log 2>&1 &
"""

import argparse
import json
import os
import random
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reviews-dir", default="data/letterboxd_scraped/reviews")
    ap.add_argument("--out", required=True)
    ap.add_argument("--users", nargs="*", help="solo estos usuarios")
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
