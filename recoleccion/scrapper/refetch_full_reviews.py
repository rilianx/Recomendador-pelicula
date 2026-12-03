"""Vuelve a bajar el texto completo de las reseñas truncadas del dataset de NaRec.

El scraper original tomaba el texto de /{usuario}/reviews/page/N/, donde Letterboxd muestra un
extracto de las reseñas largas; el texto guardado termina en "…more" (el enlace que agrega el
JavaScript). Ver SELECTORES_TRUNCAMIENTO.md.

Este script:
  - toma las reseñas cuyo texto termina en "…more" (todas, o solo las que usa el pipeline);
  - baja su página individual /{usuario}/film/{slug}/ y, si el texto no empieza con el extracto
    guardado (el usuario reseñó la película más de una vez), prueba /{slug}/1/, /{slug}/2/, ...;
  - espera entre 3 y 5 s entre peticiones (más si Letterboxd responde 403/429);
  - anota cada resultado en <out>/progress.jsonl, así que se puede cortar y reanudar;
  - con --build escribe --dest/{usuario}.json (por defecto data/letterboxd_scraped/reviews_full): copia de los originales con el texto
    completo en review_text y el extracto original en review_text_preview. Nunca toca los originales.

Las descargas usan lbx_http.fetch del scraper de reseñas de ~/gpt_bots/letterboxd/reviews_scraper
(ruta configurable con --lbx-dir o LBX_DIR). Requiere curl_cffi y beautifulsoup4.

Ejemplos (desde NaRec-pipeline/):
  # piloto: 300 reseñas al azar de las que usa el pipeline
  python ../recoleccion/scrapper/refetch_full_reviews.py --sample 300 --out data/pilot_fulltext
  # descarga de las truncadas de train en segundo plano y luego armar reviews_full/
  nohup python ../recoleccion/scrapper/refetch_full_reviews.py --scope train --out data/refetch > logs/refetch.log 2>&1 &
  python ../recoleccion/scrapper/refetch_full_reviews.py --out data/refetch --build
  # (--build se puede repetir: rehace reviews_full/ con todo lo bajado hasta ese momento)
"""

import argparse
import json
import os
import random
import re
import sys
import time

MORE_MARK = ("…more", "...more")
MAX_NUMBERED = 8  # /film/{slug}/1/ ... /8/


def strip_more(text):
    for m in MORE_MARK:
        if text.endswith(m):
            return text[: -len(m)].rstrip()
    return text


def norm(text):
    """Solo letras y dígitos: el texto viejo perdió espacios alrededor de cursivas y enlaces."""
    return re.sub(r"[\W_]+", "", text.lower())


def body_text(body):
    for br in body.find_all("br"):
        br.replace_with("\n")
    paras = [" ".join(p.get_text().split()) for p in body.find_all("p")]
    paras = [p for p in paras if p]
    return "\n".join(paras) if paras else " ".join(body.get_text().split())


def load_targets(reviews_dir, scope, split_file=None):
    """[(user, index en reviews[], slug, texto guardado)] de las reseñas truncadas.
    scope="train": las de "pipeline" cuyo par (usuario, película) está en el train de split_file."""
    in_train = None
    if scope == "train":
        with open(split_file, encoding="utf-8") as f:
            in_train = {(i["user"], i["movie"]) for i in json.load(f)["train"]}
        scope = "pipeline"
    targets = []
    for fname in sorted(f for f in os.listdir(reviews_dir) if f.endswith(".json")):
        with open(os.path.join(reviews_dir, fname), encoding="utf-8") as f:
            data = json.load(f)
        user = data.get("username") or fname[:-5]
        chosen = {}
        for i, r in enumerate(data.get("reviews", [])):
            slug = (r.get("movie_slug") or "").strip()
            text = (r.get("review_text") or "").strip()
            if not slug:
                continue
            if scope == "pipeline":
                # Igual que narec/data.py: por par (usuario, película) queda la última con rating.
                if r.get("rating") is not None:
                    chosen[slug] = (i, text)
            elif text.endswith(MORE_MARK):
                targets.append((user, i, slug, text))
        if scope == "pipeline":
            targets += [(user, i, slug, t) for slug, (i, t) in chosen.items() if t.endswith(MORE_MARK)]
    if in_train is not None:
        targets = [t for t in targets if (t[0], t[2]) in in_train]
    return targets


def read_progress(path):
    done = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done[(rec["user"], rec["index"])] = rec
    return done


def fetch_full(fetch, sleep, user, slug, preview):
    """Devuelve (status, url, texto completo, n.º de peticiones)."""
    from bs4 import BeautifulSoup

    want = norm(strip_more(preview).rstrip("…").rstrip("."))
    want = want[:-3] if len(want) > 10 else want  # la última palabra del extracto puede venir cortada
    urls = [f"/{user}/film/{slug}/"] + [f"/{user}/film/{slug}/{n}/" for n in range(1, MAX_NUMBERED + 1)]
    requests_made = 0
    for k, url in enumerate(urls):
        html = fetch(url)
        requests_made += 1
        sleep()
        if html is None:
            if k == 0:
                continue  # la reseña puede estar solo en /1/
            return "not_found", url, None, requests_made
        body = BeautifulSoup(html, "html.parser").select_one(".js-review-body")
        if body is None:
            continue
        if body.select_one(".collapsed-text") is not None:
            return "still_collapsed", url, None, requests_made
        full = body_text(body)
        if norm(full).startswith(want):
            status = "ok" if len(norm(full)) > len(want) + 3 else "not_longer"
            return status, url, full, requests_made
    return "no_match", urls[-1], None, requests_made


def build(reviews_dir, dest, progress):
    os.makedirs(dest, exist_ok=True)
    by_user = {}
    for (user, idx), rec in progress.items():
        if rec["status"] == "ok":
            by_user.setdefault(user, {})[idx] = rec["full_text"]
    changed = 0
    for fname in sorted(f for f in os.listdir(reviews_dir) if f.endswith(".json")):
        with open(os.path.join(reviews_dir, fname), encoding="utf-8") as f:
            data = json.load(f)
        user = data.get("username") or fname[:-5]
        for i, r in enumerate(data.get("reviews", [])):
            full = by_user.get(user, {}).get(i)
            r["review_text_preview"] = r.get("review_text")
            r["truncated"] = bool((r.get("review_text") or "").strip().endswith(MORE_MARK))
            if full is not None:
                r["review_text"] = full
                r["truncated"] = False
                changed += 1
        with open(os.path.join(dest, fname), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"{dest}: {changed:,} reseñas con texto completo")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reviews-dir", default="data/letterboxd_scraped/reviews")
    ap.add_argument("--out", required=True, help="carpeta del registro de progreso (progress.jsonl)")
    ap.add_argument("--scope", choices=["train", "pipeline", "all"], default="pipeline",
                    help="train: solo las de interacciones de train (las únicas cuyo texto usa el modelo); "
                         "pipeline: la reseña que usa narec/data.py por par; all: todas las truncadas")
    ap.add_argument("--split-file", default="data/pilot_runs/pca/data/split.json",
                    help="split.json de la etapa data (para --scope train)")
    ap.add_argument("--sample", type=int, default=0, help="tomar solo N reseñas al azar (piloto)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-delay", type=float, default=3.0)
    ap.add_argument("--max-delay", type=float, default=5.0)
    ap.add_argument("--lbx-dir", default=os.environ.get(
        "LBX_DIR", os.path.expanduser("~/gpt_bots/letterboxd/reviews_scraper")))
    ap.add_argument("--build", action="store_true", help="solo armar --dest con lo ya bajado")
    ap.add_argument("--dest", default="data/letterboxd_scraped/reviews_full",
                    help="carpeta de los JSON con texto completo (la que usan las configs *_fulltext)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    progress_path = os.path.join(args.out, "progress.jsonl")
    progress = read_progress(progress_path)

    if args.build:
        if os.path.abspath(args.dest) == os.path.abspath(args.reviews_dir):
            sys.exit("--dest no puede ser la carpeta de los originales")
        build(args.reviews_dir, args.dest, progress)
        return

    sys.path.insert(0, args.lbx_dir)
    import lbx_http  # noqa: E402

    def sleep():
        time.sleep(max(random.uniform(args.min_delay, args.max_delay), lbx_http._delay))

    targets = load_targets(args.reviews_dir, args.scope, args.split_file)
    print(f"{len(targets):,} reseñas truncadas (scope={args.scope})", flush=True)
    if args.sample:
        targets = random.Random(args.seed).sample(targets, min(args.sample, len(targets)))
    pending = [t for t in targets if (t[0], t[1]) not in progress]
    print(f"{len(targets) - len(pending):,} ya bajadas · {len(pending):,} pendientes", flush=True)

    t0 = time.time()
    counts = {}
    with open(progress_path, "a", encoding="utf-8") as out:
        for n, (user, idx, slug, preview) in enumerate(pending, 1):
            status, url, full, nreq = fetch_full(lbx_http.fetch, sleep, user, slug, preview)
            counts[status] = counts.get(status, 0) + 1
            out.write(json.dumps({"user": user, "index": idx, "slug": slug, "status": status, "url": url,
                                  "requests": nreq, "preview": preview, "full_text": full,
                                  "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, ensure_ascii=False) + "\n")
            out.flush()
            if n % 10 == 0 or n == len(pending):
                rate = (time.time() - t0) / n
                eta = rate * (len(pending) - n) / 3600
                print(f"[{n:,}/{len(pending):,}] {counts} · {rate:.1f} s/reseña · faltan {eta:.1f} h", flush=True)


if __name__ == "__main__":
    main()
