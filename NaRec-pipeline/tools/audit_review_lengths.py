"""Auditoría del largo de las reseñas de Letterboxd (diagnóstico de truncamiento).

El scraper original toma el texto desde las páginas de listado /{usuario}/reviews/page/N/,
donde Letterboxd muestra solo un extracto de las reseñas largas. Si eso pasó, el largo de las
reseñas se amontona justo debajo de un tope. Este script lo mide sin modificar nada.

Uso (desde NaRec-pipeline/):
    python tools/audit_review_lengths.py
    python tools/audit_review_lengths.py --reviews-dir data/letterboxd_scraped/reviews \
        --out-csv data/audit/candidatas_truncadas.csv

Informa:
  - histograma del largo en palabras y en caracteres, y el máximo;
  - cuántas reseñas quedan a 10 % o menos del máximo (palabras >= 0,9 * máximo);
  - cuántas terminan sin puntuación final y cuántas terminan en "…" o "...";
  - cuántas tienen rating pero texto vacío (posibles spoilers ocultos u otro caso);
  - cuántas terminan en "…more", la marca del extracto truncado en los datos de NaRec;
  - un CSV con las candidatas a truncadas: cerca del máximo, terminadas en "…" o en "…more".
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter

END_PUNCT = tuple(".!?…\"'”’»)]*:;")  # cierres razonables de una reseña completa
ELLIPSIS = ("…", "...")
# Playwright guardó el DOM ya procesado por el JavaScript de Letterboxd, que agrega el enlace
# "more" al final del extracto: el texto guardado de una reseña truncada termina en "…more".
MORE_MARK = ("…more", "...more")


def load_reviews(reviews_dir):
    """Una fila por reseña del JSON, sin deduplicar (el pipeline sí deduplica por par)."""
    rows = []
    files = sorted(f for f in os.listdir(reviews_dir) if f.endswith(".json"))
    for fname in files:
        with open(os.path.join(reviews_dir, fname), encoding="utf-8") as f:
            data = json.load(f)
        user = data.get("username") or fname[:-5]
        for r in data.get("reviews", []):
            text = (r.get("review_text") or "").strip()
            rows.append({
                "user": user,
                "slug": (r.get("movie_slug") or "").strip(),
                "rating": r.get("rating"),
                "text": text,
                "words": len(text.split()),
                "chars": len(text),
            })
    return files, rows


def histogram(values, edges):
    """Cuenta por intervalos [a, b); el último intervalo es abierto a la derecha."""
    counts = Counter()
    for v in values:
        for a, b in zip(edges, edges[1:] + [None]):
            if b is None or v < b:
                counts[(a, b)] += 1
                break
    return [(a, b, counts[(a, b)]) for a, b in zip(edges, edges[1:] + [None])]


def print_hist(title, hist, total):
    print(f"\n{title}")
    width = max(c for _, _, c in hist) or 1
    for a, b, c in hist:
        label = f"{a}–{b - 1}" if b is not None else f"{a}+"
        bar = "#" * round(40 * c / width)
        print(f"  {label:>11} {c:>8,} {100 * c / max(total, 1):6.2f} %  {bar}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reviews-dir", default="data/letterboxd_scraped/reviews")
    ap.add_argument("--out-csv", default="data/audit/candidatas_truncadas.csv")
    ap.add_argument("--near", type=float, default=0.10, help="fracción del máximo (0,10 = a 10 %% del máximo)")
    args = ap.parse_args()

    if not os.path.isdir(args.reviews_dir):
        sys.exit(f"No existe {args.reviews_dir}")

    files, rows = load_reviews(args.reviews_dir)
    with_text = [r for r in rows if r["text"]]
    print(f"{len(files):,} archivos · {len(rows):,} reseñas · {len(with_text):,} con texto")
    if not with_text:
        return

    words = [r["words"] for r in with_text]
    chars = [r["chars"] for r in with_text]
    max_w, max_c = max(words), max(chars)
    print(f"Máximo: {max_w} palabras · {max_c} caracteres")

    w_edges = [0, 10, 20, 40, 60, 80, 90, 95, 100, 105, 110, 150, 200, 400]
    c_edges = [0, 50, 100, 200, 300, 400, 500, 550, 600, 650, 700, 800, 1000, 2000]
    print_hist("Largo en palabras", histogram(words, w_edges), len(with_text))
    print_hist("Largo en caracteres", histogram(chars, c_edges), len(with_text))

    # Las 15 longitudes en palabras más frecuentes cerca del máximo muestran si hay un tope.
    top = Counter(w for w in words if w >= 0.8 * max_w)
    print("\nLargos (palabras) más frecuentes en el 20 % superior:",
          ", ".join(f"{w}:{c}" for w, c in sorted(top.items(), key=lambda x: -x[1])[:15]))

    thr_w = (1 - args.near) * max_w
    near_max = [r for r in with_text if r["words"] >= thr_w]
    ends_more = [r for r in with_text if r["text"].endswith(MORE_MARK)]
    ends_ellipsis = [r for r in with_text if r["text"].endswith(ELLIPSIS)]
    no_final_punct = [r for r in with_text if not r["text"].endswith(END_PUNCT)]
    rated_empty = [r for r in rows if r["rating"] is not None and not r["text"]]
    rated = [r for r in rows if r["rating"] is not None]

    n = len(with_text)
    print(f"\nA ≤{args.near:.0%} del máximo (≥ {thr_w:.0f} palabras): {len(near_max):,} ({100 * len(near_max) / n:.2f} %)")
    print(f"Terminan en '…more' (extracto con el enlace 'more'): {len(ends_more):,} ({100 * len(ends_more) / n:.2f} %)")
    print(f"Terminan en '…' o '...': {len(ends_ellipsis):,} ({100 * len(ends_ellipsis) / n:.2f} %)")
    print(f"Terminan sin puntuación final: {len(no_final_punct):,} ({100 * len(no_final_punct) / n:.2f} %)")
    print(f"  de ellas, cerca del máximo: {sum(1 for r in no_final_punct if r['words'] >= thr_w):,}")
    print(f"Con rating y texto vacío: {len(rated_empty):,} de {len(rated):,} con rating")

    candidates = {(r["user"], r["slug"]): r for r in near_max + ends_ellipsis + ends_more}
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["user", "slug", "words", "chars", "near_max", "ends_ellipsis", "ends_more", "last_80"])
        for r in sorted(candidates.values(), key=lambda r: (r["user"], r["slug"])):
            w.writerow([r["user"], r["slug"], r["words"], r["chars"], int(r["words"] >= thr_w),
                        int(r["text"].endswith(ELLIPSIS)), int(r["text"].endswith(MORE_MARK)), r["text"][-80:].replace("\n", " ")])
    print(f"\nCandidatas a truncadas: {len(candidates):,} pares (usuario, película) → {args.out_csv}")


if __name__ == "__main__":
    main()
