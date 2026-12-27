"""¿El texto de la reseña distingue las favoritas entre las películas que al usuario le encantaron?

Se comparan, dentro de cada usuario y con el MISMO rating (por defecto 5 estrellas), las películas
reseñadas que marcó como favoritas contra las demás. Dos definiciones de favorita:
  perfil: las 4 del perfil (data/favorites)
  lista:  su lista personal de favoritas (data/favorite_lists/_selected.json) más las del perfil

Señales, todas evaluadas en usuarios que no se usaron para ajustar (validación cruzada por usuario):
  sin texto: corazón, veces reseñada, largo de la reseña, likes de la reseña, fecha, año de la
             película, popularidad y rating medio entre los demás usuarios, y cuántos de los demás la
             tienen como favorita
  texto:     SBERT de la reseña completa, centrado por usuario (quita su estilo y sus temas habituales)
  sinopsis:  SBERT de la sinopsis, centrado por usuario (control: ¿es la reseña o es la película?)
La medida es el AUC dentro de cada usuario, promediado entre usuarios (0.5 = azar), con IC95 por
bootstrap de usuarios.

Uso (desde NaRec-pipeline/): python tools/favorites_test.py [--rating 5] [--movies-file ...]
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, ".")
from narec.config import Config  # noqa: E402
from narec.data import load_movies  # noqa: E402
from narec.embeddings import TextEncoder, movie_text  # noqa: E402

FAV_RE = re.compile(r"\bfav(e|es|s|ou?rites?)?\b|all[\s-]?time|best (film|movie)", re.I)


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    from scipy.stats import rankdata
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reviews-dir", default="data/letterboxd_scraped/reviews_full")
    ap.add_argument("--movies-file", default="data/movies/movies_slug_fixed.json")
    ap.add_argument("--rating", type=float, default=5.0)
    ap.add_argument("--C", type=float, default=0.01, help="regularización de la logística sobre SBERT")
    ap.add_argument("--min-neg", type=int, default=5)
    ap.add_argument("--boot", type=int, default=5000)
    args = ap.parse_args()

    cfg = Config(); cfg.review_chunking = True; cfg.movies_file = args.movies_file
    selected = load("data/favorite_lists/_selected.json")
    users = {}
    for path in sorted(glob.glob("data/favorites/*.json")):
        d = load(path); u = d["username"]
        films = {}
        data = load(os.path.join(args.reviews_dir, f"{u}.json"))
        for r in data["reviews"]:
            films.setdefault(r["movie_slug"], []).append(r)
        ratings = {w["movie_slug"]: w["rating"] for w in data["watched_films"] if w.get("rating") is not None}
        ratings.update({r["movie_slug"]: r["rating"] for r in data["reviews"] if r.get("rating") is not None})
        users[u] = {"films": films, "ratings": ratings, "heart": set(d["liked"]), "perfil": set(d["favorites"]),
                    "lista": set(selected[u]["films"]) | set(d["favorites"]) if u in selected else None}

    n_seen, r_sum = collections.Counter(), collections.Counter()
    for v in users.values():
        for m, r in v["ratings"].items():
            n_seen[m] += 1; r_sum[m] += float(r)
    n_fav = collections.Counter(m for v in users.values() for m in (v["lista"] or v["perfil"]))

    rows = []
    for u, v in users.items():
        mine = v["lista"] or v["perfil"]
        for m, rs in v["films"].items():
            texts = list(dict.fromkeys(t for r in rs if (t := (r.get("review_text") or "").strip())))
            rating = v["ratings"].get(m)
            if not texts or rating is None or float(rating) != args.rating:
                continue
            text = "\n".join(texts)
            others = n_seen[m] - 1
            year = str(rs[0].get("movie_year") or "")
            date = max((r.get("review_date") or "") for r in rs)[:4]
            rows.append({"u": u, "m": m, "text": text, "perfil": m in v["perfil"],
                         "lista": None if v["lista"] is None else m in v["lista"],
                         "base": [m in v["heart"], np.log(len(rs)), np.log(len(text)),
                                  np.log1p(max(int(re.sub(r"\D", "", str(r.get("likes") or 0)) or 0) for r in rs)),
                                  float(date) if date.isdigit() else np.nan,
                                  float(year) if year.isdigit() else np.nan,
                                  np.log1p(others),
                                  (r_sum[m] - float(rating) + 3.3 * 3) / (others + 3),
                                  (n_fav[m] - (m in mine)) / (others + 5)],
                         "regex": bool(FAV_RE.search(text))})
    names = ["corazón", "veces reseñada", "largo", "likes de la reseña", "fecha reseña", "año película",
             "popularidad", "rating de los demás", "favorita de los demás"]
    enc = TextEncoder(cfg)
    T = enc.encode([r["text"] for r in rows], chunked=True)
    meta = load_movies(cfg)
    desc = [movie_text(meta.get(r["m"], {})) for r in rows]
    S = np.zeros_like(T); has = np.array([bool(d) for d in desc])
    S[has] = enc.encode([d for d in desc if d])
    B = np.array([r["base"] for r in rows], float)
    U = np.array([r["u"] for r in rows])
    print(f"rating {args.rating:g}: {len(rows):,} reseñas de {len(set(U))} usuarios · con sinopsis {has.mean():.1%}")

    def run(kind):
        keep = np.array([r[kind] is not None for r in rows])
        y = np.array([bool(r[kind]) for r in rows])
        for u in set(U):
            i = U == u
            if not y[i].any() or (~y[i]).sum() < args.min_neg:
                keep &= ~i
        y, uu, b, t, s = y[keep], U[keep], B[keep].copy(), T[keep].copy(), S[keep].copy()
        rx = np.array([r["regex"] for r in rows])[keep].astype(float)
        w = np.zeros(len(y))
        for u in set(uu):   # todo dentro del usuario: rangos o centrado; cada usuario y cada clase pesan igual
            i = np.where(uu == u)[0]
            for c in range(b.shape[1]):
                col = b[i, c]; col = np.where(np.isnan(col), np.nanmedian(col) if (~np.isnan(col)).any() else 0, col)
                b[i, c] = rankdata(col) / len(i) - 0.5
            t[i] -= t[i].mean(0); s[i] -= s[i].mean(0)
            w[i] = np.where(y[i], 0.5 / y[i].sum(), 0.5 / (~y[i]).sum())
        w *= len(y) / w.sum()

        def fit(X, tr, te, C):
            return LogisticRegression(C=C, max_iter=3000).fit(X[tr], y[tr], sample_weight=w[tr]).decision_function(X[te])

        def oof(X, idx, C, k):
            out = np.zeros(len(idx))
            for tr, te in GroupKFold(k).split(idx, groups=uu[idx]):
                out[te] = fit(X, idx[tr], idx[te], C)
            return out

        k = 10
        blocks = {"texto": t * 10, "sinopsis": s * 10}
        score = {n: np.zeros(len(y)) for n in ("sin texto", "texto", "sinopsis", "sin texto + sinopsis",
                                               "sin texto + texto", "sin texto + sinopsis + texto")}
        for tr, te in GroupKFold(k).split(y, groups=uu):
            stack = {}
            for n, X in blocks.items():   # puntaje apilado: en train viene de usuarios no ajustados
                z = np.zeros(len(y)); z[tr] = oof(X, tr, args.C, 5); z[te] = fit(X, tr, te, args.C)
                sd = z[tr].std(); stack[n] = z / sd
                score[n][te] = z[te]
            for n in ("sin texto", "sin texto + sinopsis", "sin texto + texto", "sin texto + sinopsis + texto"):
                X = np.column_stack([b * 3] + [stack[p] for p in n.split(" + ")[1:]])
                score[n][te] = fit(X, tr, te, 1.0)
        score = {**{n: b[:, c] for c, n in enumerate(names)}, "dice «favorita» o similar": rx, **score}
        us = sorted(set(uu))
        auc = {n: np.array([roc_auc_score(y[uu == u], z[uu == u]) for u in us]) for n, z in score.items()}
        rng = np.random.default_rng(0); bi = rng.integers(0, len(us), (args.boot, len(us)))
        ci = lambda x: "{:.3f}  IC95 [{:.3f}, {:.3f}]".format(x.mean(), *np.percentile(x[bi].mean(1), [2.5, 97.5]))
        print(f"\n== {kind}: {len(us)} usuarios · {y.sum():,} favoritas · {(~y).sum():,} no favoritas ==")
        for n, a in auc.items():
            print(f"  {n:32s} {ci(a)}")
        for a, c in (("sin texto + texto", "sin texto"), ("sin texto + sinopsis + texto", "sin texto + sinopsis"),
                     ("texto", "largo"), ("texto", "sinopsis")):
            d = auc[a] - auc[c]
            print(f"  Δ {a} − {c}: {ci(d)} · sube en {(d > 0).sum()}/{len(us)}")
        print(f"  dicen «favorita»: {rx[y].mean():.1%} de las favoritas, {rx[~y].mean():.1%} del resto")

    for kind in ("perfil", "lista"):
        run(kind)


if __name__ == "__main__":
    main()
