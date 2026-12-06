"""Arranque en frío sin vecinos: recomendar desde lo que se sabe del usuario hacia el contenido de cada película.

Cada usuario queda con las --cold-n interacciones sorteadas en data/taste_profiles_inputs/cold10/picks.json
(las mismas de la prueba con vecinos). Se puntúa cada película candidata y se mide NDCG@10 sobre los likes de
test, excluyendo lo visto en train y valid (igual para todos los métodos).

Representaciones (SBERT all-MiniLM-L6-v2, centradas y L2):
  película · "sinopsis": overview + keywords de TMDB (narec.embeddings.movie_text)
           · "reseñas": promedio de las reseñas de train que otros usuarios escribieron de ella (sin las del usuario)
  usuario  · "reseñas": promedio de sus reseñas conocidas con rating >= 4 (o todas si no hay)
           · "perfil": el perfil de gusto de Haiku hecho solo con esas reseñas (data/taste_profiles/cold10)
           · "películas": promedio de las sinopsis de las películas conocidas que le gustaron
Referencias: popularidad (likes de train de los demás) e ItemKNN colaborativo desde sus likes conocidos.

Uso (desde NaRec-pipeline/): python tools/cold_content.py
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
from narec.config import Config  # noqa: E402
from narec.data import load_movies  # noqa: E402
from narec.embeddings import TextEncoder, movie_text  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-file", default="runs/pca_fulltext/data/split.json")
    ap.add_argument("--picks", default="data/taste_profiles_inputs/cold10/picks.json")
    ap.add_argument("--profiles", default="data/taste_profiles/cold10")
    ap.add_argument("--boot", type=int, default=5000)
    args = ap.parse_args()

    cfg = Config(); cfg.review_chunking = True
    enc = TextEncoder(cfg)
    split = json.load(open(args.split_file, encoding="utf-8"))
    picks = json.load(open(args.picks))
    users = sorted(picks); U = {u: k for k, u in enumerate(users)}
    movies = sorted({i["movie"] for p in split for i in split[p]}); M = {m: k for k, m in enumerate(movies)}
    nM = len(movies)
    liked, seen = {p: defaultdict(set) for p in split}, defaultdict(set)
    train_rev = []  # (user, movie, texto)
    for p in split:
        for i in split[p]:
            if i["rating"] >= 4.0:
                liked[p][i["user"]].add(i["movie"])
            if p == "train":
                seen[i["user"]].add(i["movie"])
                if i.get("text"):
                    train_rev.append((i["user"], i["movie"], i["text"], i["rating"]))
    text_of = {(u, m): t for u, m, t, _ in train_rev}

    unit = lambda X: X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-9)

    # películas: sinopsis
    meta = load_movies(cfg)
    desc = [movie_text(meta.get(m, {})) for m in movies]
    has_desc = np.array([bool(d) for d in desc])
    D = np.zeros((nM, 384), np.float32)
    D[has_desc] = enc.encode([d for d in desc if d])
    print(f"{nM:,} películas candidatas · {has_desc.sum():,} con sinopsis/keywords")

    # películas: promedio de reseñas de train (se resta la contribución del usuario evaluado)
    RV = enc.encode([t for _, _, t, _ in train_rev], chunked=True)
    Rsum = np.zeros((nM, 384), np.float32); Rcnt = np.zeros(nM)
    by_user_rev = defaultdict(list)
    for k, (u, m, _, _) in enumerate(train_rev):
        Rsum[M[m]] += RV[k]; Rcnt[M[m]] += 1
        by_user_rev[u].append(k)
    print(f"{len(train_rev):,} reseñas de train · {int((Rcnt > 0).sum()):,} películas con al menos una")

    # likes de train por usuario (para popularidad e ItemKNN)
    L = np.zeros((len(users), nM), np.float32)
    for u, s in liked["train"].items():
        for m in s:
            L[U[u], M[m]] = 1

    prof = {u: json.load(open(os.path.join(args.profiles, f"{u}.json"), encoding="utf-8")) for u in users}
    P = enc.encode([f"{p['summary']} Values: {'; '.join(p['values'])}. Dislikes: {'; '.join(p['dislikes'])}."
                    for p in (prof[u] for u in users)])

    Dc = unit(D - D[has_desc].mean(0)); Dc[~has_desc] = 0
    mu_rev = RV.mean(0)

    def ndcg(scores, u, part="test"):
        sc = scores.astype(np.float64).copy()
        excl = seen[u] | (liked["valid"][u] if part == "test" else set())
        for m in excl:
            sc[M[m]] = -np.inf
        rel = liked[part][u]
        if not rel:
            return np.nan
        top = np.argpartition(-sc, 10)[:10]; top = top[np.argsort(-sc[top])]
        dcg = sum(1 / np.log2(j + 2) for j, t in enumerate(top) if movies[t] in rel)
        return dcg / sum(1 / np.log2(j + 2) for j in range(min(10, len(rel))))

    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
    methods = ["popularidad", "ItemKNN (sus likes)", "usuario reseñas → sinopsis", "usuario películas → sinopsis",
               "usuario reseñas → reseñas", "perfil → sinopsis", "perfil → reseñas",
               "pop + reseñas→reseñas", "pop + perfil→reseñas", "pop + ItemKNN", "pop + ItemKNN + reseñas→reseñas"]
    res = {k: [] for k in methods}
    W = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
    content = ["ItemKNN (sus likes)", "usuario reseñas → sinopsis", "usuario películas → sinopsis",
               "usuario reseñas → reseñas", "perfil → sinopsis", "perfil → reseñas"]
    blend = {(k, w, part): [] for k in content for w in W for part in ("valid", "test")}
    rerank = {k: [] for k in content}
    for u in users:
        a = U[u]
        others = np.delete(np.arange(len(users)), a)
        pop = L[others].sum(0)
        known = [p for p in picks[u]]
        known_likes = [M[p["movie"]] for p in known if p["rating"] >= 4.0]
        # ItemKNN: coseno entre películas por co-likes de los demás usuarios
        Lo = L[others]
        if known_likes:
            co = Lo[:, known_likes].T @ Lo                     # (k, nM)
            norm = np.sqrt(Lo.sum(0))[None, :] * np.sqrt(Lo[:, known_likes].sum(0))[:, None]
            iknn = (co / np.maximum(norm, 1e-9)).sum(0)
        else:
            iknn = np.zeros(nM)
        # perfil de reseñas por película, sin las reseñas de u
        Rs, Rc = Rsum.copy(), Rcnt.copy()
        for k in by_user_rev[u]:
            Rs[M[train_rev[k][1]]] -= RV[k]; Rc[M[train_rev[k][1]]] -= 1
        has_r = Rc > 0
        Ritem = np.zeros_like(Rs); Ritem[has_r] = Rs[has_r] / Rc[has_r, None]
        Ritem = unit(Ritem - mu_rev); Ritem[~has_r] = 0
        # usuario
        sel = [p for p in known if p["rating"] >= 4.0] or known
        urev = unit(enc.encode([text_of[(u, p["movie"])] for p in sel], chunked=True).mean(0) - mu_rev)
        uitems = unit(Dc[[M[p["movie"]] for p in sel]].mean(0))
        uprof = unit(P[a] - P.mean(0))
        s = {
            "popularidad": pop,
            "ItemKNN (sus likes)": iknn + 1e-6 * pop,
            "usuario reseñas → sinopsis": Dc @ urev,
            "usuario películas → sinopsis": Dc @ uitems,
            "usuario reseñas → reseñas": Ritem @ urev,
            "perfil → sinopsis": Dc @ uprof,
            "perfil → reseñas": Ritem @ uprof,
        }
        lp = z(np.log1p(pop))
        s["pop + reseñas→reseñas"] = lp + z(s["usuario reseñas → reseñas"])
        s["pop + perfil→reseñas"] = lp + z(s["perfil → reseñas"])
        s["pop + ItemKNN"] = lp + z(iknn)
        s["pop + ItemKNN + reseñas→reseñas"] = lp + z(iknn) + z(s["usuario reseñas → reseñas"])
        for k in methods:
            res[k].append(ndcg(s[k], u))
        top_pop = np.argsort(-pop)[:500]
        for k in content:
            zc = z(s[k])
            for w in W:
                for part in ("valid", "test"):
                    blend[(k, w, part)].append(ndcg(lp + w * zc, u, part))
            rr = np.full(nM, -1e9); rr[top_pop] = s[k][top_pop]
            rerank[k].append(ndcg(rr, u))

    rng = np.random.default_rng(0)
    base = np.array(res["popularidad"])
    n = len(next(iter(picks.values())))
    print(f"\narranque en frío sin vecinos · {n} interacciones conocidas por usuario · NDCG@10 en test")
    for k in methods:
        x = np.array(res[k]); d = (x - base)[~np.isnan(x - base)]
        bs = [rng.choice(d, len(d)).mean() for _ in range(args.boot)]
        extra = "" if k == "popularidad" else (f" · Δ vs pop {d.mean():+.4f} IC95 [{np.percentile(bs, 2.5):+.4f}, "
                                               f"{np.percentile(bs, 97.5):+.4f}] · gana {int((d > 0).sum())} / pierde {int((d < 0).sum())}")
        print(f"  {k:34s} {np.nanmean(x):.4f}{extra}")

    def line(name, x):
        x = np.array(x); d = (x - base)[~np.isnan(x - base)]
        bs = [rng.choice(d, len(d)).mean() for _ in range(args.boot)]
        print(f"  {name:44s} {np.nanmean(x):.4f} · Δ vs pop {d.mean():+.4f} IC95 [{np.percentile(bs, 2.5):+.4f}, "
              f"{np.percentile(bs, 97.5):+.4f}] · gana {int((d > 0).sum())} / pierde {int((d < 0).sum())}")
    print("\nreordenar las 500 más populares solo por contenido:")
    for k in content:
        line(k, rerank[k])
    print("\nlog-popularidad + w · contenido, con w elegido en VALID (likes de valid):")
    for k in content:
        wbest = max(W, key=lambda w: np.nanmean(blend[(k, w, "valid")]))
        line(f"{k} (w={wbest})", blend[(k, wbest, "test")])


def report_extra(res, blend, rerank, W, content, base, rng, boot):
    pass


if __name__ == "__main__":
    main()
