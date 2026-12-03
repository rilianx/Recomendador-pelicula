"""Piloto: ¿cuánto cambia lo que ve el modelo si las reseñas truncadas tuvieran su texto completo?

Lee las reseñas bajadas por refetch_full_reviews.py (progress.jsonl, estado "ok") y la partición
de la etapa data, y mide en CPU, sin entrenar:

  1. Cuánto texto falta: palabras y tokens del extracto y del texto completo, y qué fracción del
     texto completo supera los 256 tokens que lee all-MiniLM-L6-v2.
  2. Cuánto se mueve cada nodo reseña: coseno extracto vs. completo, en SBERT (384) y después de
     la PCA a 64 + L2 que usa el pipeline (ajustada como en narec/embeddings.py, sobre películas,
     reseñas de train y usuarios). Completo = SBERT truncado a 256 tokens (lo que haría hoy el
     pipeline) y promedio de trozos de ~200 tokens (la propuesta de chunking).
     Escala de referencia: coseno entre reseñas distintas de la misma película, del mismo
     usuario y al azar; y vecinos: de los 10 vecinos más cercanos del extracto, cuántos siguen
     siéndolo con el texto completo.
  3. Cuánto se mueve el vector inicial de cada usuario (promedio de sus reseñas de train).
     Simulado: a cada reseña truncada de train se le suma un desplazamiento (completo - extracto)
     tomado al azar de los observados en el piloto.
  4. Si el texto completo trae más señal de agrado: una regresión ridge rating ~ vector,
     entrenada con las reseñas de train (tal como están) y evaluada en el piloto con el extracto
     y con el texto completo; y una validación cruzada dentro del piloto.

Uso (desde NaRec-pipeline/):
  python tools/pilot_fulltext_analysis.py --pilot data/pilot_fulltext --split-dir data/pilot_runs/pca/data
"""

import argparse
import json
import os
import random

import numpy as np

MORE = ("…more", "...more")


def load_pilot(pilot_dir, reviews_dir):
    recs = []
    with open(os.path.join(pilot_dir, "progress.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["status"] == "ok":
                recs.append(r)
    cache = {}
    for r in recs:
        if r["user"] not in cache:
            with open(os.path.join(reviews_dir, f"{r['user']}.json"), encoding="utf-8") as f:
                cache[r["user"]] = json.load(f)
        r["rating"] = cache[r["user"]]["reviews"][r["index"]].get("rating")
    return recs


def chunk_mean(model, texts, size=200, overlap=50):
    """Promedio L2 de trozos de `size` tokens con `overlap` de solapamiento."""
    tok = model.tokenizer
    out = []
    pieces, owners = [], []
    for k, t in enumerate(texts):
        ids = tok(t, add_special_tokens=False)["input_ids"]
        step = size - overlap
        starts = range(0, max(len(ids) - overlap, 1), step) if len(ids) > size else [0]
        for s in starts:
            pieces.append(tok.decode(ids[s:s + size]))
            owners.append(k)
    vecs = model.encode(pieces, batch_size=64, convert_to_numpy=True, normalize_embeddings=True)
    owners = np.asarray(owners)
    for k in range(len(texts)):
        m = vecs[owners == k].mean(axis=0)
        out.append(m / np.linalg.norm(m))
    return np.asarray(out, dtype=np.float32)


def cos_rows(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a * b).sum(axis=1)


def describe(x):
    x = np.asarray(x)
    return f"media {x.mean():.3f} · mediana {np.median(x):.3f} · p10 {np.percentile(x, 10):.3f} · p90 {np.percentile(x, 90):.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", default="data/pilot_fulltext")
    ap.add_argument("--split-dir", default="data/pilot_runs/pca/data")
    ap.add_argument("--reviews-dir", default="data/letterboxd_scraped/reviews")
    ap.add_argument("--movies-file", default="data/movies/movies_slug_clean.json")
    ap.add_argument("--cache", default="data/pilot_analysis/train_vectors.npz")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    from sentence_transformers import SentenceTransformer
    from sklearn.decomposition import PCA
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold, cross_val_predict
    from scipy.stats import spearmanr

    import sys
    sys.path.insert(0, ".")
    from narec.embeddings import movie_text

    model = SentenceTransformer("all-MiniLM-L6-v2")
    max_len = model.max_seq_length
    pilot = [r for r in load_pilot(args.pilot, args.reviews_dir)]
    prev = [r["preview"].strip() for r in pilot]          # el texto que hoy entra al pipeline
    full = [r["full_text"].strip() for r in pilot]
    print(f"Piloto: {len(pilot)} reseñas con texto completo (max_seq_length = {max_len})")

    # 1. Largo
    ntok = lambda t: len(model.tokenizer(t, add_special_tokens=False)["input_ids"])
    wp, wf = [len(t.split()) for t in prev], [len(t.split()) for t in full]
    tp, tf = [ntok(t) for t in prev], [ntok(t) for t in full]
    print("\n1. Largo")
    print(f"  extracto: palabras {describe(wp)} · tokens mediana {np.median(tp):.0f}")
    print(f"  completo: palabras {describe(wf)} · tokens mediana {np.median(tf):.0f}")
    print(f"  completo / extracto (palabras): mediana {np.median(np.divide(wf, wp)):.2f}×")
    print(f"  completos con más de {max_len} tokens (SBERT no lee el resto): "
          f"{sum(t > max_len - 2 for t in tf)} de {len(tf)} ({100 * np.mean([t > max_len - 2 for t in tf]):.0f} %)")

    # Vectores de train (como en narec/embeddings.py): películas, reseñas de train, usuarios
    split = json.load(open(os.path.join(args.split_dir, "split.json"), encoding="utf-8"))
    train = [i for i in split["train"] if i["text"]]
    if os.path.exists(args.cache):
        z = np.load(args.cache)
        R, M = z["reviews"], z["movies"]
    else:
        movies = json.load(open(args.movies_file, encoding="utf-8"))
        catalog = json.load(open(os.path.join(args.split_dir, "catalog.json"), encoding="utf-8"))
        mtexts = [movie_text(movies[m]) for m in catalog if m in movies and movies[m].get("found")]
        mtexts = [t for t in mtexts if t]
        print(f"\nCodificando {len(train):,} reseñas de train y {len(mtexts):,} películas (CPU)...", flush=True)
        R = model.encode([i["text"] for i in train], batch_size=128, convert_to_numpy=True,
                         normalize_embeddings=True, show_progress_bar=True)
        M = model.encode(mtexts, batch_size=128, convert_to_numpy=True,
                         normalize_embeddings=True, show_progress_bar=True)
        os.makedirs(os.path.dirname(args.cache), exist_ok=True)
        np.savez(args.cache, reviews=R, movies=M)
    users = sorted({i["user"] for i in train})
    by_user = {u: [] for u in users}
    for k, i in enumerate(train):
        by_user[i["user"]].append(k)
    U = np.stack([R[by_user[u]].mean(0) / np.linalg.norm(R[by_user[u]].mean(0)) for u in users])
    pca = PCA(n_components=64, random_state=42).fit(np.concatenate([M, R, U]))
    print(f"\nPCA 384→64 ajustada como el pipeline: varianza explicada {pca.explained_variance_ratio_.sum():.3f}")

    def proj(X):
        Y = pca.transform(X)
        return Y / np.linalg.norm(Y, axis=1, keepdims=True)

    Ep = model.encode(prev, convert_to_numpy=True, normalize_embeddings=True)
    Ef = model.encode(full, convert_to_numpy=True, normalize_embeddings=True)
    Ec = chunk_mean(model, full)

    # 2. Movimiento del nodo reseña
    print("\n2. Coseno extracto vs. texto completo (nodo reseña)")
    for name, E in (("completo truncado a 256 tok", Ef), ("completo en trozos (chunking)", Ec)):
        print(f"  {name:30} SBERT-384: {describe(cos_rows(Ep, E))}")
        print(f"  {'':30} PCA-64:    {describe(cos_rows(proj(Ep), proj(E)))}")

    # Escala de referencia en PCA-64
    P = proj(R)
    idx = rng.choice(len(train), size=(5000, 2))
    rand = cos_rows(P[idx[:, 0]], P[idx[:, 1]])
    by_movie, same_u = {}, []
    for k, i in enumerate(train):
        by_movie.setdefault(i["movie"], []).append(k)
    pairs_m = [random.Random(k).sample(v, 2) for k, v in enumerate(by_movie.values()) if len(v) >= 2][:5000]
    same_m = cos_rows(P[[a for a, _ in pairs_m]], P[[b for _, b in pairs_m]])
    for u in users:
        v = by_user[u]
        for _ in range(50):
            a, b = rng.choice(v, 2, replace=False)
            same_u.append(float(P[a] @ P[b]))
    print("  Referencia en PCA-64 (reseñas distintas de train):")
    print(f"    misma película, otro usuario: {describe(same_m)}")
    print(f"    mismo usuario, otra película: {describe(same_u)}")
    print(f"    al azar:                      {describe(rand)}")

    # Vecinos: de los 10 vecinos (entre reseñas de train) del extracto, cuántos siguen con el completo
    pool = P[rng.choice(len(P), size=min(20000, len(P)), replace=False)]
    def knn(Q):
        return np.argsort(-(Q @ pool.T), axis=1)[:, :10]
    for name, E in (("truncado a 256", Ef), ("trozos", Ec)):
        a, b = knn(proj(Ep)), knn(proj(E))
        overlap = [len(set(x) & set(y)) / 10 for x, y in zip(a, b)]
        print(f"  vecinos@10 que se conservan ({name}): {describe(overlap)}")

    # 3. Vector inicial del usuario (simulado)
    deltas = Ec - Ep
    trunc = np.array([i["text"].endswith(MORE) for i in train])
    R2 = R.copy()
    R2[trunc] = R[trunc] + deltas[rng.integers(0, len(deltas), trunc.sum())]
    R2 /= np.linalg.norm(R2, axis=1, keepdims=True)
    U2 = np.stack([R2[by_user[u]].mean(0) / np.linalg.norm(R2[by_user[u]].mean(0)) for u in users])
    cu = cos_rows(proj(U), proj(U2))
    frac = np.array([trunc[by_user[u]].mean() for u in users])
    print("\n3. Vector inicial del usuario, PCA-64 (simulado, con el texto en trozos)")
    print(f"  coseno antes vs. después: {describe(cu)}")
    order = np.argsort(cu)[:5]
    print("  los 5 que más cambian (fracción truncada de su train):",
          ", ".join(f"{cu[k]:.3f} ({frac[k]:.0%})" for k in order))
    print(f"  usuarios-usuarios en PCA-64, al azar: {describe([float(proj(U)[a] @ proj(U)[b]) for a, b in rng.choice(len(users), (2000, 2)) if a != b])}")

    # 4. Señal de agrado
    print("\n4. ¿El texto completo predice mejor el rating?")
    ok = [k for k, r in enumerate(pilot) if r["rating"] is not None]
    y = np.array([pilot[k]["rating"] for k in ok], dtype=float)
    yt = np.array([i["rating"] for i in train], dtype=float)
    for space, f in (("SBERT-384", lambda X: X), ("PCA-64", proj)):
        reg = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(f(R), yt)
        res = []
        for name, E in (("extracto", Ep), ("completo 256", Ef), ("completo trozos", Ec)):
            pred = reg.predict(f(E[ok]))
            res.append(f"{name} ρ={spearmanr(pred, y).correlation:.3f} MAE={np.abs(pred - y).mean():.3f}")
        print(f"  ridge entrenada en train, {space}: " + " · ".join(res))
    for space, f in (("SBERT-384", lambda X: X), ("PCA-64", proj)):
        res = []
        for name, E in (("extracto", Ep), ("completo trozos", Ec)):
            rhos = []
            for rep in range(20):
                pred = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 3, 12)), f(E[ok]), y,
                                         cv=KFold(10, shuffle=True, random_state=rep))
                rhos.append(spearmanr(pred, y).correlation)
            res.append(f"{name} ρ={np.mean(rhos):.3f}±{np.std(rhos):.3f}")
        print(f"  validación cruzada en el piloto (n={len(y)}), {space}: " + " · ".join(res))


if __name__ == "__main__":
    main()
