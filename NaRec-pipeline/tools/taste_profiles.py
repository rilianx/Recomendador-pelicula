"""Perfiles de gusto extraídos de las reseñas con Claude Haiku, y si predicen gustos compartidos.

Hipótesis: usuarios que valoran lo mismo (la fotografía, el guion, la lentitud, el humor...),
no solo que les gustan las mismas películas, deberían coincidir en lo que les gusta en test.
El promedio SBERT de las reseñas (lo que usa NaRec) mide sobre todo de qué hablan; aquí un LLM
lee ~5000 palabras de reseñas de TRAIN de cada usuario (las más recientes, o al azar) y resume qué valora y qué rechaza.

Uso (desde NaRec-pipeline/; credencial: `ant auth login` o ANTHROPIC_API_KEY):
    python tools/taste_profiles.py --limit 10          # piloto: 10 usuarios
    python tools/taste_profiles.py                     # el resto (reanuda: salta los ya hechos)
    python tools/taste_profiles.py --analyze           # compara contra CF y SBERT promedio

Solo usa reseñas de train (sin fuga de valid/test). Perfiles en data/taste_profiles/{usuario}.json.
"""

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from typing import List

from pydantic import BaseModel, Field

MODEL = "claude-haiku-5-5"
ASPECTS = [
    "cinematography_visuals", "acting", "screenplay_dialogue", "slow_contemplative_pacing",
    "emotional_depth", "humor", "violence_intensity", "experimental_originality",
    "social_political_themes", "romance", "horror_suspense", "action_spectacle",
    "classic_old_films", "music_score", "genre_conventions",
]


class Aspects(BaseModel):
    # -2 rechaza claramente · 0 indiferente o sin evidencia · 2 lo valora claramente
    cinematography_visuals: int = Field(ge=-2, le=2)
    acting: int = Field(ge=-2, le=2)
    screenplay_dialogue: int = Field(ge=-2, le=2)
    slow_contemplative_pacing: int = Field(ge=-2, le=2)
    emotional_depth: int = Field(ge=-2, le=2)
    humor: int = Field(ge=-2, le=2)
    violence_intensity: int = Field(ge=-2, le=2)
    experimental_originality: int = Field(ge=-2, le=2)
    social_political_themes: int = Field(ge=-2, le=2)
    romance: int = Field(ge=-2, le=2)
    horror_suspense: int = Field(ge=-2, le=2)
    action_spectacle: int = Field(ge=-2, le=2)
    classic_old_films: int = Field(ge=-2, le=2)
    music_score: int = Field(ge=-2, le=2)
    genre_conventions: int = Field(ge=-2, le=2)


class TasteProfile(BaseModel):
    values: List[str]      # qué valora, frases cortas
    dislikes: List[str]    # qué rechaza o critica
    summary: str           # 2-3 oraciones sobre su gusto (sin nombrar películas)
    aspects: Aspects


PROMPT = """Below are film reviews written by one Letterboxd user, each with the star rating they gave (0.5-5).
Describe this person's taste as a viewer: what they value in a film and what they criticize, judging
from their arguments, not from which films they watched. Do not name specific films, directors or actors;
describe qualities (e.g. "patient, image-driven storytelling", "dislikes heavy-handed messaging").

Score each aspect relative to a typical Letterboxd reviewer, from -2 to 2: 0 = about as much as a typical
reviewer, or no evidence; +1 / -1 = noticeably more / less than typical; +2 / -2 = a defining trait
(clearly central to how they judge films / clearly disliked). Most aspects should be 0 or +-1: give +-2
only to the two or three traits that most distinguish this person, and use negative scores where the
reviews show indifference or dislike.

Reviews:
{reviews}"""


def review_dates(reviews_dir):
    """(usuario, slug) -> fecha de la reseña (la última con rating, como narec/data.py)."""
    dates = {}
    for f in os.listdir(reviews_dir):
        if f.endswith(".json"):
            d = json.load(open(os.path.join(reviews_dir, f), encoding="utf-8"))
            u = d.get("username") or f[:-5]
            for r in d.get("reviews", []):
                if r.get("rating") is not None and r.get("movie_slug"):
                    dates[(u, r["movie_slug"].strip())] = r.get("review_date") or ""
    return dates


def sample_reviews(split_file, word_budget, max_words, order, seed, reviews_dir):
    """Reseñas de train de cada usuario hasta juntar word_budget palabras.
    order="recent": de la más nueva hacia atrás · "random": al azar (cubre toda la historia)."""
    split = json.load(open(split_file, encoding="utf-8"))
    dates = review_dates(reviews_dir) if order == "recent" else {}
    by_user = defaultdict(list)
    for i in split["train"]:
        t = (i.get("text") or "").strip()
        if len(t.split()) >= 15:
            by_user[i["user"]].append(i)
    out = {}
    for u, items in by_user.items():
        if order == "recent":
            items = sorted(items, key=lambda i: dates.get((u, i["movie"]), ""), reverse=True)
        else:
            items = random.Random(f"{seed}:{u}").sample(items, len(items))
        picked, words = [], 0
        for i in items:
            t = " ".join(i["text"].split()[:max_words])
            picked.append((i["rating"], t))
            words += len(t.split())
            if words >= word_budget:
                break
        out[u] = picked
    return split, out


def extract(args):
    import anthropic
    client = anthropic.Anthropic()
    _, samples = sample_reviews(args.split_file, args.word_budget, args.max_words, args.order, args.seed, args.reviews_dir)
    os.makedirs(args.out, exist_ok=True)
    users = sorted(u for u in samples if not os.path.exists(os.path.join(args.out, f"{u}.json")))
    if args.limit:
        users = users[: args.limit]
    print(f"{len(users)} usuarios por extraer ({len(samples)} en total)")
    tok_in = tok_out = 0
    for n, u in enumerate(users, 1):
        reviews = "\n\n".join(f"[{r}/5] {t}" for r, t in samples[u])
        resp = client.messages.parse(
            model=MODEL, max_tokens=4000,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": PROMPT.format(reviews=reviews)}],
            output_format=TasteProfile,
        )
        if resp.stop_reason != "end_turn" or resp.parsed_output is None:
            print(f"  {u}: stop_reason={resp.stop_reason}, se omite")
            continue
        tok_in += resp.usage.input_tokens; tok_out += resp.usage.output_tokens
        rec = resp.parsed_output.model_dump()
        rec.update(user=u, n_reviews=len(samples[u]), model=MODEL)
        with open(os.path.join(args.out, f"{u}.json"), "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)
        print(f"  [{n}/{len(users)}] {u}: {rec['summary'][:110]}")
    cost = tok_in / 1e6 * 0.10 + tok_out / 1e6 * 0.50
    print(f"tokens: {tok_in:,} entrada · {tok_out:,} salida · ≈ US$ {cost:.3f}")


SCHEMA_HINT = """Answer with only a JSON object, no other text, with exactly these keys:
{"user": "<the user id given on the first line of this file>", "values": [short phrases], "dislikes": [short phrases], "summary": "2-3 sentences",
 "aspects": {""" + ", ".join(f'"{a}": int' for a in ASPECTS) + """}}
Every aspect is an integer from -2 to 2."""


def dump_inputs(args):
    """Escribe el prompt de cada usuario a <inputs>/{usuario}.txt (para extraer con subagentes de Claude Code)."""
    _, samples = sample_reviews(args.split_file, args.word_budget, args.max_words, args.order, args.seed, args.reviews_dir)
    os.makedirs(args.inputs, exist_ok=True)
    for u, revs in samples.items():
        reviews = "\n\n".join(f"[{r}/5] {t}" for r, t in revs)
        with open(os.path.join(args.inputs, f"{u}.txt"), "w", encoding="utf-8") as f:
            f.write(f"User id: {u}\n\n" + PROMPT.format(reviews=reviews) + "\n\n" + SCHEMA_HINT + "\n")
    print(f"{len(samples)} entradas en {args.inputs}")


def cold_dump(args):
    """Arranque en frío: cada usuario queda con solo --cold-n interacciones de train (con reseña de ≥15
    palabras), sorteadas con --seed. Escribe las entradas para los subagentes y picks.json con lo sorteado,
    para que CF, SBERT y el perfil vean exactamente las mismas interacciones."""
    split = json.load(open(args.split_file, encoding="utf-8"))
    by_user = defaultdict(list)
    for i in split["train"]:
        if len((i.get("text") or "").split()) >= 15:
            by_user[i["user"]].append(i)
    os.makedirs(args.inputs, exist_ok=True)
    picks = {}
    for u, items in sorted(by_user.items()):
        pick = random.Random(f"cold{args.seed}:{u}").sample(items, min(args.cold_n, len(items)))
        picks[u] = [{"movie": i["movie"], "rating": i["rating"]} for i in pick]
        reviews = "\n\n".join(f"[{i['rating']}/5] {' '.join(i['text'].split()[:args.max_words])}" for i in pick)
        with open(os.path.join(args.inputs, f"{u}.txt"), "w", encoding="utf-8") as f:
            f.write(f"User id: {u}\n\n" + PROMPT.format(reviews=reviews) + "\n\n" + SCHEMA_HINT + "\n")
    json.dump(picks, open(os.path.join(args.inputs, "picks.json"), "w"), indent=1)
    print(f"{len(picks)} usuarios · {args.cold_n} interacciones cada uno → {args.inputs}")


def cold_analyze(args):
    """UserKNN para usuarios en arranque en frío: el vecindario se elige con lo que se sabe del usuario
    (sus --cold-n interacciones); los vecinos conservan todo su train. NDCG@10 sobre los likes de test,
    excluyendo lo visto en train y valid (igual para todos los métodos). Δ por usuario contra CF, con bootstrap."""
    import numpy as np
    sys.path.insert(0, ".")
    from narec.config import Config
    from narec.embeddings import TextEncoder
    split = json.load(open(args.split_file, encoding="utf-8"))
    picks = json.load(open(os.path.join(args.inputs, "picks.json")))
    users = sorted(picks); U = {u: k for k, u in enumerate(users)}
    movies = sorted({i["movie"] for p in split for i in split[p]}); M = {m: k for k, m in enumerate(movies)}
    liked, seen, texts = {p: defaultdict(set) for p in split}, defaultdict(set), {}
    for p in split:
        for i in split[p]:
            if i["rating"] >= 4.0:
                liked[p][i["user"]].add(i["movie"])
            if p == "train":
                seen[i["user"]].add(i["movie"])
                texts[(i["user"], i["movie"])] = i.get("text") or ""
    unit = lambda X: X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    center = lambda X: unit(X - X.mean(0))
    L = np.zeros((len(users), len(movies)), np.float32)
    for u, s in liked["train"].items():
        for m in s:
            L[U[u], M[m]] = 1
    Lc = np.zeros_like(L)  # likes conocidos del usuario en frío
    for u, ps in picks.items():
        for p in ps:
            if p["rating"] >= 4.0:
                Lc[U[u], M[p["movie"]]] = 1
    enc = TextEncoder(Config())
    full = TextEncoder(Config()); full.cfg.review_chunking = True
    T_full = center(unit(np.stack([full.encode([texts[(u, m)] for m in seen[u] if texts.get((u, m))], chunked=True).mean(0) for u in users])))
    T_cold = center(unit(np.stack([full.encode([texts[(u, p["movie"])] for p in picks[u]], chunked=True).mean(0) for u in users])))
    prof = [json.load(open(os.path.join(args.out, f"{u}.json"), encoding="utf-8")) for u in users]
    P = center(enc.encode([f"{p['summary']} Values: {'; '.join(p['values'])}. Dislikes: {'; '.join(p['dislikes'])}." for p in prof]))
    A = center(np.array([[p["aspects"][a] for a in ASPECTS] for p in prof], float))
    z = lambda S: (S - S.mean()) / S.std()
    rng = np.random.default_rng(0)
    sims = {
        "azar": rng.random((len(users),) * 2),
        "CF (sus n likes)": unit(Lc) @ unit(L).T,
        "SBERT promedio (n reseñas)": T_cold @ T_full.T,
    }
    # el perfil del usuario en frío se compara con el de los vecinos: usamos los perfiles completos
    # (data/taste_profiles/random) para los vecinos, si existen; si no, el mismo de frío
    ref = args.ref_profiles
    rprof = [json.load(open(os.path.join(ref, f"{u}.json"), encoding="utf-8")) for u in users]
    RP = center(enc.encode([f"{p['summary']} Values: {'; '.join(p['values'])}. Dislikes: {'; '.join(p['dislikes'])}." for p in rprof]))
    RA = center(np.array([[p["aspects"][a] for a in ASPECTS] for p in rprof], float))
    sims["perfil LLM, texto"] = P @ RP.T
    sims["perfil LLM, aspectos"] = A @ RA.T
    sims["CF + perfil (aspectos)"] = z(sims["CF (sus n likes)"]) + z(sims["perfil LLM, aspectos"])
    sims["CF + SBERT promedio"] = z(sims["CF (sus n likes)"]) + z(sims["SBERT promedio (n reseñas)"])

    def per_user(S, knn=20):
        out = []
        for u in users:
            a = U[u]; s = S[a].copy(); s[a] = -np.inf
            nb = np.argsort(-s)[:knn]
            sc = (np.maximum(s[nb], 0) + 1e-6) @ L[nb]
            for m in seen[u] | liked["valid"][u]:
                sc[M[m]] = -np.inf
            rel = liked["test"][u]
            if not rel:
                out.append(np.nan); continue
            top = np.argsort(-sc)[:10]
            dcg = sum(1 / np.log2(j + 2) for j, t in enumerate(top) if movies[t] in rel)
            out.append(dcg / sum(1 / np.log2(j + 2) for j in range(min(10, len(rel)))))
        return np.array(out)
    base = per_user(sims["CF (sus n likes)"])
    print(f"arranque en frío · n = {len(next(iter(picks.values())))} interacciones por usuario · UserKNN k=20 · NDCG@10 test")
    for name, S in sims.items():
        x = per_user(S); d = (x - base)[~np.isnan(x - base)]
        bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        extra = "" if name.startswith("CF (") else f" · Δ vs CF {d.mean():+.4f} IC95 [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] · gana {int((d > 0).sum())} / pierde {int((d < 0).sum())}"
        print(f"  {name:28s} {np.nanmean(x):.4f}{extra}")


def validate(args):
    """Valida los JSON de --out contra TasteProfile (los que escriben los subagentes)."""
    ok, bad = 0, []
    for f in sorted(os.listdir(args.out)):
        if not f.endswith(".json"):
            continue
        try:
            rec = json.load(open(os.path.join(args.out, f), encoding="utf-8"))
            TasteProfile.model_validate({k: rec[k] for k in ("values", "dislikes", "summary", "aspects")})
            if rec.get("user") != f[:-5]:
                raise ValueError(f"el campo user dice {rec['user']!r}: perfil cruzado")
            ok += 1
        except Exception as e:  # noqa: BLE001
            bad.append((f, str(e)[:120]))
    print(f"{ok} válidos · {len(bad)} inválidos")
    for f, e in bad:
        print(f"  {f}: {e}")


def check_match(args):
    """¿Cada perfil corresponde a su usuario? Compara (SBERT) el perfil contra las reseñas de entrada de
    todos los usuarios de --out: el dueño debería quedar 1.º. Los subagentes que leen varios archivos a la
    vez pueden cruzar perfiles; los que no queden 1.º (o casi) hay que rehacerlos."""
    import numpy as np
    sys.path.insert(0, ".")
    from narec.config import Config
    from narec.embeddings import TextEncoder
    enc = TextEncoder(Config())
    users = sorted(f[:-5] for f in os.listdir(args.out) if f.endswith(".json"))
    prof = [json.load(open(os.path.join(args.out, f"{u}.json"), encoding="utf-8")) for u in users]
    ptxt = [f"{p['summary']} Values: {'; '.join(p['values'])}. Dislikes: {'; '.join(p['dislikes'])}." for p in prof]
    revs = []
    for u in users:
        body = open(os.path.join(args.inputs, f"{u}.txt"), encoding="utf-8").read()
        body = body.split("Reviews:", 1)[1].split("Answer with only", 1)[0]
        revs.append([r for r in body.split("\n\n") if r.strip()])
    R = np.stack([enc.encode(r).mean(0) for r in revs])
    R -= R.mean(0); R /= np.linalg.norm(R, axis=1, keepdims=True)
    P = enc.encode(ptxt); P -= P.mean(0); P /= np.linalg.norm(P, axis=1, keepdims=True)
    S = P @ R.T
    ranks = [(int((S[i] > S[i, i]).sum()) + 1) for i in range(len(users))]
    top1 = sum(r == 1 for r in ranks)
    print(f"{len(users)} perfiles · dueño 1.º: {top1} · dueño en top 3: {sum(r <= 3 for r in ranks)}")
    for i, u in enumerate(users):
        if ranks[i] > 3:
            j = int(S[i].argmax())
            print(f"  {u}: dueño en puesto {ranks[i]} · más parecido a {users[j]}")


def analyze(args):
    import numpy as np
    from scipy.stats import rankdata, spearmanr
    sys.path.insert(0, ".")
    from narec.config import Config
    from narec.embeddings import TextEncoder

    split = json.load(open(args.split_file, encoding="utf-8"))
    profiles = {}
    for f in os.listdir(args.out):
        if f.endswith(".json"):
            p = json.load(open(os.path.join(args.out, f), encoding="utf-8"))
            profiles[p["user"]] = p
    users = sorted(profiles)
    U = {u: k for k, u in enumerate(users)}
    movies = sorted({i["movie"] for p in split for i in split[p]})
    M = {m: k for k, m in enumerate(movies)}
    liked = {p: defaultdict(set) for p in split}
    texts, seen = defaultdict(list), defaultdict(set)
    for p in split:
        for i in split[p]:
            if i["user"] not in U:
                continue
            if i["rating"] >= 4.0:
                liked[p][i["user"]].add(i["movie"])
            if p == "train":
                seen[i["user"]].add(i["movie"])
                if i.get("text"):
                    texts[i["user"]].append(i["text"])

    cfg = Config(); cfg.review_chunking = True
    enc = TextEncoder(cfg)
    unit = lambda X: X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    center = lambda X: unit(X - X.mean(0))
    sbert_mean = center(unit(np.stack([enc.encode(texts[u], chunked=True).mean(0) for u in users])))
    prof_txt = [f"{p['summary']} Values: {'; '.join(p['values'])}. Dislikes: {'; '.join(p['dislikes'])}."
                for p in (profiles[u] for u in users)]
    prof_emb = center(enc.encode(prof_txt))
    asp = center(np.array([[profiles[u]["aspects"][a] for a in ASPECTS] for u in users], float))

    def binmat(sets):
        X = np.zeros((len(users), len(movies)), np.float32)
        for u, s in sets.items():
            for m in s:
                X[U[u], M[m]] = 1
        return X
    L = binmat(liked["train"]); Ln = unit(L)
    Y = unit(binmat({u: liked["test"][u] | liked["valid"][u] for u in users}))
    iu = np.triu_indices(len(users), 1)
    tgt, cf = (Y @ Y.T)[iu], (Ln @ Ln.T)[iu]
    r = rankdata
    def resid(y, x):
        x = np.c_[np.ones_like(x), x]; return y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    sims = {"SBERT promedio (NaRec)": sbert_mean @ sbert_mean.T, "perfil LLM (texto)": prof_emb @ prof_emb.T,
            "perfil LLM (aspectos)": asp @ asp.T, "CF train (likes)": Ln @ Ln.T}
    print(f"usuarios con perfil: {len(users)} · pares {len(tgt)}")
    print(f"{'similitud':26s} Spearman con coincidir en valid+test · parcial descontando CF")
    for name, S in sims.items():
        s = S[iu]
        part = np.corrcoef(resid(r(s), r(cf)), resid(r(tgt), r(cf)))[0, 1] if "CF" not in name else float("nan")
        print(f"  {name:24s} {spearmanr(s, tgt)[0]:6.3f}   {part:6.3f}")

    test_rel = {u: liked["test"][u] for u in users}
    def ndcg(S, k=10, knn=20):
        out = []
        for u in users:
            a = U[u]; s = S[a].copy(); s[a] = -np.inf
            nb = np.argsort(-s)[:knn]; sc = np.maximum(s[nb], 0) @ L[nb]
            for m in seen[u] | liked["valid"][u]:
                sc[M[m]] = -np.inf
            rel = test_rel[u]
            if rel:
                top = np.argsort(-sc)[:k]
                dcg = sum(1 / np.log2(j + 2) for j, t in enumerate(top) if movies[t] in rel)
                out.append(dcg / sum(1 / np.log2(j + 2) for j in range(min(k, len(rel)))))
        return np.mean(out)
    z = lambda S: (S - S.mean()) / S.std()
    print(f"UserKNN (k={20}) NDCG@10 en test:")
    rng = np.random.default_rng(0); R = rng.random((len(users),) * 2); R = (R + R.T) / 2 + 1
    for name, S in [("vecinos al azar", R), *sims.items(),
                    ("CF + perfil LLM (texto)", z(sims["CF train (likes)"]) + 0.5 * z(sims["perfil LLM (texto)"]))]:
        print(f"  {name:26s} {ndcg(S):.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-file", default="runs/pca_fulltext/data/split.json")
    ap.add_argument("--out", default="data/taste_profiles",
                    help="usa una carpeta por variante, p. ej. data/taste_profiles_random")
    ap.add_argument("--word-budget", type=int, default=5000, help="palabras de reseñas de train por usuario")
    ap.add_argument("--order", choices=["recent", "random"], default="recent",
                    help="recent: las más nuevas primero · random: al azar en toda la historia")
    ap.add_argument("--reviews-dir", default="data/letterboxd_scraped/reviews_full", help="para las fechas")
    ap.add_argument("--max-words", type=int, default=250, help="palabras por reseña como máximo")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="extraer solo N usuarios (lotes pequeños)")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--dump-inputs", action="store_true", help="solo escribir las entradas para subagentes")
    ap.add_argument("--inputs", default="data/taste_profiles_inputs")
    ap.add_argument("--validate", action="store_true", help="validar los JSON de --out")
    ap.add_argument("--check-match", action="store_true", help="¿cada perfil corresponde a las reseñas de su usuario?")
    ap.add_argument("--cold-dump", action="store_true", help="entradas de arranque en frío (--cold-n reseñas)")
    ap.add_argument("--cold-analyze", action="store_true", help="UserKNN en arranque en frío")
    ap.add_argument("--cold-n", type=int, default=10)
    ap.add_argument("--ref-profiles", default="data/taste_profiles/random",
                    help="perfiles completos de los vecinos (para --cold-analyze)")
    args = ap.parse_args()
    if args.dump_inputs:
        dump_inputs(args)
    elif args.validate:
        validate(args)
    elif args.cold_dump:
        cold_dump(args)
    elif args.cold_analyze:
        cold_analyze(args)
    elif args.check_match:
        check_match(args)
    elif args.analyze:
        analyze(args)
    else:
        extract(args)


if __name__ == "__main__":
    main()
