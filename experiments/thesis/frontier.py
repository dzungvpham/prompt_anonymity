#!/usr/bin/env python
"""How much meaning must a rewrite give up to stop the linking attack? A privacy-meaning frontier.

The thesis asks whether a prompt can be rewritten so it keeps its meaning but no longer links to
its author. Real rewriters (StyleRemix, OpenAnonymity, ...) are single points. This script maps
the *space* of what a rewrite could do, in the embedding the attacker uses: each "release" moves a
new conversation's embedding somewhere, and we measure

* **linkage** -- users caught at least once by the full-embedding nearest-neighbour attack
  (cosine, max over an author's documents, known-side z-score; the lean attack of
  matched_scale.py / scale_curve.py, validated against the runner), and
* **meaning kept** -- cosine between the released and the original embedding, and
  ``neighbors_kept``: of the 10 conversations by *other* users most similar to the original, the
  share the release still retrieves (topic_utility.py's proxy).

The attacker keeps the user's original history (only new conversations are released), as in the
runner's ``--defense`` runs. Released families, each swept over a strength:

* ``noise``  -- add random Gaussian noise (a generic, identity-blind perturbation).
* ``blend``  -- move toward the conversation's topic centre: (1-a) x + a c(x); a = 1 is the
  topic-only release of the content-floor experiments.
* ``erase``  -- project out the r directions that best separate *authors* from each other
  relative to how much one author varies (Fisher/LDA directions), learned on a disjoint set of
  users -- a "remove what is personal, keep the rest" rewrite. Attacked twice: ``naive`` (the
  attacker compares against raw history) and ``adaptive`` (the attacker knows the projection and
  applies it to the history too).

Users are split at random: half ("fit" users) only train the eraser and the topic codebook, the
other half are attacked. So nothing about an attacked user is used to build its own defence.

Embedding-space moves are not text: a real rewrite has to produce text whose embedding lands
there. The frontier is a best case for any rewriter, judged by this embedding.

Usage::

    python experiments/thesis/frontier.py --out frontier.csv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.cluster import MiniBatchKMeans

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_experiment import known_configurations, load_documents_and_features  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matched_scale import unit, zscore  # noqa: E402
from scale_curve import caught_from_max  # noqa: E402
from topic_utility import neighbors  # noqa: E402


def fisher_directions(x: np.ndarray, authors: np.ndarray, r_max: int, ridge: float) -> np.ndarray:
    """Top ``r_max`` generalized eigenvectors of (between-author, within-author) scatter."""
    x = x.astype(np.float64)
    _, codes, counts = np.unique(authors, return_inverse=True, return_counts=True)
    means = np.zeros((counts.size, x.shape[1]))
    np.add.at(means, codes, x)
    means /= counts[:, None]
    centred = x - means[codes]
    within = centred.T @ centred / len(x)
    grand = x.mean(0)
    between_rows = (means - grand) * np.sqrt(counts / len(x))[:, None]
    between = between_rows.T @ between_rows
    within += ridge * np.trace(within) / x.shape[1] * np.eye(x.shape[1])
    d = x.shape[1]
    _, vectors = eigh(between, within, subset_by_index=[d - r_max, d - 1])
    vectors = vectors[:, ::-1]  # strongest first
    return vectors


def project_out(rows: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return unit(rows - (rows @ basis) @ basis.T)


def self_release(original: np.ndarray, truth: np.ndarray, known_x: np.ndarray, codes: np.ndarray,
                 m: int, beta: float = 1.0) -> np.ndarray:
    """Push each new conversation away from its *own author's* m most similar past conversations.

    A tool on the user's device has their history. Centre on the population mean, project out
    (a share ``beta`` of) the span of the m closest own past conversations, re-normalise.
    """
    centre = known_x.mean(0)
    by_user = pd.Series(np.arange(len(codes))).groupby(codes).apply(np.array)
    out = np.empty_like(original)
    for i, (row, user) in enumerate(zip(original, truth)):
        own = known_x[by_user[user]]
        top = own[np.argsort(-(own @ row))[:m]] - centre
        q, _ = np.linalg.qr(top.T)
        c = row - centre
        out[i] = centre + c - beta * (q @ (q.T @ c))
    return unit(out)


def noise_release(rows: np.ndarray, sigma: float, rng) -> np.ndarray:
    noise = rng.standard_normal(rows.shape).astype(np.float32) * (sigma / np.sqrt(rows.shape[1]))
    return unit(rows + noise)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="/Users/vandanasingh/prompt_anonymity/data/hf")
    parser.add_argument("--source", default="wildchat")
    parser.add_argument("--window", default="0075")
    parser.add_argument("--k", type=int, default=1024, help="topic codebook size for blend")
    parser.add_argument("--blend", type=float, nargs="+", default=[0.25, 0.5, 0.75, 0.9, 1.0])
    parser.add_argument("--sigma", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.5])
    parser.add_argument("--ranks", type=int, nargs="+", default=[16, 64, 256, 1024])
    parser.add_argument("--self-m", type=int, nargs="+", default=[1, 3, 10])
    parser.add_argument("--self-beta", type=float, nargs="+", default=[0.5, 1.0])
    parser.add_argument("--families", nargs="+", default=["noise", "blend", "erase", "self"])
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--queries", type=int, default=2000, help="queries for neighbors_kept")
    parser.add_argument("--pool", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    frame, x = load_documents_and_features(args.data_dir, args.source, "gemini_embedding_2")
    _, known, unknown = known_configurations(len(frame), [args.window], 0.25)[0]
    authors = frame["author_id"].to_numpy()
    k_rows, u_rows = np.arange(len(frame))[known], np.arange(len(frame))[unknown]
    users = np.unique(authors[k_rows])
    fit_users = set(rng.choice(users, len(users) // 2, replace=False))
    is_fit = np.array([a in fit_users for a in authors])
    fit_rows = k_rows[is_fit[k_rows]]
    ek, eu = k_rows[~is_fit[k_rows]], u_rows[~is_fit[u_rows]]
    eval_users, codes = np.unique(authors[ek], return_inverse=True)
    index = {u: i for i, u in enumerate(eval_users)}
    eu = eu[np.array([a in index for a in authors[eu]])]
    truth = np.array([index[a] for a in authors[eu]])
    print(f"fit users {len(fit_users)} ({len(fit_rows)} conversations); attacked users "
          f"{len(eval_users)} ({len(ek)} known, {len(eu)} new conversations, "
          f"{len(np.unique(truth))} with a new one)", flush=True)

    known_x, original = unit(x[ek]), unit(x[eu])
    # Meaning proxies: a fixed sample of new conversations and a pool of conversations.
    sample = rng.choice(len(eu), min(args.queries, len(eu)), replace=False)
    pool_rows = np.sort(rng.choice(len(frame), min(args.pool, len(frame)), replace=False))
    pool = unit(x[pool_rows])
    excluded = authors[eu][sample][:, None] == authors[pool_rows][None, :]
    clean_top = neighbors(original[sample], pool, excluded, 10)

    def score(family: str, strength, released: np.ndarray, history: np.ndarray | None = None,
              attacker: str = "naive") -> dict:
        started = time.time()
        history = known_x if history is None else history
        zk, zu = zscore(history, released)
        linked = caught_from_max(unit(zk), codes, unit(zu), truth)
        top = neighbors(released[sample], pool, excluded, 10)
        kept = float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(clean_top, top)]))
        row = {"family": family, "strength": strength, "attacker": attacker,
               "cosine": float((released * original).sum(1).mean()),
               "neighbors_kept": kept, "caught": linked}
        print(f"{family:6s} {str(strength):>6s} {attacker:8s} cosine={row['cosine']:.3f} "
              f"kept={kept:.3f} caught={linked:.3f}  ({time.time() - started:.0f}s)", flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(args.out, index=False)
        return row

    rows: list[dict] = []
    score("none", 0, original)
    # Chance: a user is "caught" if a random guess hits at least one of their conversations.
    per_user = pd.Series(truth).value_counts()
    print(f"chance (uniform guess) = {(1 - (1 - 1 / len(eval_users)) ** per_user).mean():.4f}")

    for m in args.self_m if "self" in args.families else []:
        for beta in args.self_beta:
            score("self", f"m{m}b{beta}", self_release(original, truth, known_x, codes, m, beta))

    for sigma in args.sigma if "noise" in args.families else []:
        score("noise", sigma, noise_release(original, sigma, rng))

    if "blend" not in args.families and "erase" not in args.families:
        return
    codebook = MiniBatchKMeans(n_clusters=args.k, random_state=args.seed, n_init=3, batch_size=4096)
    codebook.fit(unit(x[fit_rows]))
    centres = unit(codebook.cluster_centers_)[codebook.predict(original)]
    for a in args.blend if "blend" in args.families else []:
        score("blend", a, unit((1 - a) * original + a * centres))
    del centres

    if "erase" not in args.families:
        return
    started = time.time()
    basis = fisher_directions(unit(x[fit_rows]), authors[fit_rows], max(args.ranks), args.ridge)
    print(f"Fisher directions fitted ({time.time() - started:.0f}s)", flush=True)
    for r in args.ranks:
        q, _ = np.linalg.qr(basis[:, :r])
        q = q.astype(np.float32)
        released = project_out(original, q)
        score("erase", r, released)
        score("erase", r, released, history=project_out(known_x, q), attacker="adaptive")
    out = pd.DataFrame(rows)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
