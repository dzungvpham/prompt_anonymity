#!/usr/bin/env python
"""What, in words, links a new prompt to its author's past prompts? (Guides a text rewriter.)

For every new conversation of the attacked users (the frontier.py split), take the author's own
past conversation the nearest-neighbour attack scores highest -- the one doing the linking -- and
classify what the two texts share:

* ``reused_text``  -- an identical run of 8+ words (a pasted template, a reused instruction).
* ``rare_word``    -- otherwise, a shared word that is rare in the corpus (in < 0.05% of a
  30k-conversation sample: names, project identifiers, unusual terms).
* ``neither``      -- no verbatim overlap of either kind; the link is "softer" (phrasing, topic).

Split by whether the attack caught that conversation (true author ranked strictly first). Counts
only; no message text is written out.

Usage::

    python experiments/thesis/what_links.py --out what_links.csv
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_experiment import (known_configurations, load_document_texts,  # noqa: E402
                            load_documents_and_features)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matched_scale import unit, zscore  # noqa: E402

WORD = re.compile(r"[a-z0-9_]+(?:[-'.][a-z0-9_]+)*|[^\sa-z0-9_]", re.IGNORECASE)


def words(text: str) -> list[str]:
    return [w.lower() for w in WORD.findall(text)]


def shared_run(a: list[str], b: list[str], n: int) -> bool:
    grams = {tuple(a[i:i + n]) for i in range(len(a) - n + 1)}
    return any(tuple(b[i:i + n]) in grams for i in range(len(b) - n + 1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="/Users/vandanasingh/prompt_anonymity/data/hf")
    parser.add_argument("--source", default="wildchat")
    parser.add_argument("--window", default="0075")
    parser.add_argument("--ngram", type=int, default=8)
    parser.add_argument("--rare", type=float, default=0.0005)
    parser.add_argument("--df-sample", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    frame, x = load_documents_and_features(args.data_dir, args.source, "gemini_embedding_2")
    _, known, unknown = known_configurations(len(frame), [args.window], 0.25)[0]
    authors = frame["author_id"].to_numpy()
    k_rows, u_rows = np.arange(len(frame))[known], np.arange(len(frame))[unknown]
    users = np.unique(authors[k_rows])  # same split as frontier.py (same rng draw order)
    fit_users = set(rng.choice(users, len(users) // 2, replace=False))
    is_fit = np.array([a in fit_users for a in authors])
    ek, eu = k_rows[~is_fit[k_rows]], u_rows[~is_fit[u_rows]]
    eval_users, codes = np.unique(authors[ek], return_inverse=True)
    index = {u: i for i, u in enumerate(eval_users)}
    eu = eu[np.array([a in index for a in authors[eu]])]
    truth = np.array([index[a] for a in authors[eu]])

    zk, zu = zscore(unit(x[ek]), unit(x[eu]))
    zk, zu = unit(zk), unit(zu)
    order = np.argsort(codes, kind="stable")
    starts = np.flatnonzero(np.r_[True, codes[order][1:] != codes[order][:-1]])
    caught = np.empty(len(eu), dtype=bool)
    own_best = np.empty(len(eu), dtype=np.int64)
    by_user = pd.Series(np.arange(len(codes))).groupby(codes).apply(np.array)
    for s in range(0, len(eu), 512):
        sim = zu[s:s + 512] @ zk[order].T
        scores = np.maximum.reduceat(sim, starts, axis=1)
        true = scores[np.arange(len(scores)), truth[s:s + 512]]
        caught[s:s + 512] = (((scores > true[:, None]).sum(1) == 0)
                             & ((scores == true[:, None]).sum(1) == 1))
    for i, user in enumerate(truth):
        own = by_user[user]
        own_best[i] = own[np.argmax(zk[own] @ zu[i])]
    del x, zk, zu

    sample = rng.choice(len(frame), min(args.df_sample, len(frame)), replace=False)
    need = np.unique(np.r_[eu, ek[own_best], sample])
    texts = dict(zip(need, load_document_texts(args.data_dir, args.source, "none",
                                               frame["doc_id"].iloc[need])))
    df = pd.Series([w for r in sample for w in set(words(texts[r]))]).value_counts()
    common = set(df[df / len(sample) >= args.rare].index)

    rows = []
    for i in range(len(eu)):
        a, b = words(texts[eu[i]]), words(texts[ek[own_best[i]]])
        reused = shared_run(a, b, args.ngram)
        rare = {w for w in set(a) & set(b) if w not in common and len(w) > 2
                and not w.isdigit()}
        rows.append({"caught": bool(caught[i]), "user": int(truth[i]),
                     "kind": "reused_text" if reused else ("rare_word" if rare else "neither"),
                     "n_rare": len(rare)})
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(f"{len(out)} new conversations, {out.caught.mean():.3f} caught")
    print((pd.crosstab(out.caught, out.kind, normalize="index") * 100).round(1).to_string())
    print("caught rate by kind:")
    print((out.groupby("kind").caught.agg(["mean", "size"])).round(3).to_string())


if __name__ == "__main__":
    main()
