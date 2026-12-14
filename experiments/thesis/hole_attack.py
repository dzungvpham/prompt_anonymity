#!/usr/bin/env python
"""Adaptive check for frontier.py's self-aware release: does pushing a prompt away from its
author's own past prompts leave a detectable "hole"? The attacker ranks users by how close to
exactly-orthogonal (centred) the release is to one of their past conversations. Same split as
frontier.py (seed 0, window 0075). Run from the worktree root with PYTHONPATH=src.
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "experiments")
sys.path.insert(0, "experiments/thesis")
from run_experiment import known_configurations, load_documents_and_features  # noqa: E402
from matched_scale import unit  # noqa: E402
from frontier import self_release  # noqa: E402

frame, x = load_documents_and_features("/Users/vandanasingh/prompt_anonymity/data/hf", "wildchat",
                                       "gemini_embedding_2")
_, known, unknown = known_configurations(len(frame), ["0075"], 0.25)[0]
authors = frame["author_id"].to_numpy()
rng = np.random.default_rng(0)
k_rows, u_rows = np.arange(len(frame))[known], np.arange(len(frame))[unknown]
users = np.unique(authors[k_rows])
fit = set(rng.choice(users, len(users) // 2, replace=False))
is_fit = np.array([a in fit for a in authors])
ek, eu = k_rows[~is_fit[k_rows]], u_rows[~is_fit[u_rows]]
eval_users, codes = np.unique(authors[ek], return_inverse=True)
idx = {u: i for i, u in enumerate(eval_users)}
eu = eu[np.array([a in idx for a in authors[eu]])]
truth = np.array([idx[a] for a in authors[eu]])
K, O = unit(x[ek]), unit(x[eu])
del x
mu = K.mean(0)
Kc = unit(K - mu)
order = np.argsort(codes, kind="stable")
Kc_s, c_s = Kc[order], codes[order]
starts = np.flatnonzero(np.r_[True, c_s[1:] != c_s[:-1]])


def caught(score):
    t = score[np.arange(len(score)), truth]
    h = ((score > t[:, None]).sum(1) == 0) & ((score == t[:, None]).sum(1) == 1)
    return pd.Series(h).groupby(truth).any().mean()


def hole(R):
    out = np.empty((len(R), len(eval_users)), np.float32)
    for s in range(0, len(R), 512):
        sim = np.abs(unit(R[s:s + 512] - mu) @ Kc_s.T)
        out[s:s + 512] = -np.minimum.reduceat(sim, starts, axis=1)  # most-orthogonal doc wins
    return out


for name, m, beta in [("none", 0, 0), ("m1b1.0", 1, 1.0), ("m10b1.0", 10, 1.0),
                      ("m1b0.5", 1, 0.5), ("m10b0.5", 10, 0.5)]:
    R = O if m == 0 else self_release(O, truth, K, codes, m, beta)
    print(name, "hole-attack caught=%.3f" % caught(hole(R)), flush=True)
