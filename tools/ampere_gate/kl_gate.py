"""Paired teacher-forced rows, natural logarithms, bounded scratch space."""

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def logp(row):
    shifted = np.asarray(row, dtype=np.float64) - np.max(row)
    return shifted - np.log(np.exp(shifted).sum())


def measure(ref, cand, targets, vocab):
    targets = np.asarray(targets)
    require(
        targets.ndim == 1
        and targets.size
        and targets.dtype.kind in "ui"
        and vocab > 1
        and np.all((targets >= 0) & (targets < vocab)),
        "invalid labels",
    )
    require(ref.shape == cand.shape == (len(targets), vocab), "full vocabulary and equal rows required")
    kl, delta, agree = [], [], []
    for r, c, t in zip(ref, cand, targets):
        require(np.isfinite(r).all() and np.isfinite(c).all(), "nonfinite logits")
        a, b = logp(r), logp(c)
        d = a - b
        kl.append((np.exp(a) * d).sum())
        delta.append(d[t])
        agree.append(a.argmax() == b.argmax())
    require(np.isfinite([kl, delta]).all(), "nonfinite scores")
    return {
        "tokens": len(kl),
        "mean_kl": float(np.mean(kl)),
        "p95_kl": float(np.percentile(kl, 95)),
        "max_kl": float(max(kl)),
        "top1_match": float(np.mean(agree)),
        "delta_nll": float(np.mean(delta)),
        "passed": bool(np.mean(kl) < 0.01),
    }
