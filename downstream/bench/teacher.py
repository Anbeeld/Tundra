"""Optional full-vocabulary comparison of fixed-trace sidecars, no model execution."""
import json


def compare_teacher(folder, jobs, weights, digest):
    import numpy as np

    def load(job):
        name = job["engine"]
        meta = json.loads((folder / (name + ".json")).read_text())
        path = folder / (name + ".f32")
        if (meta["binary_sha256"] != job["binary_sha256"] or meta["logits_sha256"] != digest(path)
                or meta["weight_sha256"] != weights[name] or meta["ctx"] != job["ctx"]):
            raise ValueError("unbound teacher trace " + name)
        labels, vocab = meta["teacher_ids"], meta["vocab"]
        if (type(vocab) is not int or vocab < 2 or not labels or not meta["prompt_ids"]
                or any(type(t) is not int or not 0 <= t < vocab for t in labels + meta["prompt_ids"])
                or path.stat().st_size != 4 * len(labels) * vocab):
            raise ValueError("invalid trace shape")
        return (meta["prompt_ids"], labels, vocab), np.memmap(path, "<f4", "r", shape=(len(labels), vocab))

    def logp(x):
        if not np.isfinite(x).all():
            raise ValueError("nonfinite logits")
        y = x.astype(np.float64) - x.max()
        return y - np.log(np.exp(y).sum())

    identity, reference = load(jobs[0])
    result = {}
    for job in jobs:
        key, candidate = load(job)
        if key != identity:
            raise ValueError("different token trace or vocabulary")
        values = []
        same = 0
        for a, b in zip(reference, candidate):
            p, q = logp(a), logp(b)
            values.append(float(np.dot(np.exp(p), p - q)))
            same += int(a.argmax() == b.argmax())
        result[job["engine"]] = {"full_kl": sum(values) / len(values), "top1_match": same / len(values),
                                 "teacher_n": len(values)}
    return result
