# Score MRQA-LongDoc runs:  python longdoc_score.py <out_dir> [<out_dir> ...]
# Prints, per split (ID/OOD/ALL): SQuAD F1/EM, dF1 vs k0 (paired bootstrap 95% CI), gap recovered,
# encoder chunk-passes per question (compress-once accounting) and selector gold-chunk hit rate.
import os, sys, json, re, string, collections, random, glob

ID = {"SQuAD", "NewsQA", "TriviaQA-web", "SearchQA", "HotpotQA", "NaturalQuestionsShort"}


def norm(s):
    s = s.lower(); s = "".join(c for c in s if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split())


def f1(p, g):
    p, g = norm(p).split(), norm(g).split()
    c = sum((collections.Counter(p) & collections.Counter(g)).values())
    if c == 0: return 0.
    pr, rc = c / len(p), c / len(g); return 2 * pr * rc / (pr + rc)


def first_line(g):
    """Same post-processing for every mode: keep the first line of the generation. Without it,
    modes that drop chunks are penalised by run-on generations (the decoder keeps writing
    '### Question: ...' or free text after the answer)."""
    g = g.strip(); return g.split("\n")[0] if g else g


def score(r):
    g = first_line(r["generate"])
    return (100 * max(f1(g, a) for a in r["answers"]),
            100 * max(float(norm(g) == norm(a)) for a in r["answers"]))


def boot(d, B=1000):
    rng = random.Random(0); n = len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return bs[int(.025 * B)], bs[int(.975 * B) - 1]


def order(m):
    if m == "k0": return (0, 0, "")
    if m == "kall": return (9, 0, "")
    if m == "allbutgold": return (8, 0, "")
    if m.startswith("ret"): return (6, 0, m)
    if m.startswith("qb"): return (7, 0, m)
    mm = re.match(r"([a-z]+?)_?(\d+)$", m.replace("bm25", "bmtf"))
    if not mm: return (5, 0, m)  # baselines (kv_*), listed after the refresh modes
    kind, k = mm.groups()
    return (1, int(k), kind)


def report(out):
    runs = {}
    for p in glob.glob(os.path.join(out, "*.json")):
        d = json.load(open(p))
        if isinstance(d, dict) and "rows" in d and "mode" in d and "limit" not in d["mode"]: runs[d["mode"]] = d
    assert "k0" in runs and "kall" in runs, f"{out}: k0/kall missing"
    N = runs["k0"]["n_chunks"]
    key = lambda r: (r["doc_id"], r["qi"])
    S = {m: {key(r): (score(r), r) for r in d["rows"]} for m, d in runs.items()}
    keys = sorted(S["k0"])
    for m in S: assert set(S[m]) == set(keys), f"{m}: question set differs from k0"
    print(f"\n######## {out}   N={N} chunks, {len(keys)} questions, "
          f"{len({k[0] for k in keys})} docs, mean Q/doc={len(keys)/len({k[0] for k in keys}):.2f}")
    for split, ks in [("ID", [k for k in keys if S["k0"][k][1]["subset"] in ID]),
                      ("OOD", [k for k in keys if S["k0"][k][1]["subset"] not in ID]), ("ALL", keys)]:
        if not ks: continue
        mean = lambda m, j=0: sum(S[m][k][0][j] for k in ks) / len(ks)
        gap = mean("kall") - mean("k0")
        print(f"\n== {split} n={len(ks)}   gap (kall-k0) = {gap:+.2f} F1")
        print(f"{'mode':10s} {'F1':>6s} {'EM':>6s} {'dF1 vs k0 [95% CI]':>24s} {'gap rec':>8s} {'enc/q':>6s} {'%full':>6s} {'hit':>5s}")
        for m in sorted(S, key=order):
            d = [S[m][k][0][0] - S["k0"][k][0][0] for k in ks]; lo, hi = boot(d)
            rows = [S[m][k][1] for k in ks]
            enc = sum(r["enc"] if "enc" in r else N if m == "kall" else len(r["refresh"]) if m.startswith("ret_") else
                      N / r["n_docq"] if m.startswith("retsac_") else N / r["n_docq"] + len(r["refresh"]) for r in rows) / len(rows)
            hit = sum(bool(set(r["refresh"]) & set(r["gold_chunks"])) for r in rows) / len(rows)
            print(f"{m:10s} {mean(m):6.2f} {mean(m,1):6.2f} {sum(d)/len(d):+7.2f} [{lo:+.2f},{hi:+.2f}]"
                  f" {100*(mean(m)-mean('k0'))/gap if gap else float('nan'):7.0f}% {enc:6.2f} {100*enc/N:5.0f}% {hit:5.2f}")
    print("\n== per-subset F1 (" + " / ".join(sorted(S, key=order)) + ")")
    for sub in sorted({S["k0"][k][1]["subset"] for k in keys}):
        ks = [k for k in keys if S["k0"][k][1]["subset"] == sub]
        print(f"{sub:24s} n={len(ks):4d} " + " ".join(f"{sum(S[m][k][0][0] for k in ks)/len(ks):6.2f}" for m in sorted(S, key=order)))


if __name__ == "__main__":
    for o in sys.argv[1:]: report(o)
