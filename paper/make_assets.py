# Build paper tables/figures from the run JSONs synced into paper/data/<tag>_n<N>/*.json
#   benchmarks: ld = composite MRQA-LongDoc (unrelated passages glued), sq = natural SQuAD-article documents
#   tags: <b>_o1 / <b>_o2 = (SAC, SAC-Q) adapter pairs trained on two data orders; <b>_mix = chunk-query-dropout
#         adapter; <b>_coex = coexistence adapter ([LM] token of SAC); <b>_coexlm = same, its own [LM] token;
#         <b>_qb_o1 / <b>_qb_o2 = question-batched compression runs (same adapters as o1 / o2)
#         <b>_qb_mq = same with the multi-question-trained adapter r7_mq as the query-aware encoder
#   python make_assets.py   -> paper/tables/*.tex, paper/figs/*.pdf, paper/data/summary.json
# Every number goes through longdoc_score.score (first-line SQuAD F1/EM), the scorer the queues use.
import os, sys, json, glob, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "SAC", "util"))
from longdoc_score import score, ID

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
NS = [4, 8, 16]
FAST = "--fast" in sys.argv  # skip bootstrap


def load(run_dir):
    out = {}
    for p in glob.glob(os.path.join(DATA, run_dir, "*.json")):
        d = json.load(open(p))
        if isinstance(d, dict) and "rows" in d and "mode" in d and "limit" not in d["mode"]:
            out[d["mode"]] = {(r["doc_id"], r["qi"]): r for r in d["rows"]}
    ref = out.get("k0") or (next(iter(out.values())) if out else None)
    for m in out: assert set(out[m]) == set(ref), f"{run_dir}/{m}: question set differs"
    return out


def keys_for(runs, split):
    ks = sorted(next(iter(runs.values())))
    any_m = next(iter(runs.values()))
    return ks if split == "ALL" else [k for k in ks if (any_m[k]["subset"] in ID) == (split == "ID")]


def enc_cost(mode, r, N):
    if "enc" in r: return r["enc"]
    if mode == "kall": return N
    if mode.startswith("ret_"): return len(r["refresh"])
    if mode.startswith("retsac_"): return N / r["n_docq"]
    return N / r["n_docq"] + len(r["refresh"])


_MEMO = {}


def stats(runs, mode, N, split="ALL"):
    key = (id(runs), mode, N, split)
    if key not in _MEMO: _MEMO[key] = _stats(runs, mode, N, split)
    return _MEMO[key]


def _stats(runs, mode, N, split="ALL"):
    if mode not in runs: return None
    ks = keys_for(runs, split)
    if not ks: return None
    sc = [score(runs[mode][k]) for k in ks]
    enc = sum(enc_cost(mode, runs[mode][k], N) for k in ks) / len(ks)
    hit = sum(bool(set(runs[mode][k]["refresh"]) & set(runs[mode][k]["gold_chunks"])) for k in ks) / len(ks)
    long = sum(len(runs[mode][k]["generate"].split()) > 30 for k in ks) / len(ks)
    return {"F1": sum(s[0] for s in sc) / len(sc), "EM": sum(s[1] for s in sc) / len(sc), "enc": enc, "hit": hit,
            "runon": long, "f1s": [s[0] for s in sc], "n": len(ks)}


def boot_diff(a, b, B=1000):
    d = [x - y for x, y in zip(a, b)]; rng = random.Random(0); n = len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return sum(d) / n, bs[25], bs[974]


ALL_RUNS = {}


def get(tag, N):
    if (tag, N) not in ALL_RUNS: ALL_RUNS[(tag, N)] = load(f"{tag}_n{N}")
    return ALL_RUNS[(tag, N)]


def cell(tags, mode, N, split="ALL", key="F1"):
    """mean over the tags (data orders) that have this mode; returns (value, n_tags)"""
    vals = [stats(get(t, N), mode, N, split) for t in tags]
    vals = [v[key] for v in vals if v]
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)


def rows_for(b):
    P = [f"{b}_o1", f"{b}_o2"]; Q = [f"{b}_qb_o1", f"{b}_qb_o2"]; MQ = [f"{b}_qb_mq"]
    return [  # (group, label, tags, mode)
        ("Compress once (query-agnostic SAC)", r"SAC, no refresh", P, "k0"),
        ("Partial refresh (SAC cache + $k$ query-aware chunks)", r"random, $k{=}2$", P, "random2"),
        (None, r"oracle, $k{=}1$", P, "oracle1"),
        (None, r"BM25, $k{=}1$", P, "bm25_1"),
        (None, r"BM25, $k{=}2$", P, "bm25_2"),
        (None, r"BM25, $k{=}4$", P, "bm25_4"),
        (None, r"BM25 $k{=}2$, keep 1 more SAC chunk, drop rest", P, "hyb2+1"),
        (None, r"BM25 $k{=}2$, keep 2 more SAC chunks, drop rest", P, "hyb2+2"),
        ("Retrieve, then compress query-aware", r"BM25 top-1", P, "ret_bm25_1"),
        (None, r"BM25 top-2", P, "ret_bm25_2"),
        (None, r"BM25 top-4", P, "ret_bm25_4"),
        ("Question-batched, training-free (SAC-Q)", r"all chunks, all questions", Q, "qball"),
        (None, r"routed, BM25 top-1", Q, "qbret_bm25_1"),
        (None, r"routed, BM25 top-2", Q, "qbret_bm25_2"),
        (None, r"routed, BM25 top-4", Q, "qbret_bm25_4"),
        ("Question-batched, multi-question trained (ours)", r"all chunks, all questions", MQ, "qball"),
        (None, r"routed, BM25 top-1", MQ, "qbret_bm25_1"),
        (None, r"routed, BM25 top-2", MQ, "qbret_bm25_2"),
        (None, r"routed, BM25 top-4", MQ, "qbret_bm25_4"),
        ("Query-aware everywhere (SAC-Q)", r"all chunks ($k{=}N$)", P, "kall"),
    ]


def rows_train(b):
    M, C, L, MQ = [f"{b}_mix"], [f"{b}_coex"], [f"{b}_coexlm"], [f"{b}_qb_mq"]
    return [
        ("Chunk query dropout (one adapter)", r"no refresh", M, "k0"),
        (None, r"BM25 refresh, $k{=}2$", M, "bm25_2"),
        (None, r"retrieve BM25 top-2", M, "ret_bm25_2"),
        (None, r"all chunks", M, "kall"),
        ("Coexistence training (frozen SAC)", r"BM25 refresh, $k{=}2$", C, "bm25_2"),
        (None, r"BM25 refresh, $k{=}2$, own [LM]", L, "bm25_2"),
        (None, r"BM25 $k{=}2$ + 2 SAC, own [LM]", L, "hyb2+2"),
        (None, r"retrieve BM25 top-2", C, "ret_bm25_2"),
        (None, r"all chunks", C, "kall"),
        ("Multi-question training (single question)", r"retrieve BM25 top-1", MQ, "ret_bm25_1"),
        (None, r"retrieve BM25 top-2", MQ, "ret_bm25_2"),
        (None, r"retrieve BM25 top-4", MQ, "ret_bm25_4"),
        (None, r"all chunks", MQ, "kall"),
    ]


def fmt(v, nt, want):
    if v is None: return "--"
    return f"{v:.1f}" + (r"$^\dagger$" if nt < want else "")


def table(rows, split="ALL", ns=NS):
    lines = [r"\begin{tabular}{l" + "rr" * len(ns) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{$N{{=}}{n}$}}" for n in ns) + r" \\",
             " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(ns))),
             "Method & " + " & ".join(["F1 & Enc."] * len(ns)) + r" \\", r"\midrule"]
    first, pending = True, None
    for group, label, tags, mode in rows:
        if group: pending = group
        if all(cell(tags, mode, n, split)[0] is None for n in ns): continue
        if pending:
            if not first: lines.append(r"\midrule")
            lines.append(rf"\multicolumn{{{1 + 2 * len(ns)}}}{{l}}{{\textit{{{pending}}}}} \\"); first = False; pending = None
        cs = []
        for n in ns:
            v, nt = cell(tags, mode, n, split)
            e, _ = cell(tags, mode, n, split, "enc")
            cs += [fmt(v, nt, len(tags)), "--" if e is None else f"{e:.2f}"]
        lines.append(rf"\quad {label} & " + " & ".join(cs) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def pareto(b, N=8, path=None, title=None):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.2, 2.5))
    P = [f"{b}_o1", f"{b}_o2"]; Q = [f"{b}_qb_o1", f"{b}_qb_o2"]
    series = [("SAC + BM25 refresh", P, ["k0", "bm25_1", "bm25_2", "bm25_4", "kall"], "o-", "#1f5aa6"),
              ("SAC + random refresh", P, ["k0", "random2", "kall"], "s--", "#999999"),
              ("Refresh + drop (hybrid)", P, ["hyb2+1", "hyb2+2"], "P", "#8e44ad"),
              ("Retrieve + query-aware", P, ["ret_bm25_1", "ret_bm25_2", "ret_bm25_4", "kall"], "^-", "#c0392b"),
              ("Question-batched, training-free", Q, ["qbret_bm25_1", "qbret_bm25_2", "qbret_bm25_4", "qball"], "*--", "#f0b27a"),
              ("Question-batched, trained (ours)", [f"{b}_qb_mq"], ["qbret_bm25_1", "qbret_bm25_2", "qbret_bm25_4", "qball"], "*-", "#d35400")]
    for name, tags, modes, sty, col in series:
        pts = [(cell(tags, m, N, key="enc")[0], cell(tags, m, N)[0]) for m in modes]
        pts = [p for p in pts if p[0] is not None]
        if pts: ax.plot(*zip(*pts), sty, color=col, label=name, ms=4, lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xlabel(f"encoder chunk passes per question (N={N})"); ax.set_ylabel("F1")
    if title: ax.set_title(title, fontsize=8)
    ax.grid(alpha=.3, lw=.5); ax.legend(fontsize=5.5, frameon=True, framealpha=0.85, edgecolor="none", loc="best")
    fig.tight_layout(); fig.savefig(path or os.path.join(HERE, "figs", f"pareto_{b}_n{N}.pdf")); plt.close(fig)


PAIRS = [("bm25_2", "k0"), ("bm25_1", "k0"), ("oracle1", "k0"), ("allbutgold", "k0"), ("kall", "k0"),
         ("ret_bm25_2", "bm25_2"), ("ret_bm25_1", "bm25_1"), ("ret_bm25_4", "kall"), ("hyb2+2", "bm25_2"),
         ("hyb2+2", "ret_bm25_2"), ("retsac_bm25_2", "k0"),
         ("qball", "k0"), ("qball", "kall"), ("qbret_bm25_1", "ret_bm25_1"), ("qbret_bm25_2", "ret_bm25_2"),
         ("qbret_bm25_4", "ret_bm25_4"), ("qbret_bm25_2", "k0")]
TAGS = ["ld_o1", "ld_o2", "ld_mix", "ld_coex", "sq_o1", "sq_o2", "sq_mix", "sq_coex", "sq_coexlm", "sq_qb_o1", "sq_qb_o2",
        "ld_qb_o1", "sq_qb_mq", "ld_qb_mq"]

if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "tables"), exist_ok=True); os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
    summary = {}
    for tag in TAGS:
        for N in NS:
            runs = get(tag, N)
            if not runs: continue
            S = summary[f"{tag}_n{N}"] = {}
            for split in ["ALL", "ID", "OOD"]:
                for m in runs:
                    s = stats(runs, m, N, split)
                    if s: S[f"{split}/{m}"] = {k: v for k, v in s.items() if k != "f1s"}
                if FAST: continue
                for a, b in PAIRS:
                    if a in runs and b in runs and stats(runs, a, N, split):
                        mu, lo, hi = boot_diff(stats(runs, a, N, split)["f1s"], stats(runs, b, N, split)["f1s"])
                        S[f"{split}/{a}-{b}"] = {"d": mu, "lo": lo, "hi": hi}
    json.dump(summary, open(os.path.join(DATA, "summary.json"), "w"), indent=1)
    for b in ["ld", "sq"]:
        splits = ["ALL", "ID", "OOD"] if b == "ld" else ["ALL"]
        for split in splits:
            open(os.path.join(HERE, "tables", f"{b}_main_{split}.tex"), "w").write(table(rows_for(b), split))
        open(os.path.join(HERE, "tables", f"{b}_train.tex"), "w").write(table(rows_train(b)))
        for N in NS: pareto(b, N)
    for t, S in summary.items():
        print(t, {k[4:]: round(v["F1"], 2) for k, v in S.items() if k.startswith("ALL/") and "F1" in v})
        print("   ", {k[4:]: f'{v["d"]:+.2f}[{v["lo"]:+.2f},{v["hi"]:+.2f}]' for k, v in S.items() if k.startswith("ALL/") and "d" in v})
