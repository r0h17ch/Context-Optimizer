# Score the partial-refresh pilot with standard SQuAD F1/EM (max over all golds).
#
#   python util/refresh_score.py sanity <out_dir>   -> exit 1 unless the endpoints reproduce
#                                                      the original BASE / TGA generations
#   python util/refresh_score.py report <out_dir>   -> results table + paired bootstrap vs k0
import json, os, sys, random, collections, re, string


def norm(s):  # same normalisation as refresh_eval.norm / squad_rescore.norm
    s = s.lower(); s = "".join(c for c in s if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split())

ID = ["SQuAD", "NewsQA", "TriviaQA-web", "SearchQA", "HotpotQA", "NaturalQuestionsShort"]


def f1(p, g):
    p, g = norm(p).split(), norm(g).split()
    if not p or not g: return float(p == g)
    c = sum((collections.Counter(p) & collections.Counter(g)).values())
    if c == 0: return 0.0
    pr, rc = c / len(p), c / len(g); return 2 * pr * rc / (pr + rc)


def scores(row):
    return (max(f1(row["generate"], x) for x in row["answers"]),
            max(float(norm(row["generate"]) == norm(x)) for x in row["answers"]))


def load(out, name):
    p = os.path.join(out, name)
    return json.load(open(p)) if os.path.exists(p) else None


def sanity(out):
    ok = True
    for fname, which in [("k0_lmbase.json", "base_run"), ("kall_lmtga.json", "tga_run")]:
        d = load(out, fname)
        if d is None:
            print(f"SANITY FAIL: {fname} missing"); ok = False; continue
        ref_path = os.path.join(d[which], "output", f"instruction_inference_results_stride{d['stride']}.json")
        ref = json.load(open(ref_path))
        same = [r["generate"] == ref[r["i"]]["generate"] for r in d["rows"]]
        for r in d["rows"]: assert ref[r["i"]]["qid"] == r["qid"], "index misalignment"
        f_new = 100 * sum(scores(r)[0] for r in d["rows"]) / len(d["rows"])
        f_ref = 100 * sum(scores({"generate": ref[r["i"]]["generate"], "answers": r["answers"]})[0]
                          for r in d["rows"]) / len(d["rows"])
        rate = sum(same) / len(same)
        good = rate >= 0.98 and abs(f_new - f_ref) < 0.3
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} {fname} vs {d[which]}: identical generations "
              f"{rate:.2%} of {len(same)}, F1 {f_new:.2f} vs original {f_ref:.2f}")
    print("SANITY", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def report(out):
    runs = {}
    for f in sorted(os.listdir(out)):
        if f.endswith(".json") and "_limit" not in f:
            d = json.load(open(os.path.join(out, f)))
            runs[f[:-5]] = {r["i"]: r for r in d["rows"]}
    base = runs["k0_lmbase"]; top = runs.get("kall_lmtga")
    order = ["k0_lmbase", "random1_lmbase", "overlap1_lmbase", "oracle1_lmbase", "overlap2_lmbase",
             "kall_lmbase", "kall_lmtga"]
    names = [n for n in order if n in runs] + [n for n in runs if n not in order]
    print(f"examples: {len(base)} multi-chunk (stride-10 eval); "
          f"chunk counts {dict(sorted(collections.Counter(r['n_chunks'] for r in base.values()).items()))}")
    random.seed(0)
    for dom in ["ID", "OOD"]:
        idx = [i for i, r in base.items() if (r["subset"] in ID) == (dom == "ID")]
        print(f"\n== {dom}  n={len(idx)}  (micro-average SQuAD F1 / EM over multi-chunk examples)")
        print(f"{'run':18s} {'F1':>6s} {'EM':>6s} {'dF1 vs k0 [95% CI]':>26s} {'gap rec.':>8s} {'chunks recomp.':>14s} {'oracle hit':>10s}")
        sc = {n: {i: scores(runs[n][i]) for i in idx if i in runs[n]} for n in names}
        f0 = sum(sc["k0_lmbase"][i][0] for i in idx) / len(idx)
        fa = sum(sc["kall_lmtga"][i][0] for i in idx) / len(idx) if top else None
        for n in names:
            if len(sc[n]) != len(idx): print(f"{n:18s} incomplete ({len(sc[n])}/{len(idx)})"); continue
            F = sum(sc[n][i][0] for i in idx) / len(idx); E = sum(sc[n][i][1] for i in idx) / len(idx)
            dl = [sc[n][i][0] - sc["k0_lmbase"][i][0] for i in idx]
            bs = sorted(sum(random.choice(dl) for _ in dl) / len(dl) for _ in range(1000))
            gap = (F - f0) / (fa - f0) if fa is not None and fa != f0 else float("nan")
            frac = sum(len(runs[n][i]["refresh"]) / runs[n][i]["n_chunks"] for i in idx) / len(idx)
            hits = [runs[n][i]["oracle_found"] for i in idx if runs[n][i]["oracle_found"] is not None]
            hit = f"{sum(hits)/len(hits):.0%}" if hits else "-"
            print(f"{n:18s} {100*F:6.2f} {100*E:6.2f} {100*(F-f0):+7.2f} [{100*bs[25]:+.2f}, {100*bs[974]:+.2f}] "
                  f"{gap:8.0%} {frac:14.0%} {hit:>10s}")
    print("\n== per-subset F1 (k0 / overlap1 / oracle1 / kall)")
    by = collections.defaultdict(list)
    for i, r in base.items(): by[r["subset"]].append(i)
    for s, ii in sorted(by.items()):
        vals = []
        for n in ["k0_lmbase", "overlap1_lmbase", "oracle1_lmbase", "kall_lmtga"]:
            vals.append(f"{100*sum(scores(runs[n][i])[0] for i in ii)/len(ii):6.2f}" if n in runs else "     -")
        print(f"{s:24s} n={len(ii):5d} " + " ".join(vals))


if __name__ == "__main__":
    {"sanity": sanity, "report": report}[sys.argv[1]](sys.argv[2])
