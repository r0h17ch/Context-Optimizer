# KV-cache eviction baselines on MRQA-LongDoc at SAC's memory budget (34 of every 510 tokens kept).
# Same documents/questions (docs.json from longdoc_eval.py), same frozen Llama-3.2-1B, same prompt
# template as SAC. Uses NVIDIA kvpress (separate venv, newer transformers).
#   query-agnostic (compress once per doc, reuse for all questions): streaming, knorm, snapkv, expected, kvzip
#   query-aware (question inside the compressed prompt, re-prefill per question): snapkv_q
#   full: no compression (upper reference)
#   ~/kvp_venv/bin/python kv_baseline.py --docs <out>/docs.json --out <out> --press snapkv
import os, sys, json, argparse, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import kvpress

KEEP = 34 / 510
QFMT = {"sac": "\n### Question:\n{q}\n### Answer:\n",
        "short": "\n### Question:\n{q}\n(Answer with a short phrase copied from the context.)\n### Answer:\n",
        "fewshot": "\n### Question:\nWhat is the capital of France?\n### Answer:\nParis\n### Question:\nWho wrote Hamlet?\n### Answer:\nWilliam Shakespeare\n### Question:\n{q}\n### Answer:\n"}


def make_press(name):
    ratio = 1 - KEEP
    if name in ("full",): return None
    if name == "streaming": return kvpress.StreamingLLMPress(compression_ratio=ratio)
    if name == "knorm": return kvpress.KnormPress(compression_ratio=ratio)
    if name in ("snapkv", "snapkv_q"): return kvpress.SnapKVPress(compression_ratio=ratio)
    if name == "expected": return kvpress.ExpectedAttentionPress(compression_ratio=ratio)
    if name == "kvzip": return kvpress.KVzipPress(compression_ratio=ratio)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--press", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--qfmt", default="fewshot", choices=list(QFMT))
    ap.add_argument("--model", default=os.path.expanduser("~/sac_assets/models/Llama-3.2-1B"))
    a = ap.parse_args()
    docs = json.load(open(a.docs))
    if a.limit: docs = docs[:a.limit]
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="eager"
                                                 if a.press in ("snapkv", "snapkv_q") else "sdpa").to("cuda").eval()
    pipe = pipeline("kv-press-text-generation", model=model, tokenizer=tok, device="cuda")
    press = make_press(a.press)
    rows, t0 = [], time.time()
    for d in docs:
        ctx = tok.decode(d["input_ids"][1:])  # "### Context:\n" + passages (bos added by the pipeline)
        qs = [QFMT[a.qfmt].format(q=q["question"]) for q in d["questions"]]
        if a.press == "snapkv_q":  # query-aware (kvpress convention): question inside the compressed context and after it
            answers = [pipe(ctx + q, question=q, press=press, max_new_tokens=24)["answer"] for q in qs]
        else:
            answers = pipe(ctx, questions=qs, press=press, max_new_tokens=24)["answers"]
        for qi, (q, ans) in enumerate(zip(d["questions"], answers)):
            ans = ans.strip().split("\n")[0].replace("<|end_of_text|>", "").strip().rstrip(".")
            rows.append({"doc_id": d["doc_id"], "subset": d["subset"], "qi": qi, "qid": q["qid"],
                         "n_docq": len(d["questions"]), "refresh": [], "gold_chunks": q["gold_chunks"],
                         "generate": ans, "answers": q["answers"]})
    n_chunks = max(1, -(-len(docs[0]["input_ids"]) // 510))
    name = f"kv_{a.press}" + (f"_{a.qfmt}" if a.qfmt != "fewshot" else "") + (f"_limit{a.limit}" if a.limit else "")
    json.dump({"mode": name, "n_chunks": n_chunks, "rows": rows, "secs": time.time() - t0},
              open(os.path.join(a.out, f"{name}.json"), "w"))
    print("wrote", name, len(rows), f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
