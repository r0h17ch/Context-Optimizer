# Selector design on the DEV passage pool only (no generation): how often does each chunk-scoring
# variant rank a gold-answer chunk first / in its top 2?   cd sft && python ../util/selector_probe.py ...
import os, sys, json, argparse, collections
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import torch
from longdoc_eval import load_cfg, build_docs, encode_chunk, assemble, bm25, topk
from model.modeling import get_model


@torch.no_grad()
def attn_tensor(model, pieces, q_ids):
    _, _, end_idx, _, kv, _ = assemble(model, pieces)
    emb = model.decoder.model.embed_tokens(q_ids)
    lm = torch.cat([model.special_tokens[1:2].unsqueeze(0), emb], dim=1)
    pos = torch.arange(end_idx, end_idx + lm.size(1), device=lm.device).unsqueeze(0)
    out = model.decoder(position_ids=pos, inputs_embeds=lm, past_key_values=kv, use_cache=True, output_attentions=True)
    M = sum(p["mem_pos"].size(1) for p in pieces)
    return torch.stack([a[0, :, :, :M].float().mean(0) for a in out.attentions]).cpu()  # [L, Qpos, M] (head-mean)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_run", required=True); ap.add_argument("--n_chunks", type=int, default=8)
    ap.add_argument("--docs_per_subset", type=int, default=4); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = load_cfg(a.base_run)
    model = get_model(cfg["sft_training_config"]["model_id"], cfg["sft_task_config"], 0); model.eval()
    sd = torch.load(os.path.join(a.base_run, "output", "instruction_adapter.pt"), map_location="cpu")
    params = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in sd.items(): params[k].data.copy_(v.to(params[k].device, params[k].dtype))
    tok = model.tokenizer
    pre = tok("\n### Question:\n", add_special_tokens=False)["input_ids"]
    post = tok("\n### Answer:\n", add_special_tokens=False)["input_ids"]
    docs = build_docs(tok, a.n_chunks, a.docs_per_subset, 8, seed=0, pool="dev")
    print(len(docs), "dev docs", sum(len(d["questions"]) for d in docs), "questions")
    hits = collections.defaultdict(lambda: [0, 0]); n = 0
    sizes = None
    for d in docs:
        ids = torch.LongTensor([d["input_ids"]]).to(0); N = a.n_chunks
        with torch.no_grad():
            base = [encode_chunk(model, ids, c) for c in range(N)]
        sizes = [p["mem_pos"].size(1) for p in base]
        bounds = [0]
        for s in sizes: bounds.append(bounds[-1] + s)
        chunk_texts = [tok.decode(ids[0, c * 510:(c + 1) * 510]) for c in range(N)]
        null = attn_tensor(model, base, torch.LongTensor([pre + post]).to(0))  # question-free prior
        for q in d["questions"]:
            qt = tok(q["question"], add_special_tokens=False)["input_ids"]
            A = attn_tensor(model, base, torch.LongTensor([pre + qt + post]).to(0))  # [L, 1+len, M]
            L = A.size(0); qpos = slice(1 + len(pre), 1 + len(pre) + len(qt))  # question content tokens
            gold = set(q["gold_chunks"])
            def per_chunk(v, agg="sum"):  # v: [M]
                return [(v[bounds[c]:bounds[c + 1]].sum() if agg == "sum" else v[bounds[c]:bounds[c + 1]].max()).item() for c in range(N)]
            def drop_first(v):
                v = v.clone(); v[[bounds[c] for c in range(N)]] = 0; return v
            V = {}
            for lname, ls in [("all", slice(0, L)), ("early", slice(0, L // 3)), ("mid", slice(L // 3, 2 * L // 3)), ("late", slice(2 * L // 3, L))]:
                for pname, ps in [("allq", slice(0, A.size(1))), ("content", qpos), ("last", slice(A.size(1) - 1, A.size(1)))]:
                    v = A[ls, ps].mean((0, 1))
                    V[f"{lname}/{pname}/sum"] = per_chunk(v)
                    V[f"{lname}/{pname}/nofirst"] = per_chunk(drop_first(v))
                    V[f"{lname}/{pname}/max"] = per_chunk(drop_first(v), "max")
                    vn = null[ls, -1:].mean((0, 1))  # null prior from the last template token
                    V[f"{lname}/{pname}/contrast"] = per_chunk(drop_first(v) - drop_first(vn))
                    V[f"{lname}/{pname}/ratio"] = per_chunk(drop_first(v) / (drop_first(vn) + 1e-6), "max")
            V["bm25"] = bm25(q["question"], chunk_texts)
            V["random"] = list(torch.rand(N, generator=torch.Generator().manual_seed(n)).tolist())
            for k, s in V.items():
                hits[k][0] += bool(topk(s, 1) & gold); hits[k][1] += bool(topk(s, 2) & gold)
            n += 1
    res = sorted(((v[0] / n, v[1] / n, k) for k, v in hits.items()), reverse=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"n": n, "results": res}, open(os.path.join(a.out, f"selector_probe_n{a.n_chunks}.json"), "w"), indent=1)
    print(f"n={n} questions; top1 / top2 gold-chunk hit rate")
    for r in res[:25]: print(f"{r[0]:.3f} {r[1]:.3f} {r[2]}")
    for r in res:
        if r[2] in ("bm25", "random", "all/allq/sum"): print("REF", f"{r[0]:.3f} {r[1]:.3f} {r[2]}")


if __name__ == "__main__":
    main()
