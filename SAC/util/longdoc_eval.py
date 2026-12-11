# Long-document, multi-question evaluation of partial query-aware refresh (E2).
#
# Benchmark ("MRQA-LongDoc"): each document concatenates distinct MRQA test passages from one
# subset until it fills exactly N chunks of 510 tokens; every included passage contributes one
# question (up to --max_q per document). Compress-once setting: the query-agnostic SAC anchors of
# every chunk are computed ONCE per document and reused by all of its questions; a method may
# re-compress k chunks per question with the query-aware (TGA) adapter.
#
# Modes (per question):
#   k0         SAC only (no refresh)                      encoder passes/q = N/Q
#   kall       TGA on all chunks (re-compress everything) encoder passes/q = N
#   random{k}  k random chunks                            N/Q + k
#   bm25{k}    top-k chunks by BM25(question, chunk text) N/Q + k
#   attn{k}    top-k chunks by decoder attention mass from the question onto each chunk's
#              SAC anchors (one extra decoder prefill, no extra encoder pass)   N/Q + k
#   oracle{k}  chunk(s) containing a gold answer (upper bound for chunk choice)
#   qball      question-BATCHED compression: every chunk compressed ONCE with ALL of the document's
#              questions appended; each question decodes over all N chunks    N/Q (same as k0)
#   qbret_bm25_{k}  each chunk compressed ONCE with the questions whose BM25 top-k contains it;
#              each question decodes over its own top-k chunks         |union of top-k| / Q  (<= N/Q)
#
#   cd $SAC_HOME/sft && python ../util/longdoc_eval.py --base_run ../experiment/r0_sac \
#       --tga_run ../experiment/r3_tga --n_chunks 8 --out ../experiment/longdoc_o1_n8
import os, sys, json, math, random, re, string, argparse, time, collections
SAC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(SAC_DIR); sys.path.append(os.path.dirname(SAC_DIR)); sys.path.append(os.path.join(SAC_DIR, "sft"))
import torch
from tqdm import tqdm
from model.modeling import get_model

ID_SUBSETS = ["SQuAD", "NewsQA", "TriviaQA-web", "SearchQA", "HotpotQA", "NaturalQuestionsShort"]
OOD_SUBSETS = ["BioASQ", "DROP", "DuoRC.ParaphraseRC", "RACE", "RelationExtraction", "TextbookQA"]
STOP = set("a an the of in on at to for and or is are was were be by with from as that this which who whom what when where why how did does do it its his her their they he she you i".split())


def norm(s):
    s = s.lower(); s = "".join(c for c in s if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split())


def load_cfg(run):
    cfg = json.load(open(os.path.join(run, "output", "config.json")))
    model = f"{os.environ['SAC_ROOT']}/models/Llama-3.2-1B"
    cfg["sft_training_config"]["model_id"] = model
    return cfg


# ----------------------------------------------------------------------------- benchmark
def in_pool(context, pool):
    """dev = passages whose md5 % 10 == 0 (selector design only); test = the other 90%."""
    import hashlib
    h = int(hashlib.md5(context.encode()).hexdigest(), 16) % 10
    return (h == 0) == (pool == "dev")


def build_docs(tok, n_chunks, docs_per_subset, max_q, seed, chunk_size=510, pool="test"):
    data = json.load(open("output/mrqa-workshop_mrqa_test_instruction_dataset.json"))
    by_sub = collections.defaultdict(lambda: collections.defaultdict(list))
    for x in data:
        if in_pool(x["context"], pool): by_sub[x["subset"]][x["context"]].append(x)
    prefix = [tok.bos_token_id] + tok("### Context:\n", add_special_tokens=False)["input_ids"]
    sep = tok("\n\n", add_special_tokens=False)["input_ids"]
    budget = n_chunks * chunk_size
    docs = []
    for sub in ID_SUBSETS + OOD_SUBSETS:
        rng = random.Random(f"{seed}-{sub}-{n_chunks}")
        ctxs = sorted(by_sub[sub]); rng.shuffle(ctxs)
        pos = 0
        for d in range(docs_per_subset):
            ids, passages = list(prefix), []
            while pos < len(ctxs):
                c = ctxs[pos]; pos += 1
                cid = tok(c, add_special_tokens=False)["input_ids"]
                add = (sep if passages else []) + cid
                if len(ids) + len(add) > budget:
                    if len(ids) > budget - chunk_size: pos -= 1; break  # doc already fills N chunks
                    continue  # passage too long for the remaining space: skip it
                start = len(ids) + (len(sep) if passages else 0)
                ids += add; passages.append((c, start, len(ids)))
            if len(ids) <= budget - chunk_size: break  # subset exhausted
            # one question per passage, at most max_q per doc, spread over the doc
            pick = sorted(rng.sample(range(len(passages)), min(max_q, len(passages))))
            qs = []
            for p in pick:
                c, s, e = passages[p]
                x = rng.choice(by_sub[sub][c])
                qs.append({"qid": x["qid"], "question": x["question"], "answers": x["answers"],
                           "gold_chunks": sorted({s // chunk_size, (e - 1) // chunk_size})})
            docs.append({"doc_id": f"{sub}-{d}", "subset": sub, "input_ids": ids, "questions": qs})
    return docs


def build_squad_article_docs(tok, n_chunks, max_q, seed, path, chunk_size=510):
    """Natural long documents: consecutive paragraphs of ONE SQuAD v1.1 dev Wikipedia article fill
    exactly N chunks (non-overlapping windows; every chunk shares the article's topic, unlike the
    composite MRQA-LongDoc). One question per sampled paragraph, at most max_q per document.
    SQuAD dev = MRQA's SQuAD test split; training used SQuAD train (disjoint articles)."""
    arts = json.load(open(path))["data"]
    prefix = [tok.bos_token_id] + tok("### Context:\n", add_special_tokens=False)["input_ids"]
    sep = tok("\n\n", add_special_tokens=False)["input_ids"]
    budget = n_chunks * chunk_size
    docs = []
    for ai, art in enumerate(arts):
        rng = random.Random(f"{seed}-{art['title']}-{n_chunks}")
        paras = art["paragraphs"]; pos = 0; w = 0
        while pos < len(paras):
            ids, passages = list(prefix), []
            while pos < len(paras):
                cid = tok(paras[pos]["context"], add_special_tokens=False)["input_ids"]
                add = (sep if passages else []) + cid
                if len(ids) + len(add) > budget: break
                start = len(ids) + (len(sep) if passages else 0)
                ids += add; passages.append((pos, start, len(ids))); pos += 1
            if len(ids) <= budget - chunk_size:
                break  # article remainder too short to fill N chunks
            if not passages: pos += 1; continue  # a single paragraph longer than the budget
            pick = sorted(rng.sample(range(len(passages)), min(max_q, len(passages))))
            qs = []
            for p in pick:
                pi, s, e = passages[p]
                x = rng.choice(paras[pi]["qas"])
                qs.append({"qid": x["id"], "question": x["question"],
                           "answers": sorted({a["text"] for a in x["answers"]}),
                           "gold_chunks": sorted({s // chunk_size, (e - 1) // chunk_size})})
            docs.append({"doc_id": f"{art['title']}-{w}", "subset": "SQuAD-article", "input_ids": ids, "questions": qs})
            w += 1
    return docs


# ----------------------------------------------------------------------------- model pieces
def encode_chunk(self, input_ids, c, query_ids=None):
    """One iteration of CompressLLM.compress (identical math), returning that chunk's pieces."""
    total_length = input_ids.size(1); chunk_size = self.chunk_size
    start_idx = c * chunk_size; end_idx = min((c + 1) * chunk_size, total_length)
    inputs_embeds = self.model.model.embed_tokens(input_ids[:, start_idx:end_idx])
    bsz, seq_len, emb_size = inputs_embeds.size()
    position_ids = torch.arange(start_idx + 1, end_idx + 1, device=inputs_embeds.device).unsqueeze(0)
    mem_position_ids = self.get_uniform_position_ids(x_1=start_idx + 1, x_n=end_idx + 1, ratio=self.compress_ratio)
    current_mem_size = mem_position_ids.size(1)
    enc = inputs_embeds.clone()
    role_embeds = (self.role_tokens[:current_mem_size, :]).unsqueeze(0).expand(bsz, current_mem_size, emb_size)
    mem_real_idx = mem_position_ids.squeeze(0) - 1 - start_idx
    enc.index_add_(1, mem_real_idx, role_embeds)
    query_len = 0
    if query_ids is not None:
        q = self.model.model.embed_tokens(query_ids); query_len = q.size(1)
        enc = torch.cat([enc, q], dim=1)
        position_ids = torch.cat([position_ids, torch.arange(end_idx + 1, end_idx + 1 + query_len,
                                                             device=enc.device).unsqueeze(0)], dim=1)
    attention_mask = self.build_attention_mask_full_bidirectional(seq_len + query_len).unsqueeze(0).unsqueeze(1).to(enc.device).to(torch.bfloat16)
    out = self.model(position_ids=position_ids, inputs_embeds=enc, output_hidden_states=True, attention_mask=attention_mask)
    kv = tuple((k[:, :, mem_real_idx, :], v[:, :, mem_real_idx, :]) for k, v in out.past_key_values)
    return {"mem_pos": mem_position_ids, "mem_hidden": out.hidden_states[0][:, mem_real_idx], "kv": kv, "end_idx": end_idx}


def assemble(self, pieces):
    ids = torch.cat([p["mem_pos"] for p in pieces], dim=1)
    hid = torch.cat([p["mem_hidden"] for p in pieces], dim=1)
    kv = self.concat_past_key_values_by_layer([p["kv"] for p in pieces])
    mem = sum(p["mem_pos"].size(1) for p in pieces)
    return ids, hid, pieces[-1]["end_idx"], None, kv, mem


@torch.no_grad()
def attn_scores(self, pieces, q_ids):
    """Attention mass from [LM]+question tokens onto each chunk's anchors (summed over layers/heads)."""
    _, _, end_idx, _, kv, _ = assemble(self, pieces)
    emb = self.decoder.model.embed_tokens(q_ids)
    lm = torch.cat([self.special_tokens[1:2].unsqueeze(0), emb], dim=1)
    pos = torch.arange(end_idx, end_idx + lm.size(1), device=lm.device).unsqueeze(0)
    out = self.decoder(position_ids=pos, inputs_embeds=lm, past_key_values=kv, use_cache=True, output_attentions=True)
    sizes = [p["mem_pos"].size(1) for p in pieces]; M = sum(sizes)
    tot = sum(a[0, :, :, :M].float().sum(dim=(0, 1)) for a in out.attentions)  # [M]
    scores, o = [], 0
    for s in sizes: scores.append(tot[o:o + s].sum().item()); o += s
    return scores


def bm25(question, chunk_texts, k1=1.2, b=0.75):
    docs = [norm(t).split() for t in chunk_texts]
    q = [w for w in norm(question).split() if w not in STOP]
    N = len(docs); avg = sum(map(len, docs)) / N
    df = collections.Counter(w for d in docs for w in set(d))
    out = []
    for d in docs:
        tf = collections.Counter(d); s = 0.
        for w in q:
            if tf[w]:
                idf = math.log(1 + (N - df[w] + .5) / (df[w] + .5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avg))
        out.append(s)
    return out


def topk(scores, k):
    return set(sorted(range(len(scores)), key=lambda c: (-scores[c], c))[:k])


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_run", required=True); ap.add_argument("--tga_run", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n_chunks", type=int, default=8)
    ap.add_argument("--docs_per_subset", type=int, default=16); ap.add_argument("--max_q", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--pool", default="test", choices=["test", "dev"])
    ap.add_argument("--modes", default="k0,kall,random1,random2,bm25_1,bm25_2,attn1,attn2,oracle1")
    ap.add_argument("--squad_articles", default="", help="SQuAD v1.1 dev JSON -> natural same-article documents")
    ap.add_argument("--mix_lm", default="base", choices=["base", "tga"],
                    help="[LM] token for mixed SAC/TGA anchors (tga = the adapter trained on mixtures, e.g. coexistence)")
    ap.add_argument("--verify", type=int, default=0, help="check cached path == original compress on this many questions, then exit")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg_b, cfg_t = load_cfg(a.base_run), load_cfg(a.tga_run)
    assert cfg_t["sft_task_config"].get("encoder_query")
    assert a.base_run == a.tga_run or not cfg_b["sft_task_config"].get("encoder_query")  # same run = single mixed adapter

    model = get_model(cfg_b["sft_training_config"]["model_id"], cfg_b["sft_task_config"], 0); model.eval()
    params = dict(model.named_parameters()); ads = {}
    for name, run in [("base", a.base_run), ("tga", a.tga_run)]:
        sd = torch.load(os.path.join(run, "output", "instruction_adapter.pt"), map_location="cpu")
        assert set(sd) <= set(params)
        ads[name] = {k: v.to(params[k].device, params[k].dtype) for k, v in sd.items()}
    cur = [None]
    def set_adapter(name):
        if cur[0] == name: return
        with torch.no_grad():
            for k, v in ads[name].items(): params[k].data.copy_(v)
        cur[0] = name
    tok = model.tokenizer
    model._stop_newline = True  # first-line answers (see longdoc_score.first_line); used by both verify paths
    qtok = lambda q: torch.LongTensor([tok("\n### Question:\n", add_special_tokens=False)["input_ids"] + tok(q, add_special_tokens=False)["input_ids"]
                                       + tok("\n### Answer:\n", add_special_tokens=False)["input_ids"]]).to(0)

    def qbtok(qs):  # several questions -> one encoder query (same template as qtok, questions on separate lines)
        t = tok("\n### Question:\n", add_special_tokens=False)["input_ids"]
        for j, qq in enumerate(qs):
            t += (tok("\n", add_special_tokens=False)["input_ids"] if j else []) + tok(qq, add_special_tokens=False)["input_ids"]
        return torch.LongTensor([t + tok("\n### Answer:\n", add_special_tokens=False)["input_ids"]]).to(0)

    docs_path = os.path.join(a.out, "docs.json")
    if os.path.exists(docs_path): docs = json.load(open(docs_path))
    elif a.squad_articles:
        docs = build_squad_article_docs(tok, a.n_chunks, a.max_q, a.seed, a.squad_articles)
        json.dump(docs, open(docs_path, "w"))
    else:
        docs = build_docs(tok, a.n_chunks, a.docs_per_subset, a.max_q, a.seed, pool=a.pool)
        json.dump(docs, open(docs_path, "w"))
    print(f"{len(docs)} docs, {sum(len(d['questions']) for d in docs)} questions, N={a.n_chunks}")

    def generate(pieces, q_ids, lm_adapter):
        set_adapter(lm_adapter)
        model.compress = lambda inp, p=pieces: assemble(model, p)
        gen = model.lm_inference({"input_ids": None, "lm_targets": q_ids})
        return gen

    if a.verify:
        n_ok = n = 0
        for d in docs:
            ids = torch.LongTensor([d["input_ids"]]).to(0)
            for q in d["questions"][:2]:
                q_ids = qtok(q["question"])
                with torch.no_grad():
                    for ad in ["base", "tga"]:
                        set_adapter(ad)
                        pieces = [encode_chunk(model, ids, c, q_ids if ad == "tga" else None) for c in range(a.n_chunks)]
                        g1 = generate(pieces, q_ids, ad)
                        set_adapter(ad); model.compress = type(model).compress.__get__(model)
                        model.task_config["encoder_query"] = ad == "tga"  # original code path of each run
                        g2 = model.lm_inference({"input_ids": ids, "lm_targets": q_ids, "query_ids": q_ids})
                        model.task_config["encoder_query"] = False
                        n += 1; n_ok += g1 == g2
                if n >= a.verify: break
            if n >= a.verify: break
        print(f"VERIFY cached==original: {n_ok}/{n}")
        json.dump({"ok": n_ok, "n": n}, open(os.path.join(a.out, "verify.json"), "w"))
        sys.exit(0 if n_ok == n else 1)

    modes = a.modes.split(",")
    rows = {m: [] for m in modes}; timing = collections.Counter()
    for d in tqdm(docs):
        ids = torch.LongTensor([d["input_ids"]]).to(0)
        N = model.compute_num_chunks(ids.size(1)); assert N == a.n_chunks, (N, d["doc_id"])
        chunk_texts = [tok.decode(ids[0, c * model.chunk_size:(c + 1) * model.chunk_size]) for c in range(N)]
        with torch.no_grad():
            torch.cuda.synchronize(); t0 = time.time()
            set_adapter("base"); base = [encode_chunk(model, ids, c) for c in range(N)]
            torch.cuda.synchronize(); timing["base_doc"] += time.time() - t0
            qs_all = [q["question"] for q in d["questions"]]
            qb_bm = [bm25(qq, chunk_texts) for qq in qs_all]; qb_cache = {}
            def qb(kk, c):  # chunk c compressed once per document with its routed question set
                if (kk, c) not in qb_cache:
                    S = [qq for qq, sc in zip(qs_all, qb_bm) if kk is None or c in topk(sc, kk)]
                    set_adapter("tga"); qb_cache[(kk, c)] = encode_chunk(model, ids, c, qbtok(S))
                return qb_cache[(kk, c)]
            for qi, q in enumerate(d["questions"]):
                q_ids = qtok(q["question"]); tga_cache = {}
                def tga(c):
                    if c not in tga_cache:
                        set_adapter("tga"); tga_cache[c] = encode_chunk(model, ids, c, q_ids)
                    return tga_cache[c]
                sel_cache = {}
                for m in modes:
                    torch.cuda.synchronize(); t0 = time.time()
                    # ret_<sel>: keep ONLY the selected chunks, query-aware (retrieve-then-compress, rest dropped)
                    # retsac_<sel>: keep ONLY the selected chunks, query-agnostic SAC anchors
                    if m.startswith("qb"):
                        kk = None if m == "qball" else int(re.match(r"qbret_bm25_(\d+)$", m).group(1))
                        R = set(range(N)) if kk is None else topk(qb_bm[qi], kk)
                        enc = (N if kk is None else len(set().union(*[topk(sc, kk) for sc in qb_bm]))) / len(qs_all)
                        gen = generate([qb(kk, c) for c in sorted(R)], q_ids, "tga")
                        torch.cuda.synchronize(); timing[m] += time.time() - t0
                        rows[m].append({"doc_id": d["doc_id"], "subset": d["subset"], "qi": qi, "qid": q["qid"],
                                        "n_docq": len(d["questions"]), "refresh": sorted(R), "gold_chunks": q["gold_chunks"], "enc": enc,
                                        "generate": tok.decode(gen, skip_special_tokens=True), "answers": q["answers"]})
                        continue
                    drop = m.startswith("ret_") or m.startswith("retsac_")
                    sel = m.split("_", 1)[1] if drop else m
                    keep = None  # chunks kept at all (None = every chunk)
                    hyb = re.match(r"hyb(\d+)\+(\d+)$", sel)
                    if hyb:  # refresh BM25 top-k, keep cached SAC anchors for BM25 ranks k+1..k+m, drop the rest
                        k, mm = int(hyb.group(1)), int(hyb.group(2))
                        if "bm25" not in sel_cache: sel_cache["bm25"] = bm25(q["question"], chunk_texts)
                        R = topk(sel_cache["bm25"], k); keep = topk(sel_cache["bm25"], k + mm)
                    elif sel == "k0": R = set()
                    elif sel == "kall": R = set(range(N))
                    elif sel == "allbutgold": R = set(range(N)) - set(q["gold_chunks"])  # diagnostic
                    else:
                        kind, k = re.match(r"(random|oracle|bm25|attn)_?(\d+)$", sel).groups(); k = int(k)
                        if kind == "random": R = set(random.Random(f"{d['doc_id']}-{qi}").sample(range(N), k))
                        elif kind == "oracle": R = set(q["gold_chunks"][:k])
                        elif kind == "bm25":
                            if "bm25" not in sel_cache: sel_cache["bm25"] = bm25(q["question"], chunk_texts)
                            R = topk(sel_cache["bm25"], k)
                        elif kind == "attn":
                            if "attn" not in sel_cache:
                                set_adapter("base"); sel_cache["attn"] = attn_scores(model, base, q_ids)
                            R = topk(sel_cache["attn"], k)
                        else: raise ValueError(m)
                    if drop:
                        pieces = [(base[c] if m.startswith("retsac_") else tga(c)) for c in sorted(R)]
                        gen = generate(pieces, q_ids, "base" if m.startswith("retsac_") else "tga")
                    elif keep is not None:
                        pieces = [tga(c) if c in R else base[c] for c in sorted(keep)]
                        gen = generate(pieces, q_ids, a.mix_lm)
                    else:
                        pieces = [tga(c) if c in R else base[c] for c in range(N)]
                        gen = generate(pieces, q_ids, "tga" if m == "kall" else ("base" if m == "k0" else a.mix_lm))
                    torch.cuda.synchronize(); timing[m] += time.time() - t0
                    rows[m].append({"doc_id": d["doc_id"], "subset": d["subset"], "qi": qi, "qid": q["qid"],
                                    "n_docq": len(d["questions"]), "refresh": sorted(R), "gold_chunks": q["gold_chunks"],
                                    "generate": tok.decode(gen, skip_special_tokens=True), "answers": q["answers"]})
    for m in modes:
        json.dump({"mode": m, "n_chunks": a.n_chunks, "base_run": a.base_run, "tga_run": a.tga_run, "rows": rows[m]},
                  open(os.path.join(a.out, f"{m}.json"), "w"))
    json.dump(dict(timing), open(os.path.join(a.out, "timing.json"), "w"))
    print("DONE", dict(timing))


if __name__ == "__main__":
    main()
