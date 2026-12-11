# Partial query-aware refresh for SAC (pilot E1).
#
# Every 510-token chunk is compressed independently by SAC. Here each chunk is compressed
# either by the query-agnostic SAC adapter (BASE, no question) or by the TGA adapter
# (question appended in the encoder). k = number of chunks refreshed with TGA.
#   k0      : all chunks BASE            -> must reproduce the BASE run's generations
#   kall    : all chunks TGA (TGA LM tok) -> must reproduce the TGA run's generations
#   oracle1 : refresh the chunk containing a gold answer (upper bound for chunk choice)
#   overlap1/overlap2 : refresh the k chunks with most question-word overlap (realistic)
#   random1 : refresh one random chunk (control)
# Only multi-chunk examples are evaluated (single-chunk ones have no partial setting).
#
#   cd $SAC_HOME/sft && python ../util/refresh_eval.py --base_run ../experiment/r0_sac \
#       --tga_run ../experiment/r3_tga --mode k0 --out ../experiment/refresh_o1
import os, sys, json, math, random, re, string, argparse
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from path_config import BASE_PATH
sys.path.append(BASE_PATH)
SAC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(SAC_DIR, "sft"))  # instruction_* modules; run with cwd=sft (relative data paths)
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from instruction_prepare_data import get_examples
from instruction_dataloader import get_dataset
from model.modeling import get_model

MODES = ["k0", "kall", "oracle1", "overlap1", "overlap2", "random1"]
STOP = set("a an the of in on at to for and or is are was were be by with from as that this which who whom what when where why how did does do it its his her their they he she you i".split())


def norm(s):
    s = s.lower(); s = "".join(c for c in s if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split())


def load_cfg(run):
    cfg = json.load(open(os.path.join(run, "output", "config.json")))
    root = os.environ["SAC_ROOT"]  # configs copied between machines carry the other home dir
    model = f"{root}/models/Llama-3.2-1B"
    for k in ["sft_training_config", "pretrain_training_config"]:
        cfg[k]["model_id"] = model
    cfg["data_config"]["model_id"] = model
    cfg["data_config"]["dataset_repo"] = f"{root}/data/SlimPajama-6B"
    cfg["data_config"]["instruction_dataset_repo"] = f"{root}/data/mrqa-workshop_mrqa"
    return cfg


def compress_mixed(self, inputs, refresh, set_adapter, lm_adapter):
    """Copy of CompressLLM.compress; the only change is the per-chunk adapter/query switch."""
    bsz, total_length = inputs['input_ids'].size()
    num_chunks = self.compute_num_chunks(total_length)
    chunk_size = self.chunk_size
    end_idx = 0; encoder_mem_size = 0
    compress_token = None; compress_token_ids = None
    all_trimmed_past_key_values = []
    for chunk_idx in range(num_chunks):
        use_tga = chunk_idx in refresh
        set_adapter("tga" if use_tga else "base")
        start_idx = chunk_idx * chunk_size
        end_idx = min((chunk_idx + 1) * chunk_size, total_length)
        chunk_input_ids = inputs['input_ids'][:, start_idx:end_idx]
        inputs_embeds = self.model.model.embed_tokens(chunk_input_ids)
        bsz, seq_len, emb_size = inputs_embeds.size()
        position_ids = torch.arange(start_idx + 1, end_idx + 1, device=inputs_embeds.device).unsqueeze(0)
        mem_position_ids = self.get_uniform_position_ids(x_1=start_idx + 1, x_n=end_idx + 1, ratio=self.compress_ratio)
        current_mem_size = mem_position_ids.size(1)
        encoder_mem_size += current_mem_size
        encode_inputs_embeds = inputs_embeds.clone()
        role_embeds = (self.role_tokens[:current_mem_size, :]).unsqueeze(0).expand(bsz, current_mem_size, emb_size)
        mem_real_idx = mem_position_ids.squeeze(0) - 1 - start_idx
        encode_inputs_embeds.index_add_(1, mem_real_idx, role_embeds)
        query_len = 0
        if use_tga:
            query_embeds = self.model.model.embed_tokens(inputs["query_ids"])
            query_len = query_embeds.size(1)
            encode_inputs_embeds = torch.cat([encode_inputs_embeds, query_embeds], dim=1)
            query_position_ids = torch.arange(end_idx + 1, end_idx + 1 + query_len, device=inputs_embeds.device).unsqueeze(0)
            position_ids = torch.cat([position_ids, query_position_ids], dim=1)
        attention_mask = self.build_attention_mask_full_bidirectional(seq_len + query_len).unsqueeze(0).unsqueeze(1).to(inputs_embeds.device).to(torch.bfloat16)
        compress_token_ids = mem_position_ids if compress_token_ids is None else torch.cat((compress_token_ids, mem_position_ids), dim=1)
        assert self.task_config["use_pe"]
        outputs = self.model(position_ids=position_ids, inputs_embeds=encode_inputs_embeds,
                             output_hidden_states=True, attention_mask=attention_mask)
        mem_hidden = outputs.hidden_states[0][:, mem_real_idx]
        compress_token = mem_hidden if compress_token is None else torch.cat((compress_token, mem_hidden), dim=1)
        all_trimmed_past_key_values.append(tuple(
            (k[:, :, mem_real_idx, :], v[:, :, mem_real_idx, :]) for k, v in outputs.past_key_values))
    encoder_past_key_values = self.concat_past_key_values_by_layer(all_trimmed_past_key_values)
    # the decoder-side [LM] token (special_tokens) comes from the adapter chosen for decoding
    set_adapter(lm_adapter)
    return compress_token_ids, compress_token, end_idx, None, encoder_past_key_values, encoder_mem_size


def choose(mode, n, chunk_texts, question, answers, i):
    if mode == "k0": return set(), None
    if mode == "kall": return set(range(n)), None
    k = int(mode[-1])
    qw = {w for w in norm(question).split() if w not in STOP and len(w) > 2}
    ov = [len(qw & set(norm(t).split())) for t in chunk_texts]
    by_overlap = sorted(range(n), key=lambda c: (-ov[c], c))
    if mode.startswith("overlap"): return set(by_overlap[:k]), None
    if mode.startswith("random"):
        return set(random.Random(1000 + i).sample(range(n), k)), None
    if mode.startswith("oracle"):
        na = [norm(a) for a in answers if norm(a)]
        hit = [c for c in range(n) if any(a in norm(chunk_texts[c]) for a in na)]
        if hit: return set(hit[:k]), True
        return set(by_overlap[:k]), False  # answer not found verbatim in any chunk
    raise ValueError(mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_run", required=True); ap.add_argument("--tga_run", required=True)
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--out", required=True); ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--lm_token", default=None, choices=["base", "tga"],
                    help="adapter whose [LM] token the decoder uses; default tga for kall else base")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    lm_adapter = a.lm_token or ("tga" if a.mode == "kall" else "base")
    os.makedirs(a.out, exist_ok=True)
    out_path = os.path.join(a.out, f"{a.mode}_lm{lm_adapter}.json")
    if os.path.exists(out_path) and not a.limit:
        print("[skip] exists", out_path); return

    cfg_b, cfg_t = load_cfg(a.base_run), load_cfg(a.tga_run)
    assert cfg_t["sft_task_config"].get("encoder_query") and not cfg_b["sft_task_config"].get("encoder_query")
    for key in ["chunk_size", "mem_size", "compress_ratio", "use_pe"]:
        assert cfg_b["sft_task_config"][key] == cfg_t["sft_task_config"][key], key

    _, eval_examples = get_examples(**cfg_b["data_config"])
    eval_examples = eval_examples[::a.stride]
    gold_name = cfg_b["data_config"]["instruction_dataset_repo"].split('/')[-1]
    golds = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sft", "output",
                                        f"{gold_name}_test_instruction_dataset.json")))[::a.stride]
    assert len(golds) == len(eval_examples)

    model = get_model(cfg_b["sft_training_config"]["model_id"], cfg_b["sft_task_config"], 0)
    model.eval()
    params = dict(model.named_parameters())
    ads = {}
    for name, run in [("base", a.base_run), ("tga", a.tga_run)]:
        sd = torch.load(os.path.join(run, "output", "instruction_adapter.pt"), map_location="cpu")
        assert set(sd) <= set(params), set(sd) - set(params)
        ads[name] = {k: v.to(params[k].device, params[k].dtype) for k, v in sd.items()}
    assert set(ads["base"]) == set(ads["tga"])
    cur = [None]
    def set_adapter(name):
        if cur[0] == name: return
        with torch.no_grad():
            for k, v in ads[name].items(): params[k].data.copy_(v)
        cur[0] = name

    tok = model.tokenizer
    dataset = get_dataset("Compress", eval_examples, batch_size=1, add_query_ids=True)
    rows = []
    with torch.no_grad():
        for i, inputs in enumerate(tqdm(DataLoader(dataset, batch_size=None), total=len(eval_examples))):
            if a.limit and len(rows) >= a.limit: break
            ids = inputs["input_ids"]
            n = model.compute_num_chunks(ids.size(1))
            if n < 2: continue
            g = golds[i]
            answers = eval(g["answers"]) if isinstance(g["answers"], str) else g["answers"]
            chunk_texts = [tok.decode(ids[0, c * model.chunk_size:(c + 1) * model.chunk_size]) for c in range(n)]
            refresh, oracle_found = choose(a.mode, n, chunk_texts, g["question"], answers, i)
            inputs = {k: (v.to(0) if v is not None else None) for k, v in inputs.items()}
            model.compress = (lambda inp, r=refresh: compress_mixed(model, inp, r, set_adapter, lm_adapter))
            gen = model.lm_inference(inputs)
            rows.append({"i": i, "subset": g["subset"], "qid": g["qid"], "n_chunks": n,
                         "refresh": sorted(refresh), "oracle_found": oracle_found,
                         "gen_ids": gen, "generate": tok.decode(gen, skip_special_tokens=True),
                         "answers": answers})
    if a.limit: out_path = out_path.replace(".json", f"_limit{a.limit}.json")
    json.dump({"base_run": a.base_run, "tga_run": a.tga_run, "mode": a.mode, "lm_token": lm_adapter,
               "stride": a.stride, "rows": rows}, open(out_path, "w"))
    print(f"wrote {out_path} ({len(rows)} multi-chunk examples)")


if __name__ == "__main__":
    main()
