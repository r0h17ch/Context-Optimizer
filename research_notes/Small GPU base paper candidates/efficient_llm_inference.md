# Efficient LLM Inference: Base-Paper Candidates for a 16 GB GPU (RTX 2000 Ada x2, no API budget)

Scope: KV-cache eviction/compression/quantization, prompt/context compression, speculative decoding, long-context methods; 2024-2026 top-venue papers. Research done 2026-11-24 with ~15 web queries; anything not confirmed in this session is put under Gaps rather than stated as fact.

## Q1. Which training-free / light-training methods are reproducible at 1-3B on 16 GB, and which have known failure modes a student could fix? (Shortlist)

### Takeaway
The most practical bases are training-free KV-eviction methods that sit in NVIDIA's `kvpress` library (SnapKV/Ada-KV/Expected Attention/KVzip/HeadKV-style scorers), because one HF-transformers harness runs them all on Llama-3.2-1B/3B or Qwen2.5-1.5B/3B inside 16 GB. KVzip (NeurIPS 2025 oral) is the strongest single base paper for this user, since it is query-agnostic and reusable, which is the same gap the user found with SAC. Speculative decoding (EAGLE-3) and DuoAttention need multi-GPU training at their native scale, so they fit poorly.

### Cited Findings

**Candidate 1: KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction (NeurIPS 2025, Oral)**
- Venue/acceptance: NeurIPS 2025 Oral; SNU + NAVER AI Lab — [NeurIPS proceedings](https://papers.nips.cc/paper_files/paper/2025/hash/f4eaa4b8f2d08edb3f0af990d56134ea-Abstract-Conference.html), [NeurIPS oral page](https://nips.cc/virtual/2025/oral/118742), [arXiv 2505.23416](https://arxiv.org/abs/2505.23416)
- Code: [github.com/snu-mllab/KVzip](https://github.com/snu-mllab/KVzip). It looks maintained: a "Fast KVzip" release in Jan 2026 removed compression overhead. Supports LLaMA3, Qwen2.5/3, Gemma3. It is also in NVIDIA kvpress as `KVzipPress` — [KVzip repo](https://github.com/snu-mllab/KVzip), [kvpress PyPI](https://pypi.org/project/kvpress/)
- Method: the LLM rebuilds the original context from its cached KV pairs, and the pairs that matter least to that rebuild are evicted. Because no query is needed, the compressed cache can be reused across queries. The paper reports 3-4x smaller KV and about 2x lower FlashAttention decoding latency, with little loss on QA, retrieval, reasoning and code tasks — [NeurIPS abstract](https://papers.nips.cc/paper_files/paper/2025/hash/f4eaa4b8f2d08edb3f0af990d56134ea-Abstract-Conference.html)
- Known cost and limitation: it needs multiple forward passes, so it is "near-lossless at the cost of multiple forward passes". A cheaper context-independent, head-level mode exists, but its compression ratio is lower (ratio 0.6 recommended) — [kvpress PyPI](https://pypi.org/project/kvpress/), [KVzip repo](https://github.com/snu-mllab/KVzip)
- Training-free. Qwen2.5-1.5B/3B and Llama-3.x-3B are supported model families, so 16 GB should be enough for contexts up to about 16-32K (inference).

**Candidate 2: Expected Attention + NVIDIA kvpress (arXiv Oct 2025; the library is the real asset)**
- Expected Attention is training-free. It estimates how future queries will attend to cached tokens and prunes up to 60% of the KV cache while keeping quality. kvpress wraps more than 20 methods through HF forward hooks, has a public HF leaderboard, and has experimental decoding-time compression (`DecodingPress`). The authors state that kvpress "is not an optimized engine for deployment" — [arXiv 2510.00636](https://arxiv.org/html/2510.00636), [github.com/NVIDIA/kvpress](https://github.com/NVIDIA/kvpress), [PyPI](https://pypi.org/project/kvpress/)
- Third-party use at small scale: an IIT Delhi 2026 preprint ran Expected Attention with FINCH and AdaKV through kvpress on LLaMA-3.2-3B, Qwen-2.5-3B and models up to 14B. So the stack demonstrably works on 3B models — [arXiv 2603.01426](https://arxiv.org/html/2603.01426v1)
- Venue: I found only arXiv. Treat it as a library or baseline, not as a top-venue base paper.

**Candidate 3: Ada-KV (head-wise adaptive budget allocation; plug-in for SnapKV/PyramidKV)**
- Ada-KV moves cache budget from heads with concentrated attention to heads with spread-out attention, giving Ada-SnapKV and Ada-Pyramid. It was evaluated on 13 RULER and 16 LongBench datasets in both question-aware and question-agnostic settings. The latest arXiv revision is v5 (Oct 2025) — [arXiv 2407.11550](https://arxiv.org/abs/2407.11550v5)
- Training-free. It is also in kvpress (the AdaKV pruning strategy was used in the 2603.01426 study) — [arXiv 2603.01426](https://arxiv.org/html/2603.01426v1)
- Venue: not confirmed in this session (see Gaps).

**Candidate 4: HeadKV, "Not All Heads Matter" (ICLR 2025)**
- HeadKV gives each attention head its own KV budget, scored on both retrieval and contextual reasoning ability (the HeadKV-R2 variant). It reports keeping 1.5% of the KV cache while reaching 97% of full-cache performance on contextual QA, with the largest gains at KV sizes 64 and 128. It was tested only on Llama-3-8B-Instruct and Mistral-7B-Instruct, using LongBench and LooGLE. Code: [github.com/FYYFU/HeadKV](https://github.com/FYYFU/HeadKV) — [ICLR 2025 proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f649556471416b35e60ae0de7c1e3619-Abstract-Conference.html), [arXiv 2410.19258](https://arxiv.org/abs/2410.19258v3)
- Light offline profiling (head-importance scores from constructed questions), then training-free. The paper has no 1-3B experiments, so rerunning it at 1-3B is itself a small contribution.

**Candidate 5: R-KV, Redundancy-aware KV Cache Compression for Reasoning Models (NeurIPS 2025)**
- R-KV compresses the cache during decoding for long chain-of-thought outputs. It scores tokens on importance plus key-vector redundancy. The authors note that attention-only importance fails because "repetitive sections generate high attention signals for themselves". It is training-free and model-agnostic, evaluated on math reasoning. Code: github.com/Zefan-Cai/R-KV — [NeurIPS 2025 poster](https://neurips.cc/virtual/2025/poster/120110), [arXiv 2505.24133](https://arxiv.org/abs/2505.24133)
- Reported numbers differ between versions. arXiv v2/v3 say 105% of full-KV performance at 16% KV, 90% memory saving and 6.6x throughput. The NeurIPS abstract says 105% at 38% KV, 50% memory saving and 2x speedup. Cite the camera-ready only — [arXiv v4](https://arxiv.org/html/2505.24133v4), [NeurIPS poster](https://neurips.cc/virtual/2025/poster/120110)
- 16 GB fit: distilled reasoning models (e.g. R1-Distill-Qwen-1.5B) fit, but math benchmarks with 8-14x longer generations make evaluation slow (generation-bound).

**Candidate 6: DuoAttention (ICLR 2025), included for completeness but a weaker fit**
- DuoAttention keeps a full KV cache for "retrieval heads" and only sinks plus recent tokens for "streaming heads". It reports up to 2.55x memory reduction (MHA) and 1.67x (GQA), and up to 2.18x/1.50x decoding speedup. Code: github.com/mit-han-lab/duo-attention — [ICLR 2025 proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5c1ddd2e59df46fd2aa85c833b1b36ed-Abstract-Conference.html), [arXiv](https://arxiv.org/abs/2410.10819)
- It needs light training (gate values only), but the paper reports "several hours on an 8 GPU node" for its models. At 1-3B this is probably feasible on one 16 GB card, but that is not verified — [arXiv](https://arxiv.org/html/2410.10819v1)

**Candidate 7: KIVI (ICML 2024), the quantization base**
- KIVI quantizes keys per channel and values per token, tuning-free, to 2 bits with "little to no accuracy drop" on Llama-2-7B — [arXiv 2402.02750](https://arxiv.org/html/2402.02750v2)
- Known failure mode: 2-bit KIVI degrades reasoning LLMs heavily, by -15.23 avg on Qwen3-8B and -10.15 on LLaMA3-8B, while 4-bit holds (Kitty, arXiv Nov 2025). MixKVQ (arXiv Dec 2025) blames quantization error accumulating over long chain-of-thought — [Kitty](https://arxiv.org/pdf/2511.18643), [MixKVQ](https://arxiv.org/pdf/2512.19206v1)
- This sub-area is already being "fixed" by several 2025 preprints (Kitty, MixKVQ), so it is crowded.

**Candidate 8: SnapKV / PyramidKV via KVCache-Factory (baselines rather than base papers)**
- KVCache-Factory is a unified playground for eviction, merging and quantization, with LongBench and NIAH scripts. The PyramidKV README says "Llama-3-8B-Instruct for now", and its example budget differs from the paper's (64 vs 128/2048) — [PyramidKV repo](https://github.com/Zefan-Cai/PyramidKV), [KVCache-Factory docs](https://docsearch.algolia.com/mcp/docs/repo/zefan-cai/kvcache-factory)
- Independent LongBench tables (ChunkKV appendix) show SnapKV and PyramidKV close and task-dependent. PyramidKV's advantage does not hold at every setting in third-party runs — [ChunkKV](https://arxiv.org/pdf/2502.00299)

**Speculative decoding (EAGLE-3), not recommended**
- NVIDIA's EAGLE recipe targets Llama-3.1-8B on 8x A100-80GB (about 2 h per epoch over 200k samples). Its Llama-3.2-1B "quick test" is only a 1k-sample smoke test on one A100-80GB. Training data should be regenerated by the target model — [NVIDIA NeMo EAGLE guide](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/eagle-speculative-decoding)

### Inferences
- Ranking for this user (feasibility x novelty headroom x fit with the SAC experience):
  1. **KVzip**: query-agnostic and reusable is exactly the SAC gap (query-aware vs reusable). It is a NeurIPS oral with maintained code and is runnable on 1-3B.
  2. **The kvpress ecosystem with Ada-KV/HeadKV-style head allocation**: cheapest to experiment in.
  3. **R-KV**: hot topic, but generation-heavy evaluation.
  4. **Multi-instruction / "pitfalls" line** (see Q2): clean failure mode with a cheap benchmark (IFEval).
  5. DuoAttention, KIVI and EAGLE-3 come last for this hardware or novelty budget.
- Feasibility at <=3B is high for every training-free eviction method. The memory bottleneck is the attention-score pass in prefill: SnapKV-style scorers need eager or partial attention over the observation window, not FlashAttention, so contexts much over 32K on a 3B model may OOM on 16 GB. This is from general knowledge and should be checked empirically.
- Clean improvement ideas:
  - **(KVzip)** A cheaper reconstruction objective, e.g. reconstruct only a sampled subset of chunks, or use a 0.5B proxy model to score KV for a 3B target. Measure the accuracy vs prefill-overhead Pareto against Fast KVzip.
  - **(KVzip)** Make the context-independent head mode adaptive (Ada-KV-style budgets on top of KVzip scores).
  - **(Ada-KV/HeadKV)** Hybrid allocation that guards answer-critical tokens against "global eviction across all heads", the failure the 2026 IIT Delhi paper measures with its Global Eviction Ratio. For example, guarantee at least one head keeps each token span.
  - **(R-KV)** Port redundancy scoring to query-agnostic prefill compression for multi-turn reuse.

### Gaps
- SnapKV's venue (believed NeurIPS 2024), Quest (believed ICML 2024), StreamingLLM (ICLR 2024), LLMLingua-2 (believed ACL 2024 Findings) and Ada-KV's final venue were not confirmed in this session. Check them on the proceedings pages before writing them down.
- I did not open GitHub issue trackers. Reproduction-problem reports for KVzip, kvpress, KVCache-Factory and HeadKV are unverified. The searches found no issue threads.
- OpenReview reviews for KVzip, HeadKV and DuoAttention were not retrieved.
- Actual VRAM use at 1-3B with 32K context was not measured in any source found.
- The EAGLE-3 NeurIPS 2025 paper and its training cost were not located directly.

## Q2. What open problems are repeatedly flagged (query-agnostic vs query-aware, multi-turn reuse, evaluation flaws)?

### Takeaway
Three gaps come up again and again: (a) query-aware eviction (SnapKV family) breaks when the cache is reused for new queries or multi-turn sessions; (b) average-accuracy benchmarks hide failures in instruction following, system-prompt protection, hallucination at high compression, and reasoning models; (c) efficiency claims are often length-controlled and disappear under realistic serving (batching, PagedAttention). These are documented in 2025-2026 papers at ICLR, ACL and MLSys.

### Cited Findings
- **Multi-turn and shared context (SCBench, ICLR 2025, Microsoft)**: methods with sub-O(n) memory, i.e. most eviction methods, "suffer in multi-turn scenarios". Sparse encoding with O(n) memory is robust, and dynamic sparsity beats static patterns. The paper also shows attention distribution shift in long generation. It covers 12 tasks in multi-turn and multi-request modes. Dataset: HF microsoft/SCBench — [arXiv 2412.10319](https://arxiv.org/abs/2412.10319), [ICLR poster](https://iclr.cc/virtual/2025/poster/28803)
- **Query-agnostic as an explicit research direction**: KVzip's title and framing target this gap — [NeurIPS 2025](https://nips.cc/virtual/2025/oral/118742). Ada-KV reports both question-aware and question-agnostic settings — [arXiv 2407.11550](https://arxiv.org/abs/2407.11550v5). The EPFL "Cmprsr" prompt compressor deliberately targets question-agnostic compression because query-aware compression "prevents compression re-usage for the new queries" — [arXiv 2511.12281](https://arxiv.org/pdf/2511.12281v2)
- **Instruction-following and safety failures (ACL 2026 main, "The Pitfalls of KV Cache Compression")**: StreamingLLM, SnapKV, TOVA, H2O and K-Norm were tested on IFEval with Llama3.1-8B and Qwen2.5-14B. Some instructions get "completely ignored" under compression, and system-prompt leakage increases. The causes are the method, instruction order and KV eviction bias. The authors propose simple eviction-policy changes — [ACL Anthology 2026.acl-long.1926](https://aclanthology.org/2026.acl-long.1926/)
- **Representation-level failures (arXiv Mar 2026, IIT Delhi)**: moderate compression damages internal representations while accuracy holds. There is a hallucination "safety cliff" near 90% compression that tracks the Global Eviction Ratio. "Rigidity" means too much head consensus blocks re-routing. Question-aware pruning hurts coreference and abstention (LLaMA abstention F1 75.63 to 60.90; Qwen 78.89 to 52.00). The models were 3B-14B. The paper proposes no fix — [arXiv 2603.01426](https://arxiv.org/html/2603.01426v1)
- **Systems-level evaluation flaws (MLSys 2025, "Rethinking KV Cache Compression Techniques for LLM Serving")**: gains are poor at some batch sizes and prompt lengths and shrink further with FlashAttention and PagedAttention. Efficiency evaluations are often length-controlled, which hides end-to-end latency. Per-sample analysis shows accuracy failures on summarization and QA — [arXiv 2503.24000](https://arxiv.org/abs/2503.24000v1)
- **Reasoning models**: attention-importance eviction fails on long chain-of-thought because of self-attending repetition — [R-KV](https://arxiv.org/html/2505.24133v4). 2-bit KV quantization fails on reasoning — [Kitty](https://arxiv.org/pdf/2511.18643), [MixKVQ](https://arxiv.org/pdf/2512.19206v1)

### Inferences
- The best open problem for this user is query-agnostic compression that survives multi-turn / multi-query reuse without KVzip's reconstruction overhead. It links to the SAC finding (query-aware vs reusable), so the thesis keeps one story across the pivot.
- The "Pitfalls" (ACL 2026) and "Physics" (2026) papers leave fixes partial (simple policy tweaks) or absent. A principled fix, such as protecting instruction or system-prompt spans or a GER-aware eviction constraint, evaluated at 1-3B on IFEval, SCBench and RULER, is a credible ACL/EMNLP-shaped paper. Note that ACL 2026 already published the diagnosis, so the contribution must be the method plus broader evaluation.

### Gaps
- I did not check whether any 2026 paper already proposes a GER-aware or instruction-protecting eviction method beyond the Pitfalls paper's tweaks. A targeted arXiv search is needed before committing.

## Q3. Which options give a clean, measurable improvement story on cheap benchmarks (LongBench, RULER, NIAH, MRQA)?

### Takeaway
KV-eviction work with kvpress gives the cleanest story. Pick fixed KV budgets (e.g. 10-50% or 64-2048 tokens), plot accuracy-vs-budget curves on LongBench, RULER (4K-32K) and NIAH at 1-3B, and add SCBench multi-turn or IFEval as the new axis where the improvement shows. Prompt and soft-context compression (closest to SAC) can reuse the user's existing MRQA pipeline.

### Cited Findings
- kvpress ships a CLI that runs presses on several long-context datasets and has an HF leaderboard, so baselines are cheap to reproduce — [github.com/NVIDIA/kvpress](https://github.com/NVIDIA/kvpress)
- Ada-KV already reports RULER (13 sets) and LongBench (16 sets) in both question-aware and agnostic modes. That provides a ready protocol — [arXiv 2407.11550](https://arxiv.org/abs/2407.11550v5)
- HeadKV's gains are concentrated at very low budgets (KV size 64/128), which is where small differences are easiest to show — [arXiv 2410.19258](https://arxiv.org/abs/2410.19258v3)
- SCBench is on HF (microsoft/SCBench). It is the standard reviewers will now ask for to support multi-turn claims — [arXiv 2412.10319](https://arxiv.org/abs/2412.10319)
- IFEval-based multi-instruction evaluation is cheap (short prompts) and recently accepted at ACL 2026 as a KV-compression testbed — [ACL 2026](https://aclanthology.org/2026.acl-long.1926/)
- **Closely related to SAC (complementary bases, not re-reviewing SAC)**:
  - Deng et al., ACL 2025 main: a comprehensive study of gist-token compression. It finds the bottleneck sits in the gist representations and uses an autoencoding-style reconstruction decoder. This is a strong analysis base for the soft-compression line — [ACL Anthology 2025.acl-long.241](https://aclanthology.org/2025.acl-long.241), [arXiv 2412.17483](https://arxiv.org/abs/2412.17483)
  - Related soft-compression lines: Activation Beacon (chunk-interleaved beacon tokens, up to about 26x), ICAE (about 4x), 500xCompressor, UniGist, and a Nov 2025 sentence-anchored gist preprint — [arXiv 2511.08128](https://arxiv.org/html/2511.08128v1), [arXiv 2602.03784](https://arxiv.org/pdf/2602.03784), [UniGist](https://arxiv.org/html/2509.15763v1)
  - Hard prompt compression: LLMLingua-2 (BERT-level token classifier distilled from GPT-4, task-agnostic) — [arXiv 2403.12968](https://arxiv.org/abs/2403.12968). EPFL Cmprsr (small LLM, SFT+RL, abstractive, question-agnostic) benchmarks against it — [arXiv 2511.12281](https://arxiv.org/pdf/2511.12281v2)

### Inferences
- A cheap evaluation budget at 1-3B: LongBench (about 4.7K samples, contexts mostly under 32K), RULER at 4K/8K/16K, NIAH and IFEval are all inference-only. On one RTX 2000 Ada, each (method, budget) point probably takes a few GPU-hours. This is an estimate, not a sourced figure. Two machines allow parallel sweeps.
- KVzip is the bridge from SAC. Both produce a reusable, query-independent compressed context: SAC as soft anchors that require training, KVzip as an evicted KV cache that is training-free. A paper comparing or combining them on MRQA plus SCBench multi-turn tells a coherent story. It also lets the user reuse the MRQA harness and the Llama-3.2-1B setup.

### Gaps
- LongBench, RULER and SCBench runtimes on this specific GPU were not found in any source.

## Q4. How crowded is each sub-area, and how hard is novelty past reviewers?

### Takeaway
KV eviction is extremely crowded. Dozens of SnapKV/PyramidKV variants exist (Ada-KV, HeadKV, ChunkKV, DynamicKV, CAKE, Expected Attention, KVzip, R-KV, and more), and small "better scoring" tweaks are now routinely rejected as incremental. Novelty is more defensible in the evaluation-driven niches: multi-turn reuse, instruction or system-prompt robustness, and reasoning models, especially when paired with a principled fix.

### Cited Findings
- Volume signals: kvpress wraps more than 20 compression methods — [kvpress](https://github.com/NVIDIA/kvpress). KVCache-Factory bundles eviction, merging and quantization families — [KVCache-Factory docs](https://docsearch.algolia.com/mcp/docs/repo/zefan-cai/kvcache-factory). Recent variants in this search alone: ChunkKV — [arXiv 2502.00299](https://arxiv.org/pdf/2502.00299); DynamicKV — [arXiv 2412.14838](https://arxiv.org/pdf/2412.14838); Ada-KV, HeadKV, R-KV, KVzip, Expected Attention (cited above). A 2026 survey organizes the field into five principal directions — [arXiv 2603.20397](https://arxiv.org/html/2603.20397v1)
- The same group (Zefan Cai et al.) authored PyramidKV, HeadKV (co-author), R-KV and KVCache-Factory. Well-resourced labs iterate quickly in this space — [HeadKV](https://arxiv.org/abs/2410.19258v3), [R-KV](https://neurips.cc/virtual/2025/poster/120110), [PyramidKV repo](https://github.com/Zefan-Cai/PyramidKV)
- KV quantization fixes for reasoning already have at least two late-2025 preprints (Kitty, MixKVQ) — [Kitty](https://arxiv.org/pdf/2511.18643), [MixKVQ](https://arxiv.org/pdf/2512.19206v1)
- Critiques that reviewers now cite include the MLSys 2025 systems critique, SCBench and ACL 2026 Pitfalls. A new method that ignores multi-turn, latency or instruction-following effects is open to these attacks — [MLSys 2503.24000](https://arxiv.org/abs/2503.24000v1), [SCBench](https://arxiv.org/abs/2412.10319), [Pitfalls](https://aclanthology.org/2026.acl-long.1926/)

### Inferences (blunt)
- **Generic KV eviction scoring tweak**: very crowded. Low chance at A/A* for an undergraduate, Findings or workshop at best, unless the gain is large and holds across 3+ model families.
- **Query-agnostic / reusable compression (KVzip line)**: moderately crowded but newer (2025). It ties to the user's SAC finding. Medium novelty risk. It is the best bet for EMNLP/ACL main or Findings.
- **Robustness fixes (instruction or system-prompt protection, GER-aware eviction)**: low-to-moderate crowding because the diagnoses are from 2026. A method plus evaluation paper is feasible at 1-3B. The risk is reviewers asking for 7-8B results; run 8B inference-only with a 4-bit or smaller context to answer that.
- **Reasoning-model KV (R-KV line)**: hot and crowding fast. Generation-heavy evaluation is slow on 16 GB.
- **KV quantization (KIVI line)** and **speculative decoding (EAGLE-3)**: crowded, and/or training needs exceed the hardware. Not recommended.
- Small-scale caveat: reviewers at ICLR/NeurIPS often discount 1-3B-only results. ACL/EMNLP accept small-model studies more readily when the evaluation is thorough, so target ACL/EMNLP or Findings.

### Gaps
- No exact count of 2025-2026 KV-eviction papers was found. The crowding judgement rests on library sizes and the variants surfaced in searches.
- OpenReview reviews (e.g. "incremental" criticisms) were not retrieved to support the reviewer-risk claims directly.
