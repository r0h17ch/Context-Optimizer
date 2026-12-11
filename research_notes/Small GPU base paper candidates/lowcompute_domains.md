# Low-compute ML domains outside LLMs/vision: base-paper candidates for a 16 GB single-GPU student (time series, GNNs, RecSys, tabular DL, small-encoder retrieval)

Scope note: 16 web searches/fetches, Nov 2026. Claims marked "(unverified)" or listed under Gaps came from my own background knowledge and were NOT confirmed by a source in this session. Compute estimates are my inferences unless cited.

## Q1. Which areas have the best ratio of (cheap compute, standardized benchmarks, open problems) for a student?

### Takeaway
Tabular DL (TabM / TabArena), GNN "strong-baseline" work (tunedGNN / GNN+), and sequential recommendation (SASRec family) give the best ratio. All three use small models, have public benchmarks with code, and have a live debate about whether reported gains survive fair tuning. Supervised long-horizon time-series forecasting is the cheapest of all, but it is the most crowded area and the most saturated with "evaluation is broken" papers, so novelty risk is highest there. Retrieval with small encoders is feasible, but I found less evidence of a clean, reproducible 2024-2026 top-venue base paper.

### Cited Findings

**Candidate 1: TabM (tabular DL). Best overall fit.**
- TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling. Gorishniy, Kotelnikov, Babenko, ICLR 2025. arXiv 2410.24210. Official code at github.com/yandex-research/tabm, with tuning and evaluation scripts and TOML configs — [arXiv](https://arxiv.org/abs/2410.24210); [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html)
- Method: an MLP with BatchEnsemble-style members that are trained together and mostly share weights, so one model produces several predictions per object. The authors credit the gain to less overfitting and better optimization dynamics — [arXiv](https://arxiv.org/abs/2410.24210)
- Independent check: TabArena (NeurIPS 2025 D&B) is a "living" benchmark with 51 curated datasets (from about 1,053 candidates) and a public leaderboard at tabarena.ai. In its v0.1 Elo table, RealMLP (tuned + ensembled) scores about 1569, TabM (T+E) about 1552 and LightGBM (T+E) about 1532. TabICL (default) scores about 1388 and TabM (default) about 1348 — [TabArena arXiv](https://arxiv.org/abs/2506.16791v2); [NeurIPS poster](https://nips.cc/virtual/2025/poster/121499)
- TabArena reports that the best results generally come from post-hoc ensembling of tuned configurations, and that foundation models do best on smaller datasets. TabPFNv2 was evaluated only on a subset, because it is limited to 10k training samples, 500 features and 10 classes — [TabArena](https://arxiv.org/html/2506.16791v4)
- Compute (inference): TabM is an MLP, and TabArena's datasets are small to medium, so one run takes minutes on a 16 GB GPU. Hyperparameter tuning across 51 datasets is the main cost, at roughly days of GPU time. Treat this as an estimate.
- Improvement ideas:
  - (a) Study TabM under temporal or distribution shift. Background, unverified: Yandex's TabReD benchmark (ICLR 2025) targets this.
  - (b) Make members cheaper or more diverse, for example adaptive member pruning, or diversity regularization against the shared weights.
  - (c) Calibration and uncertainty from TabM's built-in ensemble, compared with deep ensembles.
- Crowdedness: medium. A small number of strong groups dominate: Yandex, Hutter/Freiburg (TabPFN) and the TabArena team. A "simple improvement" now has to beat RealMLP/TabM (T+E) on TabArena, so the bar is clear but high.

**Candidate 2: Classic GNNs are strong baselines (tunedGNN) and GNN+ (graphs).**
- Classic GNNs are Strong Baselines: Reassessing GNNs for Node Classification. Luo, Shi, Wu, NeurIPS 2024 Datasets & Benchmarks. Code: tunedGNN. Tuned GCN, GAT and GraphSAGE match or beat recent graph transformers on 17 of 18 datasets, up to millions of nodes. Ablations cover normalization, dropout, residuals and depth. Residuals help a lot on heterophilous graphs — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/b10ed15ff1aa864f1be3a75f1ffc021b-Abstract.html); [arXiv](https://arxiv.org/abs/2406.08993v2)
- Follow-up from the same authors, ICML 2025: GNN+ adds edge features, normalization, dropout, residuals, FFN and positional encoding to GCN, GIN and GatedGCN. Across 14 graph-level datasets it places top-3 on all of them and first on 8. Code: github.com/LUOyk1999/GNNPlus — [PMLR](https://proceedings.mlr.press/v267/luo25h.html); [arXiv](https://arxiv.org/abs/2502.09263)
- Link-prediction evaluation flaws, from HeaRT (NeurIPS 2023 D&B): baselines underreported, no unified splits or metrics, and negatives that are too easy. Neo-GNN gained about 8.5 Hits@50 on ogbl-collab once tuned properly. Code: github.com/Juanhui28/HeaRT — [arXiv](https://arxiv.org/abs/2306.10453v1)
- MPLP reports beating all link-prediction baselines, and also that HeaRT negatives cause a "notable decline" for every method. These are the authors' own numbers — [arXiv 2309.00976](https://arxiv.org/pdf/2309.00976). Its venue is unverified (background: possibly NeurIPS 2024).
- Compute: node classification on Cora to ogbn-arxiv scale fits easily in 16 GB. Million-node graphs need mini-batching. Graph-level tasks such as ZINC and peptides from LRGB are small. These are inferences.
- Improvement ideas:
  - (a) Carry the "tuned classic GNN" recipe over to link prediction under HeaRT. Do tuned GCN/SAGE with residuals and normalization close the gap to NCNC and MPLP? This is a natural gap between the two lines of work.
  - (b) A cheap automatic recipe (for example, a heuristic or meta-learned choice of normalization, residual and dropout) that reaches tunedGNN-level accuracy with a fraction of the tuning budget.
- Crowdedness: the "reassessment" niche is already claimed by Luo et al. for node-level and graph-level tasks, so another pure reassessment paper is low-novelty. A method contribution or an extension to link prediction is safer.

**Candidate 3: SASRec-family sequential recommendation (eSASRec, BSARec). Strong on evaluation-flaw angle.**
- eSASRec: Enhancing Transformer-based Recommendations in a Modular Fashion. Tikhonovich et al., RecSys 2025, DOI 10.1145/3705328.3759317. It is SASRec's training objective plus LiGR Transformer layers plus sampled softmax. It claims +23% NDCG@10 over ActionPiece (0.0523 vs 0.0424) and sits on the accuracy/coverage Pareto front with HSTU and FuXi-α. The paper says code is open-sourced, but I did not confirm the repo URL — [arXiv 2508.06450](https://arxiv.org/abs/2508.06450)
- The eSASRec authors say the common setup suffers from temporal leakage, and that gains reported for enhanced Transformer variants are often overstated — [arXiv 2508.06450](https://arxiv.org/pdf/2508.06450)
- A replicability study of BSARec against SASRec (2025, re-implemented on EasyRec) finds BSARec does beat SASRec, but by less than the original paper reported. BSARec's venue is unverified (background: AAAI 2024) — [arXiv 2506.14692](https://arxiv.org/pdf/2506.14692)
- "Turning Dross Into Gold Loss" (Klenitskiy & Vasilev, RecSys 2023) shows SASRec trained with full cross-entropy matches or beats BERT4Rec. Negative-sampled CE needs many more than one negative — [arXiv 2309.07602](https://arxiv.org/pdf/2309.07602)
- A Reproducible Analysis of Sequential Recommender Systems (2024, EasyRec) finds rankings differ from paper to paper, and SASRec does not consistently beat GRU4Rec — [arXiv 2408.03873](https://arxiv.org/abs/2408.03873)
- Time to Split (2025): leave-one-out splitting lets the training and test periods overlap, which causes temporal leakage. The choice of split changes model rankings. The paper proposes global temporal split variants. Code: github.com/monkey0head/time-to-split — [arXiv 2507.16289](https://arxiv.org/abs/2507.16289v1)
- An earlier survey of flaws (2023) lists leakage through time, negative item sampling and over-preprocessed data. Another study found only 3 of 30 methods evaluated with a global temporal split — [Widespread Flaws](https://ar5iv.labs.arxiv.org/html/2307.14951); [Time to Split](https://arxiv.org/html/2507.16289v1)
- Compute: SASRec-scale models (a few M parameters) on MovieLens-1M, Amazon Beauty/Sports or Steam train in minutes to hours on 16 GB. Full-catalogue cross-entropy over large item sets is the main memory risk, and sampled softmax addresses it. These are inferences.
- Improvement ideas:
  - (a) Re-evaluate 4-6 recent "SASRec-plus-X" papers (BSARec, eSASRec, frequency- or contrastive-augmented variants) under a global temporal split with full CE. Then propose a small, principled fix that survives that protocol, for example recency-aware sampled softmax or time-interval encoding.
  - (b) For eSASRec specifically: ablate which of its modules still help once leakage is removed.
- Crowdedness: sequential recommendation is very crowded with incremental papers, but the "rigorous evaluation" niche is respected. RecSys has a reproducibility track. Novelty risk is moderate if the paper pairs a fix with a method.

**Candidate 4: iTransformer / TimeMixer++ under corrected protocols (supervised LTSF). Cheapest, but most crowded.**
- TFB (Qiu et al., PVLDB 2024) documented the "drop last" test bug: implementations drop the final incomplete test batch. PatchTST's reported error falls from 0.4203 at batch size 1 to 0.3483 at batch size 512. DLinear and FEDformer show the same pattern — [TFB arXiv](https://arxiv.org/html/2403.20150v4)
- SparseTSF confirms the bug mainly inflates results on ETTh1/ETTh2 at large batch sizes, with minor effects elsewhere. Later papers explicitly set drop_last=False — [SparseTSF](https://arxiv.org/pdf/2405.00946); [Scaling Law for TSF](https://arxiv.org/pdf/2405.15124)
- Lookback-window bias: fixing L=96 for every model (a convention popularized by iTransformer) biases comparisons. Rankings flip when L moves to 336, and standard datasets are simple enough that linear models compete — [arXiv 2502.09683](https://arxiv.org/html/2502.09683v2)
- "There are no Champions in Long-Term Time Series Forecasting" (Brigato et al., about 3,500-5,000 networks over 14 datasets) finds that small setup changes overturn state-of-the-art claims. Under hyperparameter search, the top models were PatchTST (0.305 MSE), N-BEATS (0.313) and iTransformer (0.317). It calls for reproducible hyperparameter search and statistical tests. There is a TMLR 2026 bib entry, but I did not confirm acceptance — [arXiv 2502.14045](https://arxiv.org/abs/2502.14045?context=cs); [TMLR bib](https://jmlr.org/tmlr/papers/bib/yO1JuBpTBB.bib)
- TimeMixer++ (ICLR 2025, OpenReview id 1CLzLXSFNn) claims state of the art on 8 tasks. I could not retrieve its reviews — [arXiv 2410.16032](https://arxiv.org/abs/2410.16032v5)
- Compute: ETT, Weather, Electricity and Traffic models train in minutes to a few hours. Traffic and Electricity with channel-dependent models are the 16 GB pressure points. These are inferences.
- Improvement ideas: build any new method directly into TFB or BasicTS with drop_last=False, a tuned lookback window, multiple seeds and significance tests. Pure "eval is broken" papers in this area are now saturated (TFB, the lookback-bias paper, No Champions).
- Crowdedness: very high. Many LTSF papers appear each cycle, and reviewers are increasingly skeptical of small MSE gains on ETT.

**Candidate 5: small time-series foundation models (Chronos-Bolt small/base) on fev-bench / GIFT-Eval.**
- fev-bench handles pretraining overlap ("leakage") by discarding a model's results on affected tasks and imputing Chronos-Bolt (Base)'s scores. GIFT-Eval relies on authors disclosing their pretraining data. Chronos-Bolt-Base has 205M parameters; Chronos-T5-Small has 46M — [fev-bench](https://arxiv.org/pdf/2509.26468); [arXiv 2510.13654](https://arxiv.org/pdf/2510.13654v2)
- On fev-bench, Chronos-Bolt sits below newer models (Toto, FlowState, Moirai-2.0) in one evaluating paper, with win rate 38.9. Some models (TimesFM, Moirai-2.0) were excluded from some comparisons because of high reported leakage — [arXiv 2510.13654](https://arxiv.org/pdf/2510.13654v2)
- Compute: inference and LoRA or light fine-tuning of models up to about 200M parameters fit in 16 GB. Pretraining from scratch is out of scope. These are inferences.
- Improvement ideas: (a) cheap test-time adaptation or in-context fine-tuning of a small foundation model, evaluated leakage-aware on fev-bench; (b) a leakage audit of the GIFT-Eval leaderboard. The second is risky because the fev-bench authors already address it.
- Crowdedness: high, and dominated by industry labs (Amazon, Salesforce, Google, Datadog). A student cannot compete on pretraining, only on adaptation and evaluation.

**Candidate 6 (weaker evidence): small-encoder retrieval / late interaction.**
- mxbai-edge-colbert-v0 (Oct 2025, arXiv preprint, no peer-reviewed venue): 17M and 32M ColBERT models that it says beat ColBERTv2 on BEIR short-text tasks and do well on long context. It includes ablations — [arXiv 2510.14880](https://arxiv.org/abs/2510.14880)
- A SIGIR 2026 reproducibility preprint re-evaluates ColBERTv2 and ConstBERT. ConstBERT reproduces within 0.05% MRR@10 on MS MARCO, but both models drop 86-97% on long narrative queries (TREC ToT 2025) — [search result, arXiv 2602.16609 / 2603.18005, exact ID not confirmed](https://arxiv.org/html/2602.16609v1)
- Compute: fine-tuning 17-110M-parameter encoders on MS MARCO subsets fits on 16 GB. Indexing all of MS MARCO (8.8M passages) with ColBERT is feasible but heavy on disk and RAM. These are inferences.
- Improvement idea: make small late-interaction retrievers robust to long and narrative queries, which is the documented failure above. Evaluate on BEIR plus TREC ToT.
- Crowdedness: high, and many strong recipes come from industry. I found no clean 2024-2026 A* base paper with official code in this short search.

### Inferences
- Ranked by student fit (cheap compute × standardized benchmark × documented open gap × moderate crowding): **(1) TabM/TabArena, (2) tunedGNN → link prediction under HeaRT, (3) SASRec family under temporal split, (4) LTSF under TFB, (5) small TSFMs, (6) small retrievers.**
- Areas 1-3 share a useful pattern: "a carefully tuned simple model beats complicated ones" is already an accepted, publishable message there. A student can build a small method on a strong simple baseline and back it with a rigorous protocol.

### Gaps
- I did not verify GPU-hours for any candidate on an RTX 2000 Ada. All compute figures are estimates.
- Repository state (open issues, last commit, broken scripts) was not checked for tabm, tunedGNN, GNNPlus, eSASRec or TFB.
- Unverified: the eSASRec repo URL, the BSARec and MPLP venues, and TabReD's existence and venue.

## Q2. Which recent papers have documented evaluation flaws or reproducibility failures that a student could turn into a fixed-and-improved method?

### Takeaway
The clearest documented flaws are:
- **Time series:** the drop_last test bug, the fixed L=96 lookback bias, and untuned baselines.
- **RecSys:** leave-one-out temporal leakage, sampled-negative metrics, and overstated "SASRec+X" gains (BSARec, eSASRec's own critique).
- **GNNs:** graph transformers' advantage disappears when classic GNNs are tuned, and link-prediction negatives are too easy (HeaRT).

The most tractable "fixed-and-improved" project is in RecSys or link prediction. The time-series flaws are already heavily publicized.

### Cited Findings
- drop_last inflates PatchTST, DLinear and FEDformer results (TFB, PVLDB 2024) — [TFB](https://arxiv.org/html/2403.20150v4)
- Fixed L=96 lookback, popularized by iTransformer, biases comparisons, and rankings flip at L=336 — [arXiv 2502.09683](https://arxiv.org/html/2502.09683v2)
- LTSF state-of-the-art claims do not survive hyperparameter search across 14 datasets — [No Champions](https://arxiv.org/abs/2502.14045?context=cs)
- Leave-one-out temporal leakage changes sequential-recommendation rankings — [Time to Split](https://arxiv.org/abs/2507.16289v1)
- BSARec's gains over SASRec are smaller than originally reported — [arXiv 2506.14692](https://arxiv.org/pdf/2506.14692)
- Enhanced-Transformer recommendation gains are "frequently overstated," and the standard setup leaks — [eSASRec](https://arxiv.org/pdf/2508.06450)
- BERT4Rec's edge over SASRec was a loss-function artifact — [Dross into Gold](https://arxiv.org/pdf/2309.07602)
- Graph transformers' reported superiority came partly from undertuned GNN baselines, both node-level (NeurIPS 2024) and graph-level (ICML 2025) — [tunedGNN](https://arxiv.org/abs/2406.08993v2); [GNN+](https://arxiv.org/abs/2502.09263)
- Link-prediction pitfalls (undertuned baselines, inconsistent splits, easy negatives) and the HeaRT fix — [HeaRT](https://arxiv.org/abs/2306.10453v1)
- Time-series foundation model pretraining-data leakage, and fev-bench's imputation rule — [fev-bench](https://arxiv.org/pdf/2509.26468)
- ColBERTv2 and ConstBERT collapse on long narrative queries (SIGIR 2026 reproducibility preprint) — [arXiv](https://arxiv.org/html/2602.16609v1)

### Inferences
- Best "fix + improve" story: take eSASRec or BSARec, re-run it with a global temporal split and full or many-negative CE, show which claimed gains survive, then add one small, motivated module that wins under the corrected protocol. This combines reproducibility with a method, which suits RecSys/SIGIR/CIKM.
- Second best: apply tunedGNN-style tuning to link prediction under HeaRT, then add a lightweight improvement (for example, a cheap common-neighbor feature on top of a tuned GCN). The two lines of work have not been combined in what I found.

### Gaps
- I did not find a GitHub issue thread confirming a code-level bug in TimeMixer++, iTransformer or TabM. The drop_last bug is the only confirmed code bug.
- I could not retrieve OpenReview review text for TimeMixer++ or TabM.

## Q3. What do reviewers in each area currently demand?

### Takeaway
All five areas now expect tuned baselines, multiple seeds or splits, and broad dataset coverage. Time series and tabular reviewers increasingly expect a standard benchmark harness (TFB/BasicTS, TabArena) and significance testing. RecSys reviewers expect leakage-free temporal splits and full (unsampled) ranking metrics. "Simple improvement + strong evaluation" is rewarded where evaluation itself is a recognized problem: tabular, GNN reassessment and RecSys. That is shown by tunedGNN and GNN+ reaching NeurIPS and ICML, TabM reaching ICLR, and eSASRec reaching RecSys.

### Cited Findings
- No Champions recommends reproducible hyperparameter setups and statistical testing for LTSF — [arXiv 2502.14045](https://arxiv.org/abs/2502.14045?context=cs)
- TFB argues for broad datasets and a unified pipeline. A 2025 critique says TFB still does not address lookback bias — [TFB](https://arxiv.org/html/2403.20150v4); [arXiv 2502.09683](https://arxiv.org/html/2502.09683v2)
- TabArena: 51 datasets, tuned plus ensembled baselines, Elo ranking. The best results come from post-hoc ensembles of tuned configurations, which sets the expected strength of baselines — [TabArena](https://arxiv.org/html/2506.16791v4)
- Simple, tuned methods are accepted at top venues: tunedGNN (NeurIPS 2024 D&B), GNN+ (ICML 2025), TabM (ICLR 2025), eSASRec (RecSys 2025) — [tunedGNN](https://proceedings.neurips.cc/paper_files/paper/2024/hash/b10ed15ff1aa864f1be3a75f1ffc021b-Abstract.html); [GNN+](https://proceedings.mlr.press/v267/luo25h.html); [TabM](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html); [eSASRec](https://arxiv.org/abs/2508.06450)
- RecSys evaluation critiques call out sampled negatives, temporal leakage and heavy preprocessing — [Widespread Flaws](https://ar5iv.labs.arxiv.org/html/2307.14951); [Time to Split](https://arxiv.org/abs/2507.16289v1)
- For time-series foundation models, leakage-aware zero-shot evaluation (fev-bench, GIFT-Eval) is now the standard — [fev-bench](https://arxiv.org/pdf/2509.26468)

### Inferences
Minimum bar per area:
- **Time series:** at least 8 datasets, 4 horizons, drop_last=False, a tuned or searched lookback for every model, at least 3 seeds, and ideally the TFB or BasicTS harness.
- **Tabular:** the TabArena protocol (or at least 30 datasets) against tuned GBDTs, RealMLP and TabM, with a rank or Elo summary.
- **GNN:** tuned GCN/SAGE/GAT baselines (tunedGNN configs), at least 10 seeds or splits on small graphs, and OGB-scale results.
- **RecSys:** global temporal split, full ranking metrics, SASRec trained with CE as a baseline, at least 4 datasets.
- **Retrieval:** BEIR (about 13-18 sets) plus MS MARCO dev/TREC DL.

Two RTX 2000 Ada GPUs can meet the tabular, GNN and RecSys bars within weeks. The TabArena-scale tuning budget is the biggest cost.

### Gaps
- I found no written reviewer guidelines quantifying "how many seeds" for any venue. The bars above are inferred from the benchmark papers.
- I did not survey acceptance rates of "simple improvement" papers at KDD, WWW or CIKM specifically.
