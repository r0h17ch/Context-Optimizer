# Computer Vision & Multimodal Base-Paper Candidates (single 16 GB GPU, 2024-2026)

Scope: shortlist of 7 base papers or paper clusters in CV and multimodal learning that a final-year undergraduate can reproduce, modify and improve on an RTX 2000 Ada (16 GB) with no API budget. Research date: 2026-11-24. About 15 searches and fetches; venues and repos were checked where noted. VRAM and time figures marked "(inference)" are my estimates, not sourced numbers.

---

## Q1. Which training-free or light-training methods are reproducible on 16 GB and have known failure modes?

### Takeaway
The best-documented families are (a) CLIP test-time adaptation (TDA, BoostAdapter, DPE, TPT) and (b) visual-token pruning for LLaVA-style VLMs (FastV, SparseVLM, VisionZip, DART). Both have recent critique papers that document failure modes. CLIP TTA is the cheapest by far: TDA runs 1,000 ImageNet images in about 74 s using 1.4 GB. Token pruning fits on 16 GB but is tight with 7B fp16 models, and it is the most crowded area.

### Cited Findings

**Candidate 1: Visual-token pruning for VLMs (FastV / SparseVLM / VisionZip / DART cluster)**
- FastV, "An Image is Worth 1/2 Tokens After Layer 2", was an ECCV 2024 Oral. Code: github.com/pkunlp-icler/FastV. It prunes low-attention visual tokens after LLM layer 2 without training — [ECCV page](https://eccv2024.ecva.net/virtual/2024/oral/2010); [GitHub](https://github.com/pkunlp-icler/FastV)
- SparseVLM (text-guided, training-free) is ICML 2025, PMLR 267:74840-74857. Official repo: github.com/Gumpest/SparseVLMs, which has since added a "SparseVLM+" follow-up — [PMLR](https://proceedings.mlr.press/v267/zhang25s.html); [GitHub](https://github.com/Gumpest/SparseVLMs)
- VisionZip is CVPR 2025, pp. 19792-19802. Code: github.com/dvlab-research/VisionZip. It keeps "dominant" tokens chosen by attention and merges the rest into "contextual" tokens by similarity. It is training-free, with optional projector fine-tuning. The paper reports about 8x faster prefilling on LLaVA-NeXT 7B at about 95% of baseline performance. LLaVA-1.5 budgets tested: 54, 108 and 162 tokens — [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Yang_VisionZip_Longer_is_Better_but_Not_Necessary_in_Vision_Language_CVPR_2025_paper.html); [arXiv](https://arxiv.org/html/2412.04467v2); [supplement](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Yang_VisionZip_Longer_is_CVPR_2025_supplemental.pdf)
- DART (duplication-aware token reduction) is EMNLP 2025 main, pp. 9961-9980. Code: github.com/ZichenWen1/DART. It prunes 88.9% of vision tokens at comparable accuracy, with 1.99x total and 2.99x prefill speed-up. Pivot tokens are at most 2% of all tokens — [ACL Anthology](https://aclanthology.org/2025.emnlp-main.505/); [arXiv](https://arxiv.org/abs/2502.11494)
- **Known failure mode (critique):** "Token Pruning in MLLMs: Are We Solving the Right Problem?" (Findings of ACL 2025) asks why many pruning methods do *worse than random token selection*. It questions whether attention-based importance is sufficient and whether evaluation protocols are fair. It finds that language guidance helps only when the task strongly depends on language — [ACL Anthology](https://aclanthology.org/2025.findings-acl.802/); [arXiv](https://arxiv.org/html/2502.11501v2)
- The DART paper reaches a similar conclusion: attention-based "importance" is the wrong criterion, and duplication matters more — [arXiv](https://arxiv.org/pdf/2502.11494)
- PyramidDrop (arXiv 2410.17247, repo github.com/Cooperx521/PyramidDrop) does progressive dropping. It reports over 40% lower training time and 55% fewer inference FLOPs on LLaVA-NeXT. I did not verify its venue (often cited as CVPR 2025) — [arXiv](https://arxiv.org/pdf/2410.17247v2)
- The area is still producing many papers in 2025-2026: VScan (2505.22654), CDPruner "conditional diversity" (2506.10967), CoViPAL (2508.17243), LearnPruner (2604.23950), "Conditional Removability" (2609.26484) and an "AI4AI framework for token pruning" (2608.07193). A 2026 paper (2604.23950) is again titled "Rethinking attention-based token pruning" — [VScan](https://arxiv.org/pdf/2505.22654); [CDPruner](https://arxiv.org/pdf/2506.10967); [LearnPruner](https://arxiv.org/pdf/2604.23950); [Conditional Removability](https://arxiv.org/pdf/2609.26484)

**Candidate 2: Training-free CLIP test-time adaptation (TDA CVPR'24, BoostAdapter NeurIPS'24, DPE NeurIPS'24; evaluated by the TTA-VLM benchmark, NeurIPS'25 D&B)**
- "The Illusion of Progress? A Critical Look at TTA for VLMs" (Sheng, Liang et al.) is a NeurIPS 2025 Datasets & Benchmarks paper. Repo: github.com/TomSheng21/tta-vlm. It benchmarks 8 episodic methods (TPT, C-TPT, RLCF, MTA, ZERO, TTL, TPS, R-TPT) and 7 online methods (TDA, DMN, OnZeta, BoostAdapter, DPE, ECALP, DynaPrompt) on 15 datasets, using CLIP RN50, ViT-B/16 and ViT-B/32, and SigLIP — [arXiv](https://arxiv.org/abs/2506.24000); [HTML](https://arxiv.org/html/2506.24000v2)
- Its headline findings: gains are limited relative to early TPT, TTA combines poorly with training-time tuned models (CoOp, MaPLe, TeCoA), and accuracy gains come at a cost in trustworthiness — [arXiv](https://arxiv.org/abs/2506.24000)
- Numbers with CLIP ViT-B/16 on ImageNet: zero-shot 66.72, TPT 68.94, TDA 68.28, BoostAdapter 69.33. Average over the OOD variants (V2/R/A/Sketch): 57.20 zero-shot, 60.80 TPT, 58.62 TDA, 62.04 BoostAdapter — [HTML](https://arxiv.org/html/2506.24000v2)
- Calibration gets worse (fine-grained ECE, RN50, CLIP = 5.70): TDA 9.21, TPT 11.30, DMN 12.89, ECALP 32.21. Episodic methods also lower OOD-detection AUC by about 1-4 points. On SigLIP, most episodic methods fail to beat zero-shot on fine-grained data — [HTML](https://arxiv.org/html/2506.24000v2)
- Compute for 1,000 ImageNet images on ViT-B/16 (A6000, AMP): CLIP 70.5 s / 1.4 GB, TDA 73.9 s / 1.4 GB, TPT 441.5 s / 14.7 GB, RLCF 920.5 s / 15.5 GB, DynaPrompt 1157 s / 43 GB — [HTML](https://arxiv.org/html/2506.24000v2)
- Open problems the benchmark authors list: test-time hyperparameter tuning, multi-template or LLM-generated prompts, adapting robust models such as TeCoA, tasks beyond classification, and the need to consider calibration and robustness alongside accuracy — [HTML](https://arxiv.org/html/2506.24000v2)
- Cache-noise weakness: later work argues that TDA's cache "may still harbor noisy features" — [Adaptive Cache Enhancement, arXiv 2508.07570](https://arxiv.org/html/2508.07570v2)
- BoostAdapter's authors acknowledge it costs more compute than other training-free adapters because it augments each test sample many times — [BoostAdapter](https://arxiv.org/pdf/2410.15430)

**Candidate 3: Training-free zero-shot OOD detection with CLIP (NegLabel ICLR'24 → AdaNeg NeurIPS'24)**
- NegLabel (ICLR 2024) scores ID labels against a large set of mined "negative labels". It reports 94.21% AUROC and 25.40% FPR95 on the ImageNet-1k OOD benchmark — [arXiv](https://arxiv.org/html/2403.20078v1); [OpenReview PDF](https://openreview.net/pdf/b9ad30ff96f366ad87a0053257956ba3b2a4ece6.pdf)
- AdaNeg (NeurIPS 2024) argues that fixed negative labels are misaligned with the real OOD distribution. It builds adaptive proxies from test images and stays training-free. Its limitation is that it relies on a stream of unlabeled test data and updates online — [AdaNeg](https://arxiv.org/html/2410.20149v1); [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/file/4462db5eee6823b2abad0d1f955e187a-Paper-Conference.pdf)
- Documented failure modes: subcategory overlap and multi-label images, where an ID image that matches some negative labels gets flagged as OOD by NegLabel and CSP (NegRefine, 2507.09795). Negative labels that are semantically close to the ID labels are missing, which limits near-OOD performance (ANTS, 2509.03951) — [NegRefine](https://arxiv.org/html/2507.09795v1); [ANTS](https://arxiv.org/pdf/2509.03951v3)
- Newer modality-gap work (2605.26661) shows the topic is still active in 2026 — [arXiv](https://arxiv.org/pdf/2605.26661)

**Candidate 4: Training-free hallucination mitigation in LVLMs (VCD CVPR'24 and contrastive-decoding successors)**
- VCD (Visual Contrastive Decoding, CVPR 2024) contrasts logits from the original image with logits from a distorted image — [arXiv](https://ar5iv.labs.arxiv.org/html/2311.16922)
- **Critique:** "The Mirage of Performance Gains: Why Contrastive Decoding Fails to Mitigate Object Hallucinations in MLLMs?" (Yin, Si, Wang; arXiv 2504.10020). It finds that POPE gains come from crude one-directional shifts of the output distribution plus the adaptive plausibility constraint, which effectively turns sampling into greedy search. "Spurious improvement" methods with no hallucination logic match the gains. Targets include VCD, ICD and SID. Venue: one search snippet said NeurIPS 2025, but the arXiv abstract page lists none, so this is **unverified** — [arXiv](https://arxiv.org/abs/2504.10020)
- Lee et al. ("Delve into VCD", 2412.06775) find that VCD gains vary across benchmarks and LVLMs — [arXiv](https://arxiv.org/pdf/2412.06775)

**Candidate 5: Training-free diffusion feature caching (DeepCache CVPR'24 → ToCa ICLR'25)**
- ToCa (token-wise feature caching, ICLR 2025) argues that caching is not equally harmful across tokens. It reports training-free speed-ups on PixArt-α, OpenSora, DiT and FLUX, for example 2.36x on OpenSora, beating timestep halving by 1.56 on VBench (self-reported) — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/file/bbe024e0517fe12ac3a8d388b19ff9fe-Paper-Conference.pdf); [arXiv](https://arxiv.org/html/2410.05317v4)
- DeepCache and Block Caching reuse features through U-Net skip connections. FORA and Δ-DiT port caching to DiTs. A survey says Δ-DiT's caching is "overly aggressive" and that the field is moving from "static reuse" to "dynamic prediction" — [Survey 2510.19755](https://arxiv.org/html/2510.19755v1)
- Follow-ups criticize fixed or uniform cache schedules (ProCache, DPCache) and error accumulation. TCC (2605.24870) compares against FORA, ToCa and L2C on PixArt-α and DiT-XL/2 — [TCC](https://arxiv.org/pdf/2605.24870); [Survey](https://arxiv.org/pdf/2510.19755)
- I found no independent reproducibility or critique study of caching methods.

**Candidate 6: Few-shot CLIP adaptation (LP++ CVPR'24)**
- LP++: "A Surprisingly Strong Linear Probe for Few-Shot CLIP" (CVPR 2024, pp. 23773-23782). Code: github.com/FereshteShakeri/FewShot-CLIP-Strong-Baseline. The linear-probe weights are learnable functions of the text embeddings, step sizes are implicit (no validation search), it works black-box, and it runs "orders of magnitude faster" than state-of-the-art few-shot methods — [CVF](https://openaccess.thecvf.com/content/CVPR2024/html/Huang_LP_A_Surprisingly_Strong_Linear_Probe_for_Few-Shot_CLIP_CVPR_2024_paper.html); [arXiv](https://www.arxiv.org/abs/2404.02285)
- ProLIP (2410.05270) shows that fine-tuning only CLIP's last visual projector is also a strong baseline, which means simple baselines compete hard in this area — [arXiv](https://arxiv.org/html/2410.05270v2)

**Candidate 7: Continual learning with pre-trained models (EASE CVPR'24; RanPAC NeurIPS'23 as the baseline)**
- Benchmarks based on ImageNet overlap with the pre-training data. Aper/SimpleCIL proposed datasets with a larger domain gap, and SimpleCIL (frozen backbone plus class-mean classifier) is a strong baseline — [Aper arXiv 2303.07338](https://arxiv.org/html/2303.07338v2)
- RanPAC (random projection plus first-session training, no rehearsal) reports 20-62% lower final error on 7 benchmarks — [arXiv 2307.02251](https://arxiv.org/pdf/2307.02251.pdf)
- The top methods are within a fraction of a point of each other: PLASTIC 83.36%, EASE 83.32%, RanPAC 82.69%. EASE trains one adapter per task, so its cost grows linearly with the number of tasks — [PLASTIC 2310.11482](https://arxiv.org/pdf/2310.11482)

### Inferences
- **VRAM (my estimate, not sourced):** LLaVA-1.5-7B in fp16 needs about 14 GB for weights alone, which leaves little room for the KV cache and attention outputs on 16 GB. FastV-style methods that need explicit attention maps (no FlashAttention) make this worse. A realistic plan is to use LLaVA-1.5-7B in 8-bit or 4-bit, or smaller VLMs (Qwen2-VL-2B / Qwen2.5-VL-3B, LLaVA-OneVision-0.5B), for most experiments, and report 7B fp16 only on small subsets. Quantization changes baselines, so the student must re-run every baseline under the same setup.
- CLIP TTA, zero-shot OOD and LP++ all run on ViT-B/16 with under 2 GB of VRAM. They fit 16 GB with room to spare, even with ViT-L/14. TPT and RLCF (about 15 GB on an A6000) would need a smaller batch or fp16 on 16 GB.
- Diffusion caching on SD1.5, PixArt-α or DiT-XL/2 fits in 16 GB for inference. FLUX (12B) and video models (OpenSora) do not fit comfortably, so the student should stick to SD1.5, SDXL with offload, PixArt-α or DiT-XL/2.
- RanPAC, EASE and SimpleCIL with ViT-B/16 fit easily. EASE's adapter training is light (hours, not days).

### Gaps
- I could not access OpenReview reviewer threads directly (search returned no OpenReview discussion pages). Reviewer-level weaknesses for TDA, DPE, BoostAdapter, VisionZip and NegLabel are not captured here.
- PyramidDrop's venue and the "Mirage" paper's venue are unverified.
- I have no measured VRAM or throughput numbers for VisionZip, SparseVLM or DART on a 16 GB card. The figures above are my estimates.
- RanPAC is NeurIPS 2023, outside the 2024-2026 window. Use EASE (CVPR 2024) or a 2025 method as the official base paper.

---

## Q2. Which areas give clean, cheap, standardized benchmarks for showing a measurable improvement?

### Takeaway
CLIP test-time adaptation and zero-shot CLIP OOD detection have the cleanest and cheapest evaluation. Both use fixed public datasets, need no training and run in minutes to hours per full sweep. TTA-VLM now gives a unified codebase covering 15 methods. Token pruning has standard but heavier benchmarks (GQA, MMBench, POPE, TextVQA, MME and others through lmms-eval). Hallucination benchmarks (POPE) are cheap but now known to be gameable.

### Cited Findings
- The TTA-VLM benchmark uses 10 fine-grained datasets (Caltech101, Pets, Cars, Flowers, Food101, Aircraft, SUN397, DTD, EuroSAT, UCF101) plus ImageNet, -V2, -R, -A and -Sketch. It measures accuracy, calibration, OOD detection, adversarial robustness and stability in one repository — [HTML](https://arxiv.org/html/2506.24000v2); [GitHub](https://github.com/TomSheng21/tta-vlm)
- TDA processes 1,000 ImageNet images in 73.9 s at 1.4 GB of VRAM, so a full 50k-image ImageNet run takes about an hour on an A6000 — [HTML](https://arxiv.org/html/2506.24000v2)
- NegLabel and AdaNeg report on the standard ImageNet-1k OOD benchmark using AUROC and FPR95 — [NegLabel](https://arxiv.org/html/2403.20078v1); [AdaNeg](https://arxiv.org/html/2410.20149v1)
- The token-pruning critique shows that a random-selection baseline is a necessary control, and argues that evaluation protocols may be unfair, for example by reporting FLOPs instead of latency — [ACL Findings 2025](https://aclanthology.org/2025.findings-acl.802/)
- POPE gains from contrastive decoding can be reproduced with "spurious" adjustments, so POPE alone is not a trustworthy measure of hallucination — [Mirage, arXiv 2504.10020](https://arxiv.org/abs/2504.10020)
- Diffusion caching is evaluated with FID, VBench and similar metrics, with speed-up compared against timestep reduction — [ToCa](https://arxiv.org/html/2410.05317v4)

### Inferences
- **Eval cost ranking (cheapest first, my estimates):** (1) CLIP TTA and zero-shot OOD: minutes to a few GPU-hours per full table. (2) LP++ few-shot: minutes per dataset per shot setting. (3) PTM continual learning: a few hours per method per benchmark. (4) Token pruning: roughly half a day to two days per method across 8-10 benchmarks with a 7B VLM at 16 GB; much less with 2-3B VLMs. (5) Hallucination decoding: several hours, since CHAIR needs free-form generation and decoding runs two forward passes. (6) Diffusion caching: FID on 5k-50k images takes many GPU-hours per config.
- A measurable improvement is most credible where variance is low and the benchmark is unified. TTA-VLM is the best example because the student can plug in a new method and get every metric at once.

### Gaps
- I did not verify lmms-eval or VLMEvalKit runtimes on 16 GB cards.
- No Papers with Code leaderboard data was retrieved (Papers with Code was shut down in 2025, so verify any leaderboard against current sources).

---

## Q3. Which have OpenReview or published critiques pointing to unresolved weaknesses? (Shortlist with crowdedness, novelty risk and improvement ideas)

### Takeaway
Three areas have peer-reviewed critique papers that set out an open research agenda: CLIP TTA (TTA-VLM, NeurIPS'25 D&B), token pruning (ACL Findings'25 plus DART, EMNLP'25) and contrastive-decoding hallucination mitigation (Mirage, venue unverified). The best student bet is the CLIP TTA cluster, with a calibration- or trustworthiness-aware improvement evaluated on TTA-VLM. Token pruning has strong appeal but is very crowded.

### Cited Findings (summary per candidate; details and sources under Q1)
| # | Base paper (venue) | Code | Fits 16 GB? | Crowdedness / novelty risk | Unresolved weakness (sourced) |
|---|---|---|---|---|---|
| 1 | VisionZip (CVPR'25), DART (EMNLP'25), SparseVLM (ICML'25), FastV (ECCV'24 Oral) | dvlab-research/VisionZip; ZichenWen1/DART; Gumpest/SparseVLMs; pkunlp-icler/FastV | Inference yes with 2-3B VLMs or quantized 7B; 7B fp16 is tight (estimate) | **Very high.** Dozens of 2025-26 papers | Attention-importance methods sometimes lose to random; protocols are unfair; language guidance helps only on language-heavy tasks — [ACL F'25](https://aclanthology.org/2025.findings-acl.802/) |
| 2 | TDA (CVPR'24) / BoostAdapter (NeurIPS'24) / DPE (NeurIPS'24) + TTA-VLM benchmark (NeurIPS'25 D&B) | TomSheng21/tta-vlm | Yes, easily (1.4 GB for TDA) | **High, but measurable.** Gains are now known to be marginal | Calibration degrades (TDA ECE 5.70 → 9.21), OOD AUC drops, TTA combines poorly with tuned or robust models, hyperparameters are tuned on test data, SigLIP is not helped — [TTA-VLM](https://arxiv.org/html/2506.24000v2) |
| 3 | NegLabel (ICLR'24) → AdaNeg (NeurIPS'24) | (NegLabel and AdaNeg repos not verified here) | Yes, easily | **Medium-high** (NegRefine, ANTS, CSP, modality-gap papers) | Subcategory overlap and multi-label false positives; weak near-OOD; AdaNeg depends on the test stream — [NegRefine](https://arxiv.org/html/2507.09795v1); [ANTS](https://arxiv.org/pdf/2509.03951v3) |
| 4 | VCD (CVPR'24) and contrastive decoding | not verified here | Yes with 7B in 4/8-bit or a 2-3B LVLM (estimate) | **High.** The critique undermines the whole subfamily | POPE gains are a "mirage" from distribution shifts and the plausibility constraint — [Mirage](https://arxiv.org/abs/2504.10020) |
| 5 | ToCa (ICLR'25) / DeepCache (CVPR'24) | not verified here | Yes for SD1.5, PixArt-α, DiT-XL/2; not FLUX or video (estimate) | **High** (ProCache, DPCache, TCC, L2C ...) | Fixed or uniform schedules, error accumulation — [Survey](https://arxiv.org/html/2510.19755v1); [TCC](https://arxiv.org/pdf/2605.24870) |
| 6 | LP++ (CVPR'24) | FereshteShakeri/FewShot-CLIP-Strong-Baseline | Yes, trivially | **High** (CoOp lineage is saturated; ProLIP shows simple baselines suffice) | Simple baselines are competitive, so headroom is small — [ProLIP](https://arxiv.org/html/2410.05270v2) |
| 7 | EASE (CVPR'24), with RanPAC (NeurIPS'23) as baseline | not verified here | Yes | **High.** Top methods are within 0.7 points | Pre-training overlap in ImageNet benchmarks; tiny margins — [Aper](https://arxiv.org/html/2303.07338v2); [PLASTIC](https://arxiv.org/pdf/2310.11482) |

### Inferences (concrete improvement ideas; my proposals, not sourced)
1. **Token pruning:** (a) A budget-adaptive pruner that sets how many tokens to keep per image or query from a cheap signal such as duplication entropy, compared against random, DART and VisionZip under matched *wall-clock latency* (the critique's fairness point). (b) A study of how pruning methods fail on small VLMs (0.5-3B), where redundancy may differ. Novelty risk: high, because many groups are doing (a).
2. **CLIP TTA (recommended):** (a) A calibration-preserving cache adapter, for example temperature or entropy-aware cache admission for TDA/DPE, scored on accuracy *and* ECE/OOD-AUC in TTA-VLM. This directly addresses a documented NeurIPS'25 finding. (b) Hyperparameter-free TTA (no test-set tuning), or TTA that works on SigLIP and robust (TeCoA) backbones, which the benchmark names as open. Cheap enough for many seeds, ablations and both 16 GB machines in parallel. Novelty risk: medium. Others will read the same benchmark paper, so moving fast matters.
3. **Zero-shot OOD:** fix NegLabel's subcategory and multi-label false positives with hierarchy-aware negative filtering (WordNet ancestors), aimed at near-OOD. Novelty risk: medium-high, since NegRefine and ANTS already target this, so the student must position against them.
4. **Hallucination:** rather than another decoding trick, a controlled evaluation protocol plus a method that holds up against the "Mirage" spurious baselines (e.g. it must beat greedy decoding plus the plausibility constraint alone). Novelty risk: medium. Reviewer scepticism is high.
5. **Diffusion caching:** a trajectory-aware cache schedule calibrated once per model on SD1.5 or PixArt-α. Novelty risk: high, and FID eval is expensive on 16 GB.
6/7. LP++ and PTM continual learning: low headroom, so a student is unlikely to show a convincing gain. Not recommended as primary.

**Overall verdict:** For a student on 16 GB, Candidate 2 (CLIP TTA plus the TTA-VLM benchmark) gives the best ratio of feasibility to measurability. It has a unified codebase, runs in GPU-minutes and has a peer-reviewed list of open weaknesses. Candidate 1 (token pruning) has the most visibility but the highest crowding. Candidate 3 (zero-shot OOD) is a solid cheap backup. An honest caveat: A* acceptance with a single incremental training-free trick is unlikely in any of these areas. Improvements need multi-backbone, multi-seed evidence and should target the documented trustworthiness or fairness gaps rather than headline accuracy alone.

### Gaps
- No OpenReview reviewer comments were retrieved for any candidate. The critiques cited are separate published papers.
- I did not check the GitHub issue trackers (reproducibility complaints, broken dependencies) for VisionZip, SparseVLM, TDA or NegLabel.
- I did not check whether anyone has already published "calibration-aware cache TTA" after TTA-VLM (mid-2025 to late 2026). A targeted arXiv search is needed before committing.
