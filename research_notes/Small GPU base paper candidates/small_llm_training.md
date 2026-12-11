# Small-scale LLM training methods: base-paper candidates for a 16 GB GPU (RTX 2000 Ada x2, no paid APIs)

Scope note: this is based on 15 search/fetch calls made on 2026-11-24. Venues marked "[venue unverified]" come from prior knowledge and were not confirmed with a source in this session. Check them on OpenReview or the proceedings before citing. Training-time figures are my own estimates (see Inferences), not numbers from any source. The RTX 2000 Ada is a low-power card, roughly in the same compute class as consumer 8–16 GB cards, so I assume wall-clock times about 2–3x slower than an RTX 4090.

## Candidate shortlist (summary table; details and sources under each key question)

| # | Paper | Venue | Area | Fits 16 GB at <=1.5B? | Paid judge needed? | Crowdedness / novelty risk |
|---|---|---|---|---|---|---|
| 1 | One-shot RLVR (Wang et al.) | NeurIPS 2025 | RL for reasoning | Yes (core model is Qwen2.5-Math-1.5B) | No (rule-based MATH500 etc.) | High area crowding, but a clear open question (why it works, and contamination) |
| 2 | Dr. GRPO, "Understanding R1-Zero-Like Training" | arXiv 2503.20783; ICML 2025 workshop poster; COLM 2025 claimed only by a secondary source | RL for reasoning | Headline is 7B. A 1.5B recipe is feasible with LoRA but needs engineering | No | Very high crowding (dozens of GRPO variants) |
| 3 | SimNPO (Fan et al.) | NeurIPS 2025 | Unlearning | Yes on TOFU with 1B models (OpenUnlearning ships small-model setups [unverified]) | No | Medium; unlearning evaluation is an active open problem |
| 4 | OpenUnlearning (benchmark/toolkit) | arXiv 2506.12618 (no venue on page) | Unlearning evaluation | Yes | No | Medium; good as infrastructure for 3 |
| 5 | PiSSA / LoRA-GA (LoRA initialization family) | NeurIPS 2024 (PiSSA spotlight; LoRA-GA poster) | PEFT | Yes | GSM8K/HumanEval no; MT-Bench yes (avoid it) | Very high crowding; gains are small and inconsistent |
| 6 | MergeBench | NeurIPS-checklist submission, venue not stated | Model merging | Partly: smallest models are Gemma-2-2B and Llama-3.2-3B. Merging itself is cheap; fine-tuning the experts at 2–3B needs LoRA | No (standard metrics) | Medium |
| 7 | SimPO and the DPO-variant family | SimPO NeurIPS 2024 [venue unverified] | Preference optimization | Training 0.5–1.5B is feasible | YES: AlpacaEval 2 / Arena-Hard / MT-Bench need GPT-4 judges. This is a problem | Very high crowding; reproduction disputes |
| 8 | LESS (targeted data selection) | ICML 2024 [venue unverified] | Data selection | Feasible at 0.5–1.5B with LoRA (original uses 7B) | Mostly no (MMLU/TyDiQA/BBH) | Medium-high; several "random is as good" critiques |

Ranking for this student (feasibility x paper potential x evaluation cost): 1 > 3 (+4) > 6 > 2 > 5 > 8 > 7.

---

## Q1. Which LoRA/PEFT variants (ICLR/NeurIPS/ICML 2024–2026) have reproducible gains at small scale, and which have documented failures to reproduce or open theoretical gaps?

### Takeaway
Most LoRA variants (DoRA, PiSSA, LoRA-GA, LoRA+, MiLoRA) report gains only over vanilla LoRA in the authors' own runs. Third-party comparisons put them within about 1 point of each other, and the ranking changes with model and task. PEFT is reproducible on 16 GB, but it is the most crowded area here and has the highest risk of a reviewer saying "yet another LoRA variant". The publishable angle is an evaluation or analysis paper ("do LoRA initializations actually matter at <=1.5B, across seeds?"), not a new variant.

### Cited Findings
- PiSSA initializes the adapters from the principal singular components of W and freezes the residual. It reports beating LoRA "consistently" across 11 models. Venue: NeurIPS 2024 spotlight — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/db36f4d603cc9e3a2a5e10b93e6428f2-Abstract.html); [arXiv 2404.02948](https://arxiv.org/abs/2404.02948)
- LoRA-GA (NeurIPS 2024 poster) aligns the gradient of the first step of the low-rank product with full fine-tuning. On Llama-2-7B it reports +0.34 MT-Bench, +11.52% GSM8K and +5.05% HumanEval over LoRA, and 2–4x faster convergence. These are the authors' numbers, and MT-Bench needs a GPT-4 judge — [NeurIPS poster](https://neurips.cc/virtual/2024/poster/94885); [arXiv 2407.05000](https://arxiv.org/pdf/2407.05000)
- PiSSA and LoRA-GA each compare against vanilla LoRA, not against each other. No OpenReview reviews were found in this session — [search summary of the papers above](https://arxiv.org/pdf/2407.05000)
- In LoRA-Pro (ICLR 2025), LoRA-GA leads PiSSA and DoRA on CoLA and MRPC, the three are nearly tied on MNLI and SST-2, and LoRA-GA and DoRA are close on GSM8K (53.60 vs 53.07) — [ICLR 2025 proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/file/ea184f920a0f0f8d8030aa1bd7ac9fd4-Paper-Conference.pdf)
- Third-party runs on T5-base (MRPC + CoLA averages) give LoRA-GA 73.84, PiSSA 73.41 and DoRA 74.35, all within 1 point — [Bi-LoRA, arXiv 2508.19564](https://arxiv.org/pdf/2508.19564)
- A 2026 analysis says trends are "not consistent across models and settings", so swapping in DoRA or PiSSA did not reliably help — [arXiv 2603.01097](https://arxiv.org/pdf/2603.01097)
- MiSS compares LoRA, DoRA and PiSSA on several models. On Qwen3-4B, PiSSA is slightly ahead of DoRA on math and code, with small gaps — [MiSS, arXiv 2409.15371](https://arxiv.org/html/2409.15371v11)
- MiLoRA (NAACL 2025) is the "opposite" of PiSSA: it adapts the minor singular components. This directly contradicts PiSSA's premise that principal components are the right place to adapt, which is an open theoretical tension — [ACL Anthology](https://aclanthology.org/2025.naacl-long.248.pdf)
- ALLoRA argues that LoRA has "fatal flaws", including sensitivity to dropout, scaling and initialization, and proposes an adaptive learning rate — [arXiv 2410.09692](https://arxiv.org/pdf/2410.09692)
- A 2026 paper studies where LoRA parameters are placed ("Not How Many, But Which"), using GRPO/Dr. GRPO/DAPO on 1.5B–7B GSM8K/MATH. LoRA-for-RL placement is therefore already being worked on — [arXiv 2605.12207](https://arxiv.org/pdf/2605.12207)

### Inferences
- **Candidate 5 (PiSSA / LoRA-GA family).** Reproduction is feasible: Qwen2.5-0.5B/1.5B with LoRA on MetaMathQA→GSM8K and CodeFeedback→HumanEval fits in 16 GB in bf16. One run of about 100k examples, 1 epoch, at 1.5B probably takes about 6–12 h on an RTX 2000 Ada (estimate). The PEFT library already implements PiSSA, LoRA-GA-style init options, DoRA and LoRA+, so the code cost is low.
  - Improvement ideas:
    1. A multi-seed, hyperparameter-matched study at 0.5–1.5B of the initialization methods (PiSSA, MiLoRA, LoRA-GA, OLoRA), with learning rate tuned per method. The hypothesis is that much of the reported gain is an effective-learning-rate artifact. This is honest and publishable at a workshop or Findings level; reaching main track is hard.
    2. A principled rule for choosing principal vs minor components (the PiSSA vs MiLoRA tension). An example would be choosing per layer using a cheap gradient-alignment statistic, which bridges LoRA-GA and PiSSA.
  - Novelty risk: HIGH. LoRA variants are saturated, and reviewers at ICLR/NeurIPS routinely reject small-delta variants.
- DoRA (ICML 2024 oral [venue unverified]) and LoRA+ (ICML 2024 [venue unverified]) are well integrated into PEFT, but this session found no paper-level reproduction failure. Third-party evidence only shows that gains are small and inconsistent (above).

### Gaps
- No MLRC/ReScience reproduction report for DoRA, PiSSA or LoRA-GA turned up in this session.
- OpenReview reviews for PiSSA and LoRA-GA were not retrieved. Their "limitations" sections were not read in full.
- No source gave timing on RTX 2000 Ada hardware specifically.

---

## Q2. Which preference-optimization or small-model RL-for-reasoning papers can run on 16 GB, and what are their known weaknesses?

### Takeaway
RL-for-reasoning with verifiable rewards on Qwen2.5(-Math)-0.5B/1.5B is the most feasible high-impact area: rule-based rewards mean no judge is needed, and community repos show GRPO+LoRA running on 8 GB GPUs. The strongest base paper is **One-shot RLVR (NeurIPS 2025)**, whose core experiments use a 1.5B model. Known weaknesses of the area: GRPO's length/std normalization bias (Dr. GRPO), Qwen-specific benchmark contamination that makes "spurious reward" gains questionable, zero-advantage collapse on small models that ignore the format, and small single-seed gains. Preference optimization (SimPO/DPO variants) is runnable but depends on GPT-4-judged AlpacaEval/Arena-Hard, so it is a poor fit with no API budget.

### Cited Findings
**RL for reasoning**
- One-shot RLVR (Wang et al., NeurIPS 2025): RLVR on a single example lifts Qwen2.5-Math-1.5B from 36.0% to 73.6% on MATH500, and the six-benchmark average from 17.6% to 35.7%. Two examples reach 74.8% / 36.6%. It also works on Qwen2.5-Math-7B, Llama-3.2-3B-Instruct and DeepSeek-R1-Distill-Qwen-1.5B with GRPO and PPO. Test accuracy keeps improving after training accuracy saturates ("post-saturation generalization"). The authors attribute gains to the policy-gradient loss, not grokking. Code: https://github.com/ypwang61/One-Shot-RLVR — [arXiv 2504.20571](https://arxiv.org/html/2504.20571v3); [NeurIPS 2025 poster](https://nips.cc/virtual/2025/poster/118838)
- Caveat on One-shot RLVR: the NeurIPS abstract reports the MATH500 gain as only "8.6% improvement beyond format correction". Much of the headline jump is format fixing — [NeurIPS 2025 poster](https://nips.cc/virtual/2025/poster/118838)
- Dr. GRPO ("Understanding R1-Zero-Like Training: A Critical Perspective"): GRPO's per-response length normalization and std normalization create an optimization bias that inflates response length, especially for wrong answers. Dr. GRPO removes both terms. The headline result is 43.3% AIME24 with Qwen2.5-Math-7B. Code: https://github.com/sail-sg/understand-r1-zero (built on the Oat framework) — [arXiv 2503.20783](https://arxiv.org/html/2503.20783v2); [ICML 2025 workshop listing](https://icml.cc/virtual/2025/52393)
- Venue of Dr. GRPO: COLM 2025 is claimed only by a secondary HF discussion post. The arXiv page shows v2 revised on 6 Oct 2025 — [HF discussion](https://huggingface.co/datasets/rl-llm-wiki/knowledge-base/discussions/95); [arXiv](https://arxiv.org/abs/2503.20783)
- Spurious rewards: RLVR with random rewards lifts Qwen2.5-Math-7B on MATH500 by +21.4 points (+24.1 with incorrect labels, +27.1 with majority vote, versus +29.1 with ground truth), but these effects fail on Llama3/OLMo2 — [arXiv 2506.10947 summarized in](https://arxiv.org/html/2507.10532v2)
- The contamination critique: Qwen2.5-Math-7B completes the remaining 40% of MATH-500 problems with 54.6% exact match when given the first 60%. On a leakage-free arithmetic set, spurious-reward gains disappear and only accurate rewards help. v2 of that paper calls contamination the main factor — [arXiv 2507.10532](https://arxiv.org/html/2507.10532v2); also discussed as one of three competing explanations in [arXiv 2610.17824](https://arxiv.org/pdf/2610.17824)
- Consumer-GPU feasibility (community, not peer-reviewed):
  - GRPO+LoRA on Qwen2.5-0.5B on an 8 GB RTX 4060: GSM8K 39.1% → 49.7% in 300 steps — [grpo-lab](https://github.com/gian-g3dai/grpo-lab)
  - Qwen2.5-1.5B GRPO on an 8 GB GPU: GSM8K 58.8% → 70.0% — [Forge](https://github.com/pratyushpad/Forge)
  - SFT/DPO/GRPO on Qwen2.5-0.5B on a single 24 GB GPU — [posttrain-qwen-gsm8k](https://github.com/ymq111/posttrain-qwen-gsm8k)
  - An arXiv study asks whether a "gamer" GPU can train a math reasoning model — [arXiv 2506.08935](https://arxiv.org/pdf/2506.08935)
  - SimpleRL-Zoo recipe repo — [simpleRL-reason](https://github.com/hkust-nlp/simpleRL-reason)
- Known small-model failure modes:
  - Zero-advantage collapse: if no completion in a group matches the required format, every reward is identical, the advantage is zero, and nothing is learned — [Forge](https://github.com/pratyushpad/Forge)
  - Most GRPO compute is spent on generation, and about half of the generations are wasted — [posttrain-qwen-gsm8k](https://github.com/ymq111/posttrain-qwen-gsm8k)
  - Gains are often single-seed and not significant (a +1.44 point GRPO-over-SFT gain at 0.5B with McNemar p≈0.10) — [HF model card](https://huggingface.co/bhatraasim/qwen2.5-0.5b-gsm8k-grpo)

**Preference optimization**
- SimPO (reference-free, length-normalized reward). The authors claim it increases length by only about 5% over DPO on Arena-Hard — [SimPO paper](https://scispace.com/pdf/simpo-simple-preference-optimization-with-a-reference-free-4a89wyxuiy.pdf)
- Critiques of SimPO:
  - QRPO reports that SimPO reduces absolute length but remains "strongly length-biased like DPO" — [arXiv 2507.08068](https://arxiv.org/html/2507.08068)
  - A 2026 paper notes that LMPO "could not reproduce" SimPO's reported results, that Arena-Hard is not length-controlled, and that the largest gains coincide with the longest outputs — [arXiv 2605.27996](https://arxiv.org/pdf/2605.27996)
- DPO's win-rate gains are amplified by response length (Tulu2 7B/13B/70B) — [arXiv 2407.01085](https://arxiv.org/pdf/2407.01085)
- Other variants that target length or token bias:
  - SamPO, which removes DPO's length reliance — [arXiv 2406.10957](https://arxiv.org/pdf/2406.10957)
  - "Earlier tokens contribute more" (ICLR 2025) — [arXiv 2502.14340](https://arxiv.org/pdf/2502.14340)
  - AlphaPO (reward shape) — [arXiv 2501.03884](https://arxiv.org/pdf/2501.03884)
  - SPO (EMNLP 2025 Findings) claims +7% length-controlled win rate over SimPO — [ACL Anthology](https://aclanthology.org/2025.findings-emnlp.300.pdf)

### Inferences
- **Candidate 1, One-shot RLVR (best fit).**
  - Compute: Qwen2.5-Math-1.5B with GRPO, a group size of about 8 and max length of about 1–3k tokens is feasible on 16 GB with LoRA (or full fine-tuning with 8-bit Adam and gradient checkpointing), plus vLLM colocated at low memory utilization. The paper's full fine-tuning setup likely used bigger GPUs, so matching it exactly may need LoRA, which itself is a confound to report. Estimate: about 1–2 days per run on an RTX 2000 Ada for a few hundred steps. Evaluation on MATH500/AIME/AMC/Minerva/OlympiadBench is free with a rule-based checker.
  - Improvement ideas:
    1. Test whether 1-shot gains survive on a leakage-free benchmark, combining the contamination test from arXiv 2507.10532, and on a non-Qwen 1B model (Llama-3.2-1B, or OLMo-2-1B [availability unverified]). This is a sharp, falsifiable question and cheap at 1.5B.
    2. A principled, cheap example-selection score (for example, base-model pass@k variance or gradient alignment) that replaces the paper's historical-variance ranking, which needs a full training run to compute. This would be compared against random-1-shot over multiple seeds.
  - Crowdedness: very high for RLVR overall, but "which example and why, and is it contamination" is still open.
- **Candidate 2, Dr. GRPO.** The repo is solid, but the main recipe is 7B. A 1.5B replication is feasible. Improvement angle: Dr. GRPO plus a fix for zero-advantage groups on small models (adaptive format shaping or dynamic sampling, as in DAPO) studied at 0.5–1.5B with multiple seeds. Risk: DAPO, GSPO, GPG, etc. already cover much of this, so novelty risk is HIGH.
- **Candidate 7, SimPO/DPO variants.** Training is feasible, but the canonical evaluation (AlpacaEval 2 LC, Arena-Hard, MT-Bench) needs GPT-4-class judges. This is a blocker under a zero-API budget. Workarounds such as local judges (Skywork/ArmoRM reward models, or Prometheus-2-7B in 4-bit) are weaker and reviewers may discount them. Only consider this area for a verifiable-reward preference setup (math DPO), or for a pure analysis paper using reward-model scoring. Novelty risk: VERY HIGH (dozens of xPO variants).

### Gaps
- Dr. GRPO's final venue (COLM 2025?) was not verified from a primary source.
- I did not verify the exact GPU setup or wall-clock reported by One-shot RLVR, or whether the repo supports LoRA out of the box.
- No peer-reviewed reproduction of SimPO at 0.5–1.5B scale was found.
- No independent replication of the contamination critique (2507.10532) was found. Its own authors' experiments are the main evidence.

---

## Q3. Which unlearning / merging / data-selection papers have cheap, standardized benchmarks and clear open problems?

### Takeaway
Unlearning is the best non-RL option. TOFU, MUSE and WMDP are standardized and judge-free, and the OpenUnlearning toolkit unifies 13 methods and 16 metrics, so a SimNPO-based project is plug-and-play. The main open problem is whether forgetting is real (relearning attacks, paraphrase and extraction robustness). Merging has a judge-free benchmark (MergeBench), but its smallest models are 2–3B and expert fine-tuning dominates the cost. Data selection has a strong body of "random is nearly as good" critiques, which is an opportunity for careful analysis work but a risk for method papers.

### Cited Findings
**Unlearning**
- SimNPO (NeurIPS 2025) identifies "reference model bias" in NPO and removes the reference model. It is evaluated on TOFU, MUSE and WMDP, plus relearning-attack robustness — [NeurIPS 2025 poster](https://neurips.cc/virtual/2025/poster/118710); [arXiv 2410.07163](https://arxiv.org/html/2410.07163v4)
- OpenUnlearning integrates 13 unlearning algorithms and 16 evaluations across TOFU, MUSE and WMDP, releases 450+ checkpoints, and proposes a meta-evaluation of metric faithfulness and robustness. Its core challenge is "difficulties in reliably measuring whether unlearning has truly occurred". The arXiv page states no venue — [arXiv 2506.12618](https://arxiv.org/pdf/2506.12618); [OpenReview PDF](https://openreview.net/pdf?id=Gy67Zh5X1i)
- OpenUnlearning notes that TOFU reuses training questions, which risks inflated metrics, and evaluates on paraphrases as a result — [arXiv 2506.12618](https://arxiv.org/pdf/2506.12618)
- TOFU uses only one channel (direct QA), so a model can score well by refusing or emitting low-probability tokens even if the knowledge is still recoverable — [K-Bench, arXiv 2609.12808](https://arxiv.org/pdf/2609.12808)
- MUSE argues TOFU is small (0.15M tokens) and conflates verbatim and knowledge unlearning. MUSE uses News and Books corpora — [MUSE, arXiv 2407.06460](https://arxiv.org/html/2407.06460v1)
- Several baselines reach low memorization on MUSE Books but severely damage retain utility — [search-level summary from unlearning literature, e.g. UCD](https://arxiv.org/pdf/2506.12097)
- Recent unlearning work runs TOFU on Llama-3.2-3B and Llama-3.1-8B, and MUSE on Llama-2-7B — [search summary; e.g. arXiv 2510.19422](https://arxiv.org/pdf/2510.19422)

**Merging**
- MergeBench covers 8 base models: Llama-3.2-3B, Llama-3.1-8B, Gemma-2-2B and Gemma-2-9B, each in base and instruct versions. Its domains are instruction following (IFEval), math (GSM8K, MATH), multilingual, coding (HumanEval+, MBPP+) and safety. It compares 8 methods (Model Soup, Task Arithmetic, Fisher, RegMean, TIES, DARE, Consensus TA, Localize-and-Stitch) with no LLM judge. Code: https://github.com/uiuctml/MergeBench — [arXiv 2505.10833](https://arxiv.org/html/2505.10833v4)
- MergeBench findings:
  - Localize-and-Stitch performs best.
  - Merging works better on stronger or larger bases: 8–9B recover over 90% of fine-tuned performance versus about 80% for 2–3B.
  - Small coefficients and sparsification reduce forgetting, while DARE retains base knowledge worse.
  - Validation and tuning time dominates runtime.
  - Multi-task training still wins in-domain.
  - Fisher and Localize-and-Stitch need memory comparable to full fine-tuning.
  - There are no error bars.
  
  — [arXiv 2505.10833](https://arxiv.org/html/2505.10833v4)
- A systematic study finds Task Arithmetic is the only method that reliably gains on LLMs, while interference-aware and subspace methods (TIES etc.) often cause large drops. It notes that earlier positive evaluations used small models or few merges — [arXiv 2511.21437](https://arxiv.org/html/2511.21437v1)
- "What Matters for Model Merging at Scale?" notes that most formal merging studies use small models — [arXiv 2410.03617](https://arxiv.org/pdf/2410.03617)
- A 2026 survey lists open problems: theory of mergeability, scalability, and automated merging — [arXiv 2603.09938](https://arxiv.org/html/2603.09938)

**Data selection**
- LESS claims that selecting 5% of the data via LoRA-gradient influence can beat training on the full dataset for targeted instruction tuning — [arXiv 2402.04333](https://arxiv.org/pdf/2402.04333); [author blog](https://www.cs.princeton.edu/~smalladi/blog/2024/04/04/dataselection)
- Critiques of data selection:
  - At 1M samples on Llama-3-8B, selection methods (including LESS) underperform random selection — [arXiv 2410.09335](https://www.arxiv.org/pdf/2410.09335v2)
  - "Chasing Random": selection strategies are not consistently competitive with random selection, and selection cost often exceeds full fine-tuning cost — [arXiv 2410.15225](https://arxiv.org/pdf/2410.15225)
  - Ivison et al. 2025: most methods do not improve with larger budgets in big pools. RDS+ beats random by about 2 points, and LESS was too expensive to run at the largest scale — [arXiv 2503.01807](https://arxiv.org/pdf/2503.01807)
  - A 2026 critique says targeted-selection papers lack key baselines such as zero-shot — [arXiv 2602.14696](https://arxiv.org/pdf/2602.14696)

### Inferences
- **Candidate 3 + 4, SimNPO on OpenUnlearning (strong second choice).**
  - Compute: TOFU unlearning on a 1B model (e.g., Llama-3.2-1B; OpenUnlearning reportedly provides 1B TOFU-finetuned targets, unverified here) is a few epochs over a few hundred examples, so it takes minutes to an hour per run. Many seeds and ablations are possible on 2 GPUs. MUSE (7B-based in the original) and WMDP (Zephyr-7B in the original) at full scale exceed 16 GB for full fine-tuning, so expect to use 1–3B substitutes or LoRA, and report it.
  - Improvement ideas:
    1. Robustness of SimNPO/NPO forgetting to relearning and paraphrase/extraction attacks at small scale, plus a cheap regularizer, for example a representation-level constraint or a length-normalization variant tuned to resist relearning.
    2. A meta-evaluation question: do OpenUnlearning's metrics rank methods the same way at 1B vs 3B vs 8B? This uses the released checkpoints, so it costs little compute.
  - Crowdedness: medium-high (many NPO variants), but evaluation-robustness papers are well received.
- **Candidate 6, MergeBench.** Merging is cheap, but building experts is not. Options: use the released MergeBench expert checkpoints for Gemma-2-2B / Llama-3.2-3B (merging a 3B model in bf16 on CPU or GPU is feasible; evaluation at 3B fits in 16 GB), or build your own LoRA experts on Qwen2.5-0.5B/1.5B.
  - Improvement ideas:
    1. Explain why TIES/DARE fail on LLMs while Task Arithmetic works (per arXiv 2511.21437), with a cheap diagnostic of mergeability measured before merging.
    2. Replace MergeBench's expensive validation-based coefficient tuning with a data-free coefficient heuristic, since the paper says tuning time dominates.
  - Novelty risk: medium. The risk is that it ends up as only a benchmark study.
- **Candidate 8, LESS.** Running LESS at 0.5–1.5B with LoRA gradients is feasible (gradient features plus a projection store). The open angle is "targeted selection vs strong cheap baselines at small scale". Given the critiques, a new selection method without beating random over multiple seeds would likely be rejected.

### Gaps
- The model list OpenUnlearning supports (whether Llama-3.2-1B TOFU targets are released) was not confirmed from the page.
- The SimNPO repo URL and its state (issues, maintenance) were not retrieved. The arXiv abstract mentions code, likely under the OPTML-Group GitHub, which was not verified.
- The venues of OpenUnlearning, MergeBench, TOFU (COLM 2024?), MUSE (ICLR 2025?), WMDP (ICML 2024?) and LESS (ICML 2024?) were not verified in this session.
- No GitHub issue-level evidence on repo health (open bugs, reproducibility complaints) was collected for any candidate.
- No OpenReview review text was retrieved for any candidate, so the "reviewer-identified weaknesses" are inferred from follow-up papers, not from the reviews themselves.
