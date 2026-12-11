# Novelty check (2026-12-02): query-aware partial refresh of soft-compressed chunks

No paper found doing query-conditioned re-compression of *learned soft* chunk representations with compress-once reuse.

Closest lines (must cite and position against):
- KV-cache reuse with selective recompute: CacheBlend (Yao et al., EuroSys 2025, arXiv 2405.16444); CacheClip (2510.10129); FusionRAG (2601.12904); CoinRAG (2608.07458)
- Query-aware selective recompute of reused KV: QCFuse (2606.05875), ProphetKV (2026), RelaxKV (2609.33503), CacheWeave taxonomy (2611.01735), Budgeted Cache Repair (2610.02233, compares informed vs random repair at equal budget, units = calls/chunks/rows)
- Query visibility audit for KV compression: arXiv 2607.11942 (argues query-agnostic for reuse)
- Soft compression in RAG: two-stage recipe (2609.05152); WWW 2026 "Rethinking soft compression in RAG: a query-conditioned selector perspective" (only seen in a reference list; not verified)
- Query-agnostic KV: KVzip (NeurIPS 2025 oral); RestoreKV (2608.01247)

Positioning: those methods recompute *exact KV tokens* to fix cross-chunk attention, or prune KV. We operate on *learned 15x soft anchors*, and the issue is query-awareness, not cross-chunk attention. Key finding: naive mixing of query-agnostic and query-aware anchors fails at large N -> train/test mismatch -> chunk-level query dropout.
