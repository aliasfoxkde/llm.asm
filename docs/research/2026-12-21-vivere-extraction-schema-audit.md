# E-01: Audit VIVERE current extraction schema and pipeline

**Completed:** 2026-12-21
**Task:** E-01 from Phase E (VIVERE and knowledge transfer)
**Prerequisite:** None

## Objective

Audit VIVERE current extraction schema and pipeline to create a current code map with no assumptions from prior notes.

## VIVERE repository location

**Path:** `/nas/Temp/repos/VIVERE`
**Repository:** https://github.com/aliasfoxkde/VIVERE
**Status:** Private repository; community access blocked

## Current extraction schema

### Core modules

**`src/vivere/engram.py`** — Engram-style conditional memory
- Deterministic hashed n-gram lookup
- Addresses are pure function of `input_ids` (precomputable)
- Host-RAM offload, mmap tables, prefetch viable
- Gates start near closed (sigmoid, `gate_init=-4.0`)
- Export/import: one float16 array per (order, head)

**`src/vivere/hashing.py`** — Deterministic hash addressing
- Configuration-locked hash for exact-memory misses
- Polynomial roll hash: `state = (state * multiplier + token_id + (position + 1) * 97) % modulus`
- Per-order row counts from shared `HashMemoryConfig`
- Multi-head support (0 ≤ head < config.heads)

**`src/vivere/config.py`** — HashMemoryConfig
- Single addressing source of truth
- Orders, heads, per-order row counts
- Modulus and multiplier for hash

### Extraction pipeline

**Architecture (from README):**
```
prompts + extraction tasks → capture (extract reusable knowledge)
donor model → inference and extraction → capture
capture → artifacts (provenance cards, vectors, claims, manifests)
artifacts → fabric (metadata, semantic, graph indexes)
fabric → application (retrieve at application time)
fabric → training (optional training inputs)
```

**Memory path (from ARCHITECTURE.md):**
```
recipient token IDs
  → longest exact trigram/bigram lookup
    → correct or controlled value binding
      → VIVERE card ID + row coefficients
        → reconstructed early and late 32D vectors
          → recurrent memory injection

miss
  → deterministic hash address
    → trainable recipient hash memory
```

### Key components

**Dendritron path:**
- Two physical blocks, each visited twice
- Records: selected experts, signed routing weights, nonlinear branches
- Exact, hash, and definition reads
- Early, late, hash, and definition gates
- Recurrent relative state change
- Active conditional parameter fraction

**Sparse output:**
- Vocabulary head selects 2 of 16 clusters
- Computes exact scores only for tokens in those clusters
- Activates 12.5% of vocabulary clusters per token

**Falsification view:**
- `POST /api/compare` holds checkpoint and input fixed
- Evaluates: correct memory, shuffled binding, semantic-opposite, scale-matched random, zero values, hash fallback
- Reports: full-vocabulary target probability, NLL, rank, hidden-state cosine, JSD, exact value row/card

## Extraction experiment plan

**Historical hypothesis plan:** `docs/knowledge/extraction/VIVERE_EXPERIMENT_PLAN.md`

**Core question:** Can VIVERE frozen knowledge transfer improve a student model beyond what the model's own training already provides?

**Value proposition:**
1. Cross-architecture transfer (Qwen→Mamba)
2. Different knowledge injection (domain-specific text)
3. Cross-tokenizer transfer (incompatible tokenizers)

**Historical results:** Qwen3.5-4B→Falcon-H1/Supra2 did not show expected transfer improvement. Treat as null results, not evidence VIVERE is broken.

**Experiments:**
1. Qwen3.5-4B → Qwen3.5-0.8B (same generation, 5× compression) — HIGH priority
2. Qwen3.5-2B → Qwen3.5-0.8B (same generation, 2.5× compression) — MEDIUM priority
3. Cross-architecture: Qwen3.5-4B → Falcon-H1-100M — historical candidate
4. Xiaomi MiMo-V2.6-Pro-RL — venue unresolved

## Current implementation status

**From FABRIC_ROADMAP.md:** 35-phase implementation inventory
- 22 CPU-verified
- 10 scaffolding-only
- 3 GPU/external-pending
- No qualifying positive efficacy result

**Runtime boundary:**
- Console ships no Qwen checkpoint
- Loads: 532,639-parameter recipient checkpoint, 2,000-row VIVERE phrase bank, 5,000-row frozen definition bank
- Deterministic address/value corruption controls
- Static web interface and dependency-light local HTTP server

## Integration model for llm.asm

**From `docs/research/2026-12-engram-vivere-transfer.md`:**

VIVERE is an optional upstream knowledge-extraction and synthesis producer. llm.asm should not link to VIVERE at build time. Define a stable interchange contract:

- VIVERE exports provenance-bearing normalized claims, evidence references, confidence, entities/relations, contradictions and source model metadata
- Offline trainer converts those records into target-tokenizer-aligned prompts, expected outputs, teacher logits/hidden-state targets
- Qwen4-specific trainer learns a Qwen4-compatible Engram or auxiliary table
- llm.asm loads only a validated, signed/hashed, architecture-compatible runtime artifact

**Key distinction:** VIVERE's extracted fact records are not Engram rows. Engram's hash/indexing and value representations are trained components. Integration is via training examples and teacher signals, not direct database insertion.

## Gaps and limitations

**Current gaps:**
- No pinned revisions for VIVERE artifacts in llm.asm research docs
- No license documentation for VIVERE extraction outputs
- No benchmark environments consistently documented
- No provenance records (training data, base model revision, extraction recipe)
- Historical experiments show null results; no qualifying positive efficacy result

**Implications:**
- Cannot reproduce exact VIVERE artifacts without pinned revisions
- Cannot verify license compatibility for redistribution
- Cannot compare extraction results across experiments without matched environments
- Cannot trace extraction lineage to donor model

## Evidence

- VIVERE repository: `/nas/Temp/repos/VIVERE`
- Existing research: `docs/research/2026-12-engram-vivere-retrieval-optimization.md`
- Existing research: `docs/research/2026-12-engram-vivere-transfer.md`
- VIVERE docs: `docs/knowledge/architecture/ARCHITECTURE.md`
- VIVERE docs: `docs/knowledge/extraction/VIVERE_EXPERIMENT_PLAN.md`
- VIVERE docs: `docs/knowledge/fabric/FABRIC_ROADMAP.md`

## Limitations

- **No pinned revisions:** This audit documents existing VIVERE code, not new downloads
- **No license verification:** Licenses not checked in this task
- **No benchmark reproduction:** Historical results are null; no positive efficacy established
- **No provenance tracing:** Extraction data and recipes not documented in llm.asm

## Next task

E-02: Define versioned claim/evidence export schema (requires E-01)
