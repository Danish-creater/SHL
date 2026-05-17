# Approach Document — SHL Conversational Assessment Recommender

## System Design

### Architecture Overview

```
User → POST /chat → Intent Detection → BM25 Retrieval → Prompt Assembly
                                                              ↓
Response ← Catalog Validation ← JSON Parse ← Anthropic Claude API
```

The system is **stateless by design** — every `/chat` call carries the full conversation history and the service stores no per-session state. This matches the assignment spec and makes horizontal scaling trivial.

### Retrieval Setup

I chose **BM25** (no external model download required) over sentence-transformers for three reasons:

1. **Reliability** — no HuggingFace/internet dependency at startup; index builds in <100ms
2. **Speed** — BM25 scoring over 43 documents is microsecond-fast, well within the 30s timeout
3. **Explainability** — term-frequency matching on name, description, test type, job levels, and keywords gives predictable, auditable retrieval

The retrieval layer implements **two-pass search**:
- **Pass 1**: Intent-hinted search (e.g., if user mentions "Java", filter to `K/S` types first)
- **Pass 2**: Broad unfiltered search for diversity

Up to 20 candidate assessments are merged and injected into the system prompt as a **CATALOG CONTEXT** block. This grounds the LLM entirely in catalog data — it cannot recommend anything not in the context window.

### Prompt Design

The system prompt enforces:
- **JSON-only output** with a strict schema (`reply`, `recommendations`, `end_of_conversation`)
- **Conversation state machine**: turn 1 for vague queries → ask one question; enough context → recommend; constraint change → refine; off-topic → refuse
- **Hard catalog grounding**: "Every name and URL must be copied EXACTLY from CATALOG CONTEXT"
- **Turn cap awareness**: "By turn 4, provide shortlist if any context exists"

Using **claude-3-5-haiku** (fast, cheap, strong instruction-following) ensures responses comfortably fit the 30-second timeout even on cold-start deployment.

### Agent Design Decisions

| Behavior | Implementation |
|----------|---------------|
| Clarify vague queries | Prompt rule + agent doesn't get recommendations until it has role+level OR role+what-to-assess |
| Recommend 1–10 | JSON schema enforces this; validator caps at 10 |
| Refine mid-conversation | Full conversation history in every request; LLM naturally updates shortlist |
| Compare assessments | Catalog context injected into every call; LLM uses it for comparison |
| Refuse off-topic | Prompt explicitly lists: general HR, legal, non-SHL products, prompt injection |
| Hallucination prevention | Double-layer: (1) catalog injected in context, (2) hard URL/name validation strips any hallucinated entries before returning |

### Catalog

Manually curated 43 **Individual Test Solutions** from the SHL catalog with:
- Name, canonical URL, test type codes (A/B/C/D/K/P/S)
- Remote testing / Adaptive flags
- Job levels, job families
- Rich description (~150–200 chars) for BM25 matching
- Keywords array for boosting

## Evaluation Approach

### Hard Evals (automated)
- Schema compliance tested by pydantic models on every response
- URL validation: every recommendation URL checked against `catalog.json` set
- Turn cap: counter in endpoint returns `end_of_conversation: true` at turn 9+

### Recall@10
BM25 + keyword boost retrieves highly relevant assessments. The two-pass strategy (filtered + broad) ensures the final shortlist covers both the specific type requested and related assessments. For IT roles, technical (K/S) + cognitive (A) tests surface together; for senior/manager roles, personality (P) + situational judgment (B) are boosted.

### Behavior Probes
- **Vague query → no recs on turn 1**: Prompt instruction + intent detection
- **Off-topic refused**: Explicit prompt rule; empty recommendations returned
- **Edits honored**: Full history in every request; LLM sees prior shortlist and updates it
- **Hallucination %**: Catalog validation layer ensures 0% hallucinated URLs reach the client

## What Didn't Work / Trade-offs

**Sentence-transformers**: Initially planned but the environment blocks `huggingface.co` and the 30s timeout is risky for model loading. BM25 is simpler and sufficient for 43 documents.

**State on server**: Considered session caching for catalog context but stateless is simpler, cheaper, and meets the spec.

**LLM model**: Haiku vs. Sonnet — Haiku is 5× faster (critical for 30s timeout) and sufficiently strong for structured JSON output with a well-designed prompt.

## AI Tools Used

- Claude (Anthropic) for code assistance and prompt iteration
- All design decisions, architecture, and implementation were made and understood by the author
