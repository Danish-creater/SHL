# SHL Conversational Assessment Recommender

A conversational AI agent that helps hiring managers find the right SHL Individual Test Solutions through dialogue.

## Architecture

```
POST /chat  →  Intent Detection  →  BM25 Retrieval  →  Anthropic Claude  →  Validation  →  Response
```

- **FastAPI** — REST API with `/health` and `/chat`
- **BM25 (no external model)** — fast, reliable retrieval over 43 SHL assessments
- **Anthropic Claude (claude-3-5-haiku)** — conversational reasoning, fits 30s timeout
- **Catalog validation** — all returned URLs verified against catalog; hallucinations stripped

## Setup

### 1. Clone & install

```bash
git clone <your-repo>
cd shl-recommender
pip install -r requirements.txt
```

### 2. Set API key

```bash
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
export ANTHROPIC_API_KEY=sk-ant-...
```

### 3. Run locally

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Test

```bash
# Health check
curl http://localhost:8000/health

# Vague query — agent should ask a clarifying question
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "I need an assessment"}]}'

# Java developer query
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Hiring a Java developer who works with stakeholders"},
      {"role": "assistant", "content": "{\"reply\": \"Sure. What seniority level?\", \"recommendations\": [], \"end_of_conversation\": false}"},
      {"role": "user", "content": "Mid-level, around 4 years experience"}
    ]
  }'
```

## API Specification

### GET /health
Returns `{"status": "ok"}` with HTTP 200.

### POST /chat

**Request:**
```json
{
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."},
    {"role": "user", "content": "..."}
  ]
}
```

**Response:**
```json
{
  "reply": "Here are 5 assessments for a mid-level Java developer...",
  "recommendations": [
    {"name": "Java 8 (New)", "url": "https://www.shl.com/...", "test_type": "K"},
    {"name": "OPQ32r", "url": "https://www.shl.com/...", "test_type": "P"}
  ],
  "end_of_conversation": false
}
```

- `recommendations` is `[]` while clarifying or refusing
- `recommendations` has 1–10 items when shortlisting
- `end_of_conversation` is `true` only when complete

## Deploy to Render (Free Tier)

1. Push to GitHub
2. Create a new **Web Service** on [render.com](https://render.com)
3. Set **Build Command**: `pip install -r requirements.txt`
4. Set **Start Command**: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Add environment variable: `ANTHROPIC_API_KEY` = your key
6. Deploy — `/health` will be live within 2 minutes (cold start allowed)

## Project structure

```
shl-recommender/
├── main.py          # FastAPI app, endpoints, LLM orchestration
├── vector_store.py  # BM25 retrieval engine
├── catalog.json     # 43 SHL Individual Test Solutions
├── requirements.txt
├── Procfile         # for Render/Heroku
├── .env.example
└── README.md
```

## Catalog coverage

43 SHL Individual Test Solutions across:
- **Cognitive (A)**: Verify G+, Numerical/Verbal/Inductive/Deductive Reasoning, Interactive variants
- **Personality (P)**: OPQ32, OPQ32r, MQ, PAPI 3
- **Technical (K)**: Java, Python, JavaScript, SQL, C#, C++, React, Angular, Spring, Node.js, AWS, ML
- **Simulations (S)**: Automata Fix, Automata Pro, Call Center Simulation
- **Behavioral (B)**: SJTs, Customer Service Scenarios, Sales Assessment
- **360/Dev (D)**: UCF 360
- **Combined**: Technology Professional 8.0, Graduate 8.0, Contact Center Solutions

## Scoring design

| Criterion | How addressed |
|-----------|---------------|
| Schema compliance | Pydantic models enforce exact schema |
| Catalog-only recommendations | Hard URL validation + name fallback; hallucinations stripped |
| Turn cap ≤8 | Enforced in endpoint |
| Recall@10 | BM25 + keyword boosting retrieves most relevant assessments |
| Behavior probes | Agent clarifies vague queries; refines on constraint change; refuses off-topic |
| Hallucination | Every rec validated against catalog.json before returning |
