# Text Analysis API

Flask API with two endpoints:

- `/analyze` — text tone, keywords, topical relevance (zero-shot), token impact  
- `/verify` — factuality via Wikipedia evidence + MNLI (entail / contradict / neutral)

Runs locally and in Docker (CPU/GPU). WSL2-friendly.  
`/analyze` is not a truth checker. Use `/verify` for factuality.

---

## Table of Contents

- Overview
- Repository Layout
- Quick Start
  - Local
  - Docker (CPU)
  - Docker (GPU: WSL2/Linux + NVIDIA)
- Configuration (.env)
- NLTK Data Strategy
- API Reference
  - GET /health
  - POST /analyze
  - POST /verify
- Testing
- Performance Tips
- Production Notes
- Troubleshooting

---

## Overview

**Goal**: Provide fast, useful text analytics and an optional factuality check.  
**Tech**: Flask, Transformers (HF), NLTK, Wikipedia API.  
**Device**: Auto-detects CUDA or Apple MPS; otherwise CPU.

---

## Repository Layout

```
sentiment-analysis/
├─ app.py
├─ requirements.txt
├─ docker-compose.yml
├─ Dockerfile.cpu
├─ Dockerfile.gpu
├─ scripts/
│  ├─ bootstrap_nltk.py
│  ├─ setup_local.sh
│  └─ run_local.sh
├─ tests/
│  ├─ test_api.py
│  └─ test_nltk.py
├─ .env.example
├─ .env              # your local config (not committed)
└─ nltk_data/        # created by bootstrap (optional to commit)
```

> If you previously had `punkt/punkt/...`, remove it or move contents to `./nltk_data/tokenizers/punkt/...` (including `PY3/`).

---

## Quick Start

### Local

**Configure:**

```bash
cp .env.example .env
# Edit .env, at minimum set WIKI_USER_AGENT
```

**Setup & run:**

```bash
./scripts/setup_local.sh
./scripts/run_local.sh
# App: http://localhost:${PORT:-5000}
```

**Smoke tests:**

```bash
curl -s http://localhost:5000/health
curl -s -X POST http://localhost:5000/analyze -H "Content-Type: application/json" \
  -d '{"sentence":"I love clean design."}'
curl -s -X POST http://localhost:5000/verify -H "Content-Type: application/json" \
  -d '{"claim":"The Eiffel Tower is located in Berlin.","entity":"Eiffel Tower"}'
```

---

### Docker (CPU)

```bash
docker compose --profile cpu up --build
# App: http://localhost:${PORT:-5000}
```

---

### Docker (GPU: WSL2/Linux + NVIDIA)

**Prereqs**: NVIDIA drivers + NVIDIA Container Toolkit (`nvidia-smi` must work).

```bash
docker compose --profile gpu up --build
# or:
# docker build -t sentiment-app:gpu -f Dockerfile.gpu .
# docker run --gpus all -p 5000:5000 sentiment-app:gpu
```

> Both images bake NLTK data at build time and run with gunicorn.

---

## Configuration (.env)

Use `.env` (or environment variables) to configure the app.

```ini
# Server
PORT=5000
FLASK_DEBUG=1
LOG_LEVEL=INFO
CORS_ORIGINS=*

# Models
SENTIMENT_MODEL=distilbert-base-uncased-finetuned-sst-2-english
ZSC_MODEL=facebook/bart-large-mnli
NLI_MODEL=facebook/bart-large-mnli
KEYWORDS_TOPK=8

# NLTK
NLTK_DATA=./nltk_data

# Wikipedia (required for /verify)
WIKI_USER_AGENT=TextAnalysisAPI/1.0 (contact: you@example.com)
WIKI_LANG=en

# Hugging Face cache (optional)
HF_HOME=.cache/huggingface
# TRANSFORMERS_CACHE=
```

> Important: Wikipedia requires a descriptive `WIKI_USER_AGENT` per their policy.

---

## NLTK Data Strategy

- **Local**: `./scripts/setup_local.sh` runs `scripts/bootstrap_nltk.py` to ensure `punkt`, `punkt_tab`, and `stopwords` in `./nltk_data`.
- **Docker**: Dockerfiles run the same bootstrap at build time into `/usr/local/nltk_data`; containers run offline.
- **Vendoring (optional)**: If you need offline dev, vendor under `./nltk_data/tokenizers/punkt/...` (including `PY3/`). Avoid nonstandard `punkt/punkt/...`.

---

## API Reference

### GET `/health`

**Response:**

```json
{ "status": "ok" }
```

---

### POST `/analyze`

Analyzes how a sentence reads: sentiment, keywords, topical relevance to those keywords (zero-shot), and token-level impact on sentiment.  
Not a truth checker — see `/verify` for factuality.

**Request:**

```json
{ "sentence": "I absolutely love the clean design." }
```

**Response (example):**

```json
{
  "sentence": "I absolutely love the clean design.",
  "sentiment": { "label": "POSITIVE", "scorePct": 98.73 },
  "keywords": ["absolutely", "love", "clean", "design"],
  "dimensions": {
    "love": 94.92,
    "design": 84.51,
    "clean": 72.03,
    "absolutely": 61.24
  },
  "wordImpact": {
    "love": { "impactDelta": 5.04 },
    "clean": { "impactDelta": 0.89 }
  }
}
```

**Errors:**

```json
{ "error": "No sentence provided" }   // 400
```

**Notes:**

- `sentiment`: binary POSITIVE/NEGATIVE magnitude (%)
- `keywords`: lowercased salient tokens (stopwords removed)
- `dimensions`: zero-shot relevance to each keyword (independent %, higher ≈ more topical)
- `wordImpact`: leave-one-out delta on sentiment per token (first 40 tokens)

---

### POST `/verify`

Checks a short claim against Wikipedia summary sentences with an MNLI model to decide supported / contradicted / unknown.

**Request:**

```json
{
  "claim": "The Eiffel Tower is located in Berlin.",
  "entity": "Eiffel Tower"
}
```

**Response (example):**

```json
{
  "claim": "The Eiffel Tower is located in Berlin.",
  "entityUsed": "Eiffel Tower",
  "status": "contradicted",
  "scores": { "entailment": 0.0, "contradiction": 1.0, "neutral": 0.0 },
  "evidence": [
    {
      "sentence": "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France.",
      "label": "CONTRADICTION",
      "source": "Wikipedia:Eiffel Tower"
    }
  ]
}
```

**Errors:**

```json
{ "error": "No claim provided" }   // 400
```

**Notes:**

- Requires `WIKI_USER_AGENT`
- `scores` are proportions over examined evidence, not probabilities
- Limited to Wikipedia summaries for speed; consider expanding retrieval if needed

---

## Testing

Install and run:

```bash
pip install pytest
pytest -q
```

Covers:

- NLTK availability (punkt, stopwords)
- Tokenizer sanity
- `/health` and `/analyze` contracts

---

## Performance Tips

- First request loads models (cold start)
- Lower `KEYWORDS_TOPK` to reduce `/analyze` latency
- Swap to smaller models for development
- GPU (CUDA/MPS) used automatically if available

---

## Production Notes

- Use gunicorn (Docker images already do)
- Restrict `CORS_ORIGINS`
- Set `FLASK_DEBUG=0`
- Add logging/monitoring as needed (and rate limiting if public)

---

## Troubleshooting

- **Wikipedia UA error**: Set a valid `WIKI_USER_AGENT` in `.env`
- **punkt not found**: Re-run `./scripts/setup_local.sh` or `python scripts/bootstrap_nltk.py`; check `NLTK_DATA`
- **Port busy**: Change `PORT` in `.env`
- **GPU not detected in container**: Ensure NVIDIA toolkit on host; run with `--gpus all` / GPU profile; check `nvidia-smi`
