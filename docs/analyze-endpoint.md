# `/analyze` — Text Style & Topicality

**Last updated:** 2025-08-14

Analyzes **how** a sentence reads (tone, keywords, topical relevance) and estimates each token’s contribution to the overall sentiment.

> This endpoint does **not** check factual accuracy. For truthfulness, use `/verify`.

---

## 1) Request

**Method:** `POST`  
**URL:** `/analyze`  
**Headers:** `Content-Type: application/json`  

**Body**

```json
{
  "sentence": "I absolutely love the clean design."
}
```

**Rules**  

- `sentence` (string) is required and non-empty.

---

## 2) Response

**200 OK**

```json
{
  "sentence": "I absolutely love the clean design.",
  "sentiment": { "label": "POSITIVE", "scorePct": 98.73 },
  "keywords": ["absolutely", "love", "clean", "design"],
  "dimensions": {
    "absolutely": 61.24,
    "love": 94.92,
    "clean": 72.03,
    "design": 84.51
  },
  "wordImpact": {
    "I": { "impactDelta": 0.12 },
    "absolutely": { "impactDelta": 2.21 },
    "love": { "impactDelta": 5.04 },
    "the": { "impactDelta": -0.04 },
    "clean": { "impactDelta": 0.89 },
    "design": { "impactDelta": 1.62 },
    ".": { "impactDelta": 0.01 }
  }
}
```

**400 Bad Request**

```json
{ "error": "No sentence provided" }
```

---

## 3) Field Semantics

### sentiment

- `label`: POSITIVE or NEGATIVE (binary model).
- `scorePct`: confidence as a percentage of magnitude (0–100). Not a probability of truth.

### keywords

Lowercased tokens deemed most representative (stopwords removed). Order reflects frequency salience.

### dimensions

Zero-shot relevance of the sentence to each keyword (independent scores; 0–100). Higher ≈ stronger topical association. Not correctness.

### wordImpact

Leave-one-out delta on the sentiment score for each token (first 40 tokens considered).  
Positive = pushes sentiment more positive; negative = more negative.

---

## 4) Examples

**Neutral-sounding but factually false claim**  
**Request**

```json
{ "sentence": "The Eiffel Tower is located in Berlin." }
```

**Interpretation**

- High keyword relevance for *eiffel*, *tower*, *berlin*, etc.
- Sentiment may be positive due to declarative, non-negative phrasing.
- No factual check here — use `/verify` for truthfulness.

---

## 5) Notes & Limits

- Designed for short sentences; very long inputs increase latency.
- `wordImpact` caps analysis to 40 tokens for performance.
- Punctuation may appear in `wordImpact` tokens (NLTK tokenization).
- Model choices are configurable via env vars (`SENTIMENT_MODEL`, `ZSC_MODEL`, `KEYWORDS_TOPK`).
