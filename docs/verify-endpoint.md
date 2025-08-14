# `/verify` — Claim Factuality (Wikipedia + MNLI)

**Last updated:** 2025-08-14

Checks whether a short **claim** is **supported**, **contradicted**, or **unknown** using:  

1) Wikipedia summary sentences (evidence retrieval), and  
2) An MNLI model (entailment/contradiction/neutral).

> Requires a compliant `WIKI_USER_AGENT` in `.env`.

---

## 1) Request

**Method:** `POST`  
**URL:** `/verify`  
**Headers:** `Content-Type: application/json`

**Body**

```json
{
  "claim": "The Eiffel Tower is located in Berlin.",
  "entity": "Eiffel Tower"
}
```

**Rules**

- `claim` is required, non-empty string.
- `entity` is optional; improves accuracy by pointing to the right page.

---

## 2) Response

**200 OK**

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

**Possible status values**

- **supported** — at least one evidence sentence entails the claim.
- **contradicted** — otherwise, at least one evidence sentence contradicts it.
- **unknown** — neither entailment nor contradiction found (or no page/evidence).

**400 Bad Request**

```json
{ "error": "No claim provided" }
```

---

## 3) How it works (brief)

- Retrieves a few sentences from the Wikipedia page (either from `entity` or a simple title guess from the `claim`).
- Runs an MNLI model (`NLI_MODEL`, default `facebook/bart-large-mnli`) to compare each sentence (premise) against the claim (hypothesis).
- Aggregates labels → decides supported / contradicted / unknown.
- The `scores` are simple proportions of labels across evidence.

---

## 4) Examples

### A) Supported

```json
{ "claim": "The Eiffel Tower is in Paris, France.", "entity": "Eiffel Tower" }
```

→ status: `"supported"`

### B) Contradicted

```json
{ "claim": "The Eiffel Tower is located in Berlin.", "entity": "Eiffel Tower" }
```

→ status: `"contradicted"`

### C) Unknown

```json
{ "claim": "Xyz is the tallest tree on Mars.", "entity": "Xyz" }
```

→ status: `"unknown"` (no suitable page/evidence)

**cURL**

```bash
curl -s -X POST http://localhost:5000/verify \
  -H "Content-Type: application/json" \
  -d '{"claim":"The Eiffel Tower is located in Berlin.","entity":"Eiffel Tower"}' | jq
```

---

## 5) Configuration

- `WIKI_USER_AGENT` (required) — e.g. `TextAnalysisAPI/1.0 (contact: you@example.com)`
- `WIKI_LANG` (default: `en`) — Wikipedia language.
- `NLI_MODEL` (default: `facebook/bart-large-mnli`) — MNLI-compatible model.

---

## 6) Notes & Limits

- Short, single-sentence claims work best. Long, multi-fact paragraphs may yield mixed evidence.
- Evidence is sourced from Wikipedia summaries only (fast, but limited). Consider expanding retrieval if you need broader coverage.
- `scores` are not probabilities; they’re proportions over examined evidence.
- Network access to Wikipedia is required (unless you implement a cache or mirror).
- For structured checks (e.g., “located in”), querying Wikidata properties can be more precise; this endpoint sticks to a lightweight text+NLI approach.
