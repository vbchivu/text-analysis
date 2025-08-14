import os
import re
import logging
from typing import Dict, List
from collections import Counter

from flask import Flask, request, jsonify
from flask_cors import CORS

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from transformers import pipeline
import torch
import wikipediaapi

# ---------- logging ----------
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("analyzer")

# ---------- NLTK setup ----------
for candidate in [os.getenv("NLTK_DATA"), "./nltk_data"]:
    if candidate and os.path.isdir(candidate):
        nltk.data.path.insert(0, candidate)


def _ensure_nltk():
    # punkt
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")
    # punkt_tab (best-effort; ignore if unavailable)
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        try:
            nltk.download("punkt_tab")
        except Exception:
            pass
    # stopwords
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords")


_ensure_nltk()
STOP_WORDS = set(stopwords.words("english"))

# ---------- lazy pipelines ----------
_SENTIMENT = None
_CLASSIFIER = None
_NLI = None
_WIKI = None


def _device_arg():
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_sentiment():
    global _SENTIMENT
    if _SENTIMENT is None:
        _SENTIMENT = pipeline(
            task="sentiment-analysis",
            model=os.getenv(
                "SENTIMENT_MODEL", "distilbert-base-uncased-finetuned-sst-2-english"
            ),
            device=_device_arg(),
        )
    return _SENTIMENT


def get_classifier():
    global _CLASSIFIER
    if _CLASSIFIER is None:
        _CLASSIFIER = pipeline(
            task="zero-shot-classification",
            model=os.getenv("ZSC_MODEL", "facebook/bart-large-mnli"),
            device=_device_arg(),
        )
    return _CLASSIFIER


def get_nli():
    global _NLI
    if _NLI is None:
        _NLI = pipeline(
            task="text-classification",
            model=os.getenv("NLI_MODEL", "facebook/bart-large-mnli"),
            device=_device_arg(),
        )
    return _NLI


def get_wiki():
    global _WIKI
    if _WIKI is None:
        ua = os.getenv(
            "WIKI_USER_AGENT", "TextAnalysisAPI/1.0 (contact: admin@example.com)"
        )
        lang = os.getenv("WIKI_LANG", "en")
        _WIKI = wikipediaapi.Wikipedia(language=lang, user_agent=ua)
    return _WIKI


# ---------- NLP helpers ----------
def tokenize(text: str) -> List[str]:
    return word_tokenize(text)


def extract_keywords(tokens: List[str], top_k: int = 10) -> List[str]:
    cleaned = [
        t.lower()
        for t in tokens
        if t.isalpha() and len(t) >= 3 and t.lower() not in STOP_WORDS
    ]
    if not cleaned:
        return []
    freq = Counter(cleaned)
    unique_in_order = list(dict.fromkeys(cleaned))
    unique_in_order.sort(key=lambda x: -freq[x])
    return unique_in_order[:top_k]


def signed_sentiment_score(text: str) -> float:
    res = get_sentiment()(text, truncation=True)[0]
    label = res["label"].upper()
    score = float(res["score"])
    return score if "POS" in label else -score


def leave_one_out_importance(
    tokens: List[str], max_tokens: int = 40
) -> Dict[str, Dict[str, float]]:
    toks = tokens[:max_tokens]
    base = signed_sentiment_score(" ".join(toks))
    impacts: Dict[str, Dict[str, float]] = {}
    for i, tok in enumerate(toks):
        if not tok.strip():
            continue
        without = " ".join(t for j, t in enumerate(toks) if j != i)
        delta = base - signed_sentiment_score(without)
        impacts[tok] = {"impactDelta": round(delta * 100.0, 2)}
    return impacts


# ---------- Wikipedia + NLI ----------
_CAP_SPAN_RE = re.compile(r"(?:[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)+|[A-Z][\w'-]+)")


def _guess_wikipedia_title_from_claim(tokens: List[str]) -> str | None:
    text = " ".join(tokens)
    spans = _CAP_SPAN_RE.findall(text)
    if not spans:
        return None
    spans.sort(key=lambda s: (len(s.split()) >= 2, len(s)), reverse=True)
    return spans[0]


def _wiki_sentences(title: str, max_sents: int = 6) -> List[str]:
    try:
        page = get_wiki().page(title)
    except Exception as e:
        logger.warning("Wikipedia fetch failed for '%s': %s", title, e)
        return []
    if not page.exists():
        return []
    summary = page.summary or ""
    try:
        sents = nltk.sent_tokenize(summary)
    except LookupError:
        sents = [s.strip() for s in summary.split(". ") if s.strip()]
    out: List[str] = []
    for s in sents:
        s = s.strip()
        if s and len(s) > 5:
            out.append(s)
        if len(out) >= max_sents:
            break
    return out


def _nli_predict_label(premise: str, hypothesis: str) -> str:
    """
    Normalize transformers pipeline outputs across versions:
    - dict {'label','score'}
    - [ {'label','score'}, ... ]
    - [ [ {'label','score'}, ... ] ] (when return_all_scores=True)
    """
    clf = get_nli()
    out = clf({"text": premise, "text_pair": hypothesis}, truncation=True)
    if isinstance(out, dict) and "label" in out:
        return out["label"].upper()
    if isinstance(out, list) and out:
        first = out[0]
        if isinstance(first, dict) and "label" in first:
            return (
                max(out, key=lambda d: d.get("score", 0.0))
                .get("label", "NEUTRAL")
                .upper()
            )
        if isinstance(first, list) and first and isinstance(first[0], dict):
            return (
                max(first, key=lambda d: d.get("score", 0.0))
                .get("label", "NEUTRAL")
                .upper()
            )
    return "NEUTRAL"


def fact_check_claim(claim: str, entity_hint: str | None = None, max_evidence: int = 6):
    tokens = tokenize(claim)
    title = (entity_hint or _guess_wikipedia_title_from_claim(tokens) or "").strip()
    if not title:
        return {
            "claim": claim,
            "entityUsed": None,
            "status": "unknown",
            "scores": {"entailment": 0.0, "contradiction": 0.0, "neutral": 1.0},
            "evidence": [],
        }

    evidence_sents = _wiki_sentences(title, max_sents=max_evidence)
    if not evidence_sents:
        return {
            "claim": claim,
            "entityUsed": title,
            "status": "unknown",
            "scores": {"entailment": 0.0, "contradiction": 0.0, "neutral": 1.0},
            "evidence": [],
        }

    counts = {"ENTAILMENT": 0, "CONTRADICTION": 0, "NEUTRAL": 0}
    verdicts = []
    for prem in evidence_sents:
        label = _nli_predict_label(prem, claim)
        counts[label] = counts.get(label, 0) + 1
        verdicts.append(
            {"sentence": prem, "label": label, "source": f"Wikipedia:{title}"}
        )

    if counts["ENTAILMENT"] > 0:
        status = "supported"
    elif counts["CONTRADICTION"] > 0:
        status = "contradicted"
    else:
        status = "unknown"

    total = max(1, sum(counts.values()))
    scores = {
        "entailment": round(counts["ENTAILMENT"] / total, 2),
        "contradiction": round(counts["CONTRADICTION"] / total, 2),
        "neutral": round(counts["NEUTRAL"] / total, 2),
    }
    verdicts.sort(
        key=lambda v: {"CONTRADICTION": 2, "ENTAILMENT": 1, "NEUTRAL": 0}[v["label"]],
        reverse=True,
    )
    return {
        "claim": claim,
        "entityUsed": title,
        "status": status,
        "scores": scores,
        "evidence": verdicts[:3],
    }


# ---------- Flask ----------
def create_app() -> Flask:
    app = Flask(__name__)
    CORS(app, resources={r"/*": {"origins": os.getenv("CORS_ORIGINS", "*")}})

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok"}), 200

    @app.route("/analyze", methods=["POST"])
    def analyze_sentence():
        try:
            payload = request.get_json(silent=True) or {}
            sentence = str(payload.get("sentence", "")).strip()
            if not sentence:
                return jsonify({"error": "No sentence provided"}), 400

            tokens = tokenize(sentence)
            keywords = extract_keywords(
                tokens, top_k=int(os.getenv("KEYWORDS_TOPK", "8"))
            )

            signed_score = signed_sentiment_score(sentence)
            sentiment = {
                "label": "POSITIVE" if signed_score >= 0 else "NEGATIVE",
                "scorePct": round(abs(signed_score) * 100.0, 2),
            }

            dimensions = {}
            if keywords:
                zsc = get_classifier()(
                    sequences=sentence,
                    candidate_labels=keywords,
                    multi_label=True,
                    truncation=True,
                )
                dimensions = {
                    label: round(float(score) * 100.0, 2)
                    for label, score in zip(zsc["labels"], zsc["scores"])
                }

            word_impact = leave_one_out_importance(tokens)

            return (
                jsonify(
                    {
                        "sentence": sentence,
                        "sentiment": sentiment,
                        "keywords": keywords,
                        "dimensions": dimensions,
                        "wordImpact": word_impact,
                    }
                ),
                200,
            )
        except Exception:
            logger.exception("Unhandled error in /analyze")
            return jsonify({"error": "Internal server error"}), 500

    @app.route("/verify", methods=["POST"])
    def verify_claim():
        try:
            payload = request.get_json(silent=True) or {}
            claim = str(payload.get("claim", "")).strip()
            entity = payload.get("entity") or payload.get("title")
            if not claim:
                return jsonify({"error": "No claim provided"}), 400
            result = fact_check_claim(claim, entity_hint=entity)
            return jsonify(result), 200
        except Exception:
            logger.exception("Unhandled error in /verify")
            return jsonify({"error": "Internal server error"}), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", "5000")),
        debug=bool(os.getenv("FLASK_DEBUG", "0") == "1"),
    )
