# scripts/bootstrap_nltk.py
import os
import nltk

NLTK_DATA = os.environ.get("NLTK_DATA", "./nltk_data")
os.makedirs(NLTK_DATA, exist_ok=True)

# make sure our target path is first
if NLTK_DATA not in nltk.data.path:
    nltk.data.path.insert(0, NLTK_DATA)


def have(resource: str) -> bool:
    try:
        nltk.data.find(resource)
        return True
    except LookupError:
        return False


def ensure_pkg(pkg: str):
    print(f"[bootstrap_nltk] ensuring {pkg} in {NLTK_DATA}")
    ok = False
    if pkg == "punkt":
        ok = have("tokenizers/punkt")
    elif pkg == "punkt_tab":
        ok = have("tokenizers/punkt_tab")
    elif pkg == "stopwords":
        ok = have("corpora/stopwords")
    else:
        ok = have(pkg)

    if ok:
        print(f"[bootstrap_nltk] {pkg} already present")
        return

    print(f"[bootstrap_nltk] downloading {pkg} -> {NLTK_DATA}")
    # Some older NLTK dists don’t know 'punkt_tab' — download best-effort.
    try:
        nltk.download(pkg, download_dir=NLTK_DATA, quiet=True)
    except Exception as e:
        print(f"[bootstrap_nltk] WARN: download({pkg}) failed: {e}")


# Core resources for this project
for pkg in ("punkt", "punkt_tab", "stopwords"):
    ensure_pkg(pkg)

print("[bootstrap_nltk] done. nltk.data.path =", nltk.data.path)
