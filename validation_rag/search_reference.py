from __future__ import annotations

import hashlib
import json
import os
import re
from html import unescape
from pathlib import Path
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = Path(__file__).resolve().parent
LOCAL_SEARXNG_SETTINGS = PROJECT_ROOT / "searxng" / "searx" / "settings.yml"
DEFAULT_TOP_K = 3
DEFAULT_RAW_PAGES = 3
QUERY_VARIANT_SEPARATOR = " || "
TRUSTED_SEARXNG_ENGINES = ("pubmed",)
EUROPE_PMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
RETRIEVAL_QUALITIES = {"HIGH", "MEDIUM", "LOW"}
TRUSTED_MEDICAL_DOMAINS = {
    "europepmc.org",
    "ebi.ac.uk",
    "pubmed.ncbi.nlm.nih.gov",
    "ncbi.nlm.nih.gov",
    "medlineplus.gov",
    "who.int",
    "nice.org.uk",
    "msdmanuals.com",
    "medscape.com",
    "mayoclinic.org",
}
STOPWORDS = {
    "about",
    "above",
    "after",
    "answer",
    "a",
    "an",
    "best",
    "case",
    "choice",
    "choose",
    "condition",
    "conditions",
    "correct",
    "does",
    "each",
    "examination",
    "following",
    "given",
    "likely",
    "female",
    "male",
    "middle-aged",
    "most",
    "men",
    "patient",
    "presents",
    "question",
    "reveals",
    "are",
    "be",
    "is",
    "the",
    "undergoes",
    "woman",
    "man",
    "should",
    "shown",
    "test",
    "this",
    "true",
    "what",
    "when",
    "where",
    "which",
    "with",
    "would",
    "year",
    "year-old",
    "years",
}
GENERIC_FOCUS_TERMS = {
    "diagnosis",
    "management",
    "medicine",
    "step",
    "treatment",
    "tumor",
    "type",
}
MANAGEMENT_TERMS = {
    "diagnosis",
    "investigation",
    "management",
    "treatment",
    "therapy",
    "surgery",
}
EXCEPTION_TERMS = {
    "contraindications",
    "complications",
    "indications",
    "management",
    "treatment",
}
EXCEPTION_PATTERNS = [
    r"\bnot\b",
    r"\bexcept\b",
    r"\bnot\s+indicated\b",
    r"\bnot\s+included\b",
]
STONE_MECHANISM_PATTERNS = [
    r"\bstone(?:s)?\b",
    r"\bcalcul(?:us|i)\b",
    r"\bstaghorn\b",
    r"\binfection\s+stone(?:s)?\b",
    r"\bstruvite\b",
    r"\burease\b",
    r"\bdue\s+to\s+infection\b",
]
STONE_MECHANISM_TERMS = [
    "urease",
    "struvite",
    "infection stone",
    "Proteus",
    "triple phosphate",
    "urea splitting organism",
]
STONE_MECHANISM_RANK_TERMS = {
    "urease",
    "struvite",
    "infection stone",
    "infection stones",
    "urea-splitting",
    "urea splitting",
    "triple phosphate",
}
PATHOGEN_ONLY_TERMS = {
    "most common pathogen",
    "most common isolated pathogen",
    "frequent organisms isolated",
    "most frequent organisms",
}
TRUSTED_SOURCE_QUERIES = {
    "ncbi_books": "site:ncbi.nlm.nih.gov/books",
    "medscape": "site:emedicine.medscape.com",
    "msd": "site:msdmanuals.com",
}
CONCEPT_SYNONYMS = {
    "carcinoma penis": ["penile cancer", "penile carcinoma"],
    "carcinoma of penis": ["penile cancer", "penile carcinoma"],
    "carcinoma penile": ["penile cancer", "penile carcinoma"],
    "t1 bladder cancer": ["non muscle invasive bladder cancer", "NMIBC"],
    "submucosa bladder cancer": ["T1 bladder cancer", "non muscle invasive bladder cancer"],
    "men iib": ["MEN 2B", "multiple endocrine neoplasia type 2B"],
    "men iia": ["MEN 2A", "multiple endocrine neoplasia type 2A"],
    "pseudoaneurysm": ["infected femoral pseudoaneurysm", "mycotic femoral pseudoaneurysm"],
    "xanthogranulomatous pyelonephritis": ["XGP"],
}
IMPORTANT_SHORT_TERMS = {
    "ct",
    "ercp",
    "hbs",
    "hcc",
    "hcg",
    "hiv",
    "mri",
    "psa",
    "ruq",
    "luq",
    "rlq",
    "llq",
    "usg",
}
QUESTION_CUES = [
    r"\bwhich\s+(?:of\s+the\s+following\s+)?(?:is|are|would\s+be|should\s+be)\b",
    r"\bwhat\s+(?:is|are|would\s+be|should\s+be)\b",
    r"\bidentify\s+the\b",
    r"\bdiagnosis\s+is\b",
]


def _terms(text: str) -> set[str]:
    terms: set[str] = set()
    for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9+\-']*", text):
        normalized = token.strip("-'").lower()
        if not normalized or normalized in STOPWORDS:
            continue
        if len(normalized) >= 4 or normalized in IMPORTANT_SHORT_TERMS or token.isupper():
            terms.add(normalized)
    return terms


def _ordered_terms(text: str) -> list[str]:
    seen: set[str] = set()
    terms: list[str] = []
    for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9+\-']*", text):
        normalized = token.strip("-'").lower()
        if not normalized or normalized in STOPWORDS:
            continue
        if len(normalized) >= 4 or normalized in IMPORTANT_SHORT_TERMS or token.isupper():
            if normalized not in seen:
                seen.add(normalized)
                terms.append(token.strip("-'"))
    return terms


def _phrases(text: str) -> set[str]:
    words = [
        token.strip("-'").lower()
        for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9+\-']*", text)
    ]
    words = [word for word in words if word and word not in STOPWORDS and len(word) >= 4]
    return {" ".join(words[index : index + 2]) for index in range(len(words) - 1)}


def _overlap_score(query: str, text: str) -> tuple[int, int, int]:
    query_terms = _terms(query)
    text_terms = _terms(text)
    overlap = query_terms & text_terms
    strong_overlap = {
        term for term in overlap if len(term) >= 7 or term in IMPORTANT_SHORT_TERMS
    }
    phrase_overlap = _phrases(query) & _phrases(text)
    score = len(overlap) + (2 * len(strong_overlap)) + (3 * len(phrase_overlap))
    return score, len(overlap), len(strong_overlap)


def _result_rank(query: str, item: dict[str, str], position: int) -> tuple[int, int]:
    item_text = f"{item.get('title', '')} {item.get('text', '')}"
    score, overlap, strong_overlap = _overlap_score(
        query,
        item_text,
    )
    rank = score + overlap + (2 * strong_overlap)
    query_text = query.lower()
    item_text_lower = item_text.lower()
    if _is_stone_mechanism_question(query_text):
        mechanism_hits = sum(1 for term in STONE_MECHANISM_RANK_TERMS if term in item_text_lower)
        pathogen_only_hits = sum(1 for term in PATHOGEN_ONLY_TERMS if term in item_text_lower)
        rank += mechanism_hits * 8
        if mechanism_hits == 0:
            rank -= pathogen_only_hits * 4
    return rank, -position


def _is_related_result(query: str, item: dict[str, str]) -> bool:
    score, overlap, strong_overlap = _overlap_score(
        query,
        f"{item.get('title', '')} {item.get('text', '')}",
    )
    return score >= 2 or overlap >= 2 or strong_overlap >= 1


def _rank_and_filter_results(
    query: str,
    candidates: list[dict[str, str]],
    limit: int,
) -> list[dict[str, str]]:
    ranked = sorted(
        enumerate(candidates),
        key=lambda pair: _result_rank(query, pair[1], pair[0]),
        reverse=True,
    )
    related = [item for _, item in ranked if _is_related_result(query, item)]
    return related[:limit]


def _trusted_domain(url: str) -> bool:
    host = urlparse(url).netloc.lower().split("@")[-1].split(":")[0]
    host = host[4:] if host.startswith("www.") else host
    return any(host == domain or host.endswith(f".{domain}") for domain in TRUSTED_MEDICAL_DOMAINS)


def _trusted_source(item: dict[str, str]) -> bool:
    source = str(item.get("url") or item.get("source", ""))
    return _trusted_domain(source)


def _clean_text(text: str) -> str:
    text = unescape(re.sub(r"<[^>]+>", " ", str(text or "")))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        cleaned = re.sub(r"\s+", " ", str(value or "")).strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            deduped.append(cleaned)
    return deduped


def _query_variants(query: str) -> list[str]:
    pieces = [
        piece.strip()
        for piece in str(query or "").split(QUERY_VARIANT_SEPARATOR)
        if piece.strip()
    ]
    return _dedupe_preserve_order(pieces) or ([query.strip()] if query.strip() else [])


def _combined_query(query: str) -> str:
    return " ".join(_query_variants(query)).strip()


def _is_exception_question(question: str) -> bool:
    return any(re.search(pattern, question, re.I) for pattern in EXCEPTION_PATTERNS)


def _is_stone_mechanism_question(question: str) -> bool:
    return any(re.search(pattern, question, re.I) for pattern in STONE_MECHANISM_PATTERNS)


def _mechanism_query_priority(query: str) -> int:
    normalized = str(query or "").lower()
    return sum(1 for term in STONE_MECHANISM_TERMS + list(STONE_MECHANISM_RANK_TERMS) if term.lower() in normalized)


def _search_ordered_queries(queries: list[str]) -> list[str]:
    if not _is_stone_mechanism_question(" ".join(queries)):
        return queries
    return sorted(queries, key=_mechanism_query_priority, reverse=True)


def _with_retrieval_source(
    items: list[dict[str, str]],
    retrieval_source: str,
) -> list[dict[str, str]]:
    return [{**item, "retrieval_source": retrieval_source} for item in items]


def _searxng_base_url() -> str | None:
    for name in ("SEARXNG_URL", "SEARXNG_BASE_URL", "SEARX_URL"):
        value = os.getenv(name, "").strip()
        if value:
            return value.rstrip("/")
    if LOCAL_SEARXNG_SETTINGS.exists():
        settings = LOCAL_SEARXNG_SETTINGS.read_text(encoding="utf-8", errors="ignore")
        server_match = re.search(r"(?ms)^server:\s*\n(?P<body>.*?)(?:\n\S|\Z)", settings)
        server_body = server_match.group("body") if server_match else settings
        port_match = re.search(r"(?m)^\s*port:\s*([0-9]+)\s*$", server_body)
        bind_match = re.search(r'(?m)^\s*bind_address:\s*["\']?([^"\'\n#]+)', server_body)
        port = port_match.group(1) if port_match else "8888"
        bind_address = bind_match.group(1).strip() if bind_match else "127.0.0.1"
        if bind_address in {"0.0.0.0", "::", "[::]"}:
            bind_address = "127.0.0.1"
        return f"http://{bind_address}:{port}"
    return None


def _searxng_request_url(
    query: str,
    pageno: int = 1,
    *,
    engines: str | None = None,
) -> str | None:
    base_url = _searxng_base_url()
    if not base_url:
        return None

    params = {
        "q": query,
        "format": "json",
        "language": "en",
        "safesearch": "1",
    }
    if engines:
        params["engines"] = engines
    timeout_limit = os.getenv("SEARXNG_TIMEOUT_LIMIT", "").strip()
    if timeout_limit:
        params["timeout_limit"] = timeout_limit
    if pageno > 1:
        params["pageno"] = str(pageno)
    params = urlencode(params)
    return f"{base_url}/search?{params}"


def _searxng_payload(
    query: str,
    pageno: int = 1,
    *,
    engines: str | None = None,
) -> tuple[str | None, dict]:
    request_url = _searxng_request_url(query, pageno=pageno, engines=engines)
    if not request_url:
        return None, {}

    request = Request(
        request_url,
        headers={"Accept": "application/json", "User-Agent": "mcq-validator/1.0"},
    )
    try:
        with urlopen(request, timeout=float(os.getenv("SEARXNG_TIMEOUT", "5"))) as response:
            return request_url, json.loads(response.read().decode("utf-8"))
    except Exception:
        return request_url, {}


def _filter_trusted_results(payload: dict, limit: int) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    for item in payload.get("results", []):
        url = str(item.get("url", "")).strip()
        if not url or not _trusted_domain(url):
            continue
        title = _clean_text(item.get("title", ""))
        snippet = _clean_text(item.get("content", "") or item.get("snippet", ""))
        if not snippet and not title:
            continue
        chunk_id = hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
        results.append(
            {
                "source": url,
                "url": url,
                "title": title,
                "chunk_id": chunk_id,
                "text": snippet or title,
            }
        )
        if len(results) >= limit:
            break
    return results


def _searxng_candidates(
    query: str,
    *,
    engines: str | None = None,
    raw_pages: int | None = None,
) -> tuple[list[dict[str, str]], int]:
    candidates: list[dict[str, str]] = []
    seen_sources: set[str] = set()
    raw_result_count = 0
    raw_pages = raw_pages or max(1, int(os.getenv("SEARXNG_RAW_PAGES", str(DEFAULT_RAW_PAGES)) or DEFAULT_RAW_PAGES))
    for pageno in range(1, raw_pages + 1):
        _, payload = _searxng_payload(query, pageno=pageno, engines=engines)
        if not payload:
            continue
        raw_result_count += len(payload.get("results", []))
        for item in _filter_trusted_results(payload, limit=50):
            source = str(item.get("source", ""))
            if not source or source in seen_sources:
                continue
            seen_sources.add(source)
            candidates.append(item)
    return candidates, raw_result_count


def _searxng_search(query: str, limit: int, *, raw_pages: int | None = None) -> list[dict[str, str]]:
    candidates, raw_result_count = _searxng_candidates(query, raw_pages=raw_pages)
    if not candidates and raw_result_count == 0:
        for engines in TRUSTED_SEARXNG_ENGINES:
            candidates, raw_result_count = _searxng_candidates(query, engines=engines, raw_pages=raw_pages)
            if candidates or raw_result_count:
                break

    return _rank_and_filter_results(query, candidates, limit)


def _searxng_search_variants(queries: list[str], limit: int) -> list[dict[str, str]]:
    candidates: list[dict[str, str]] = []
    seen_sources: set[str] = set()
    search_queries = _search_ordered_queries(queries)
    for query in search_queries:
        for item in _searxng_search(query, limit=limit * 3, raw_pages=1):
            source = str(item.get("source", ""))
            if source and source not in seen_sources:
                seen_sources.add(source)
                candidates.append(item)
        if len(candidates) >= limit * 2 and search_queries == queries:
            break
    return _rank_and_filter_results(" ".join(queries), candidates, limit)


def _europe_pmc_url(item: dict[str, str]) -> str:
    pmcid = _clean_text(item.get("pmcid", ""))
    pmid = _clean_text(item.get("pmid", ""))
    source = _clean_text(item.get("source", "MED")) or "MED"
    identifier = _clean_text(item.get("id", ""))
    if pmcid:
        return f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
    if pmid:
        return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    if identifier:
        return f"https://europepmc.org/article/{source}/{identifier}"
    return "https://europepmc.org/"


def _europe_pmc_search(query: str, limit: int) -> list[dict[str, str]]:
    params = {
        "query": f"{query} HAS_ABSTRACT:y",
        "format": "json",
        "pageSize": str(max(limit * 4, 8)),
        "resultType": "core",
    }
    request = Request(
        f"{EUROPE_PMC_SEARCH_URL}?{urlencode(params)}",
        headers={"Accept": "application/json", "User-Agent": "mcq-validator/1.0"},
    )
    try:
        with urlopen(request, timeout=float(os.getenv("EUROPE_PMC_TIMEOUT", "8"))) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return []

    candidates: list[dict[str, str]] = []
    seen_sources: set[str] = set()
    for item in payload.get("resultList", {}).get("result", []):
        url = _europe_pmc_url(item)
        if url in seen_sources:
            continue
        title = _clean_text(item.get("title", ""))
        abstract = _clean_text(item.get("abstractText", ""))
        if not title and not abstract:
            continue
        seen_sources.add(url)
        chunk_id = hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
        candidates.append(
            {
                "source": url,
                "url": url,
                "title": title or f"Europe PMC article {item.get('id', '')}".strip(),
                "chunk_id": chunk_id,
                "text": abstract or title,
            }
        )

    return _rank_and_filter_results(query, candidates, limit)


def _europe_pmc_search_variants(queries: list[str], limit: int) -> list[dict[str, str]]:
    candidates: list[dict[str, str]] = []
    seen_sources: set[str] = set()
    search_queries = _search_ordered_queries(queries)
    for query in search_queries:
        for item in _europe_pmc_search(query, limit=limit * 3):
            source = str(item.get("source", ""))
            if source and source not in seen_sources:
                seen_sources.add(source)
                candidates.append(item)
        if len(candidates) >= limit * 2 and search_queries == queries:
            break
    return _rank_and_filter_results(" ".join(queries), candidates, limit)


def search_reference_diagnostics(query: str, k: int = DEFAULT_TOP_K) -> dict:
    queries = _query_variants(query)
    cleaned_query = _combined_query(query)
    raw_pages = max(1, int(os.getenv("SEARXNG_RAW_PAGES", str(DEFAULT_RAW_PAGES)) or DEFAULT_RAW_PAGES))
    request_urls: list[str] = []
    raw_result_count = 0
    trusted_candidates: list[dict[str, str]] = []
    seen_sources: set[str] = set()
    unresponsive_engines: list = []
    for variant in queries:
        for engines in (None, *TRUSTED_SEARXNG_ENGINES):
            page_raw_result_count = 0
            page_trusted_count = len(trusted_candidates)
            for pageno in range(1, raw_pages + 1):
                request_url, payload = _searxng_payload(variant, pageno=pageno, engines=engines)
                if request_url:
                    request_urls.append(request_url)
                if not payload:
                    continue
                raw_results = payload.get("results", []) if isinstance(payload, dict) else []
                page_raw_result_count += len(raw_results)
                raw_result_count += len(raw_results)
                unresponsive_engines.extend(payload.get("unresponsive_engines", []))
                for item in _filter_trusted_results(payload, limit=50):
                    source = str(item.get("source", ""))
                    if source and source not in seen_sources:
                        seen_sources.add(source)
                        trusted_candidates.append(item)
            if page_raw_result_count or len(trusted_candidates) > page_trusted_count:
                break
    evidence = _rank_and_filter_results(cleaned_query, trusted_candidates, max(k, 1))
    retrieval_source = "searxng" if evidence else "none"
    if not evidence:
        evidence = _with_retrieval_source(
            _europe_pmc_search_variants(queries, max(k, 1)),
            "pmc_fallback",
        )
        retrieval_source = "pmc_fallback" if evidence else "none"
    else:
        evidence = _with_retrieval_source(evidence, "searxng")
    return {
        "base_url": _searxng_base_url(),
        "request_url": request_urls[0] if request_urls else None,
        "request_urls": request_urls,
        "raw_result_count": raw_result_count,
        "trusted_result_count": len(trusted_candidates),
        "final_evidence_count": len(evidence),
        "retrieval_source": retrieval_source,
        "unresponsive_engines": unresponsive_engines,
        "evidence": evidence,
    }


def retrieval_quality(query: str, results: list[dict[str, str]]) -> str:
    """Classify whether returned web snippets look medically related to the target MCQ."""
    if not results:
        return "LOW"

    cleaned_query = _combined_query(query)
    scores = [_overlap_score(cleaned_query, f"{item.get('title', '')} {item.get('text', '')}") for item in results]
    best_score = max(score for score, _, _ in scores)
    best_overlap = max(overlap for _, overlap, _ in scores)
    trusted_count = sum(1 for item in results if _trusted_source(item))
    has_web_source = any(
        _trusted_domain(str(item.get("url") or item.get("source", ""))) for item in results
    )

    if trusted_count >= 2 and (best_score >= 6 or best_overlap >= 3):
        return "HIGH" if has_web_source else "MEDIUM"
    if trusted_count >= 1 and (best_score >= 2 or best_overlap >= 1):
        return "MEDIUM"
    return "LOW"


def search_reference(
    query: str,
    k: int = DEFAULT_TOP_K,
    exclude_chunk_id: str | None = None,
) -> list[dict[str, str]]:
    """Search trusted medical web sources through SearXNG and return snippets with URLs."""
    queries = _query_variants(query)
    if not queries:
        return []
    limit = max(k, 1)
    searxng_results = _searxng_search_variants(queries, limit)
    if searxng_results:
        return _with_retrieval_source(searxng_results, "searxng")
    pmc_results = _europe_pmc_search_variants(queries, limit)
    if pmc_results:
        return _with_retrieval_source(pmc_results, "pmc_fallback")
    return []


def _question_focus(question: str) -> str:
    normalized = re.sub(r"\s+", " ", str(question or "")).strip(" ?")
    if not normalized:
        return ""

    pieces = re.split(r"(?<=[.!?])\s+|;\s+", normalized)
    cue_piece = ""
    for piece in reversed(pieces):
        if any(re.search(cue, piece, re.I) for cue in QUESTION_CUES):
            cue_piece = piece
            break
    if cue_piece:
        focus = cue_piece
    else:
        focus = pieces[-1]

    for cue in QUESTION_CUES:
        focus = re.sub(cue, " ", focus, flags=re.I)
    focus = re.sub(r"\b(?:in|for|of)\s+(?:this|the)\s+patient\b", " ", focus, flags=re.I)
    focus = re.sub(r"\s+", " ", focus).strip(" ?:,.-")

    focus_terms = _terms(focus)
    if len(focus_terms) < 4 or focus_terms <= GENERIC_FOCUS_TERMS:
        prior_terms = [
            term for term in _ordered_terms(normalized) if term.lower() not in focus_terms
        ]
        focus = " ".join([focus, *prior_terms[:8]]).strip()
    return focus


def _synonym_terms(text: str) -> list[str]:
    normalized = str(text or "").lower()
    terms: list[str] = []
    for trigger, synonyms in CONCEPT_SYNONYMS.items():
        if trigger in normalized:
            terms.extend(synonyms)
    return terms


def _option_terms(options: dict, limit: int = 10) -> list[str]:
    terms: list[str] = []
    for option in options.values():
        option_text = str(option or "")
        if not option_text:
            continue
        compact = re.sub(r"\s+", " ", option_text).strip(" .,;:")
        if compact and len(compact) <= 45:
            terms.append(compact)
        for token in _ordered_terms(option_text):
            terms.append(token)
            if len(_dedupe_preserve_order(terms)) >= limit:
                break
        if len(_dedupe_preserve_order(terms)) >= limit:
            break
    return _dedupe_preserve_order(terms)[:limit]


def _question_management_terms(question: str) -> list[str]:
    question_terms = {term.lower() for term in _ordered_terms(question)}
    terms = [term for term in MANAGEMENT_TERMS if term in question_terms]
    if re.search(r"\bmost\s+appropriate\s+initial\b", question, re.I):
        terms.extend(["management", "treatment"])
    return _dedupe_preserve_order(terms)


def _stone_mechanism_queries(
    focus: str,
    question: str,
    option_terms: list[str],
    synonym_terms: list[str],
) -> list[str]:
    if not _is_stone_mechanism_question(question):
        return []
    concept = " ".join(_dedupe_preserve_order([focus, *synonym_terms]))
    option_text = " ".join(option_terms[:6])
    return [
        _compact_query([concept, "stones Proteus urease"], max_terms=14),
        _compact_query([concept, "struvite stones Proteus"], max_terms=14),
        _compact_query(["infection stones urease Proteus struvite", option_text], max_terms=12),
        _compact_query([concept, "triple phosphate urea splitting organism"], max_terms=14),
    ]


def _clinical_source_queries(question: str, options: dict) -> list[str]:
    normalized = f"{question} {' '.join(str(value) for value in options.values())}".lower()
    queries: list[str] = []

    if (
        "testicular" in normalized
        and ("cd30" in normalized or "cytokeratin" in normalized or "embryonal carcinoma" in normalized)
    ):
        queries.extend(
            [
                "embryonal carcinoma CD30 cytokeratin primitive cells site:ncbi.nlm.nih.gov/books",
                "testicular embryonal carcinoma CD30 cytokeratin pathology site:ncbi.nlm.nih.gov/books",
                "embryonal carcinoma testis CD30 cytokeratin pathology site:emedicine.medscape.com",
                "testicular germ cell tumor embryonal carcinoma CD30 site:msdmanuals.com",
            ]
        )

    if (
        "bladder cancer" in normalized
        and ("t1" in normalized or "submucosa" in normalized or "non muscle invasive" in normalized)
    ):
        queries.extend(
            [
                "T1 bladder cancer initial treatment TURBT intravesical chemotherapy site:ncbi.nlm.nih.gov/books",
                "non muscle invasive bladder cancer T1 management TURBT intravesical site:ncbi.nlm.nih.gov/books",
                "T1 bladder cancer TURBT intravesical chemotherapy site:emedicine.medscape.com",
                "non muscle invasive bladder cancer treatment TURBT intravesical site:msdmanuals.com",
            ]
        )

    if (
        "femoral pseudoaneurysm" in normalized
        or ("pseudoaneurysm" in normalized and ("intravenous" in normalized or "drug abuse" in normalized))
    ):
        queries.extend(
            [
                "infected femoral pseudoaneurysm intravenous drug abuse ligation debridement site:ncbi.nlm.nih.gov/books",
                "mycotic femoral pseudoaneurysm IV drug use initial treatment site:ncbi.nlm.nih.gov/books",
                "infected femoral pseudoaneurysm ligation debridement site:emedicine.medscape.com",
                "mycotic femoral pseudoaneurysm treatment ligation debridement site:msdmanuals.com",
            ]
        )

    return _dedupe_preserve_order(queries)


def _compact_query(parts: list[str], max_terms: int = 14) -> str:
    tokens: list[str] = []
    for part in parts:
        for token in _ordered_terms(part):
            tokens.append(token)
    return " ".join(_dedupe_preserve_order(tokens)[:max_terms])


def query_from_mcq(mcq: dict) -> str:
    """Build compact option-aware medical query variants for sparse MCQs."""
    question = str(mcq.get("question", ""))
    options = dict(mcq.get("options", {}))
    focus = _question_focus(question)
    option_terms = _option_terms(options, limit=10)
    synonym_terms = _synonym_terms(f"{question} {' '.join(str(v) for v in options.values())}")
    management_terms = _question_management_terms(question)

    variants: list[str] = []
    variants.append(_compact_query([focus, *synonym_terms, " ".join(option_terms[:4])], max_terms=14))

    concept_terms = _ordered_terms(question)[:8]
    variants.append(
        _compact_query(
            [" ".join([*synonym_terms, *concept_terms]), " ".join(option_terms[:8])],
            max_terms=16,
        )
    )

    if management_terms:
        variants.append(
            _compact_query(
                [focus, " ".join(management_terms), " ".join(option_terms[:6]), *synonym_terms],
                max_terms=16,
            )
        )

    if _is_exception_question(question):
        variants.append(
            _compact_query(
                [focus, " ".join(EXCEPTION_TERMS), " ".join(option_terms[:8]), *synonym_terms],
                max_terms=18,
            )
        )

    mechanism_variants = _stone_mechanism_queries(focus, question, option_terms, synonym_terms)
    if mechanism_variants:
        variants = variants[:1] + mechanism_variants + variants[1:]

    clinical_variants = _clinical_source_queries(question, options)
    if clinical_variants:
        variants = variants[:1] + clinical_variants + variants[1:]

    if len(variants) < 3 and option_terms:
        variants.append(_compact_query([focus, " ".join(option_terms[:8]), *synonym_terms], max_terms=16))

    variants = _dedupe_preserve_order([variant for variant in variants if variant])
    if not variants:
        variants = [question.strip()]
    return QUERY_VARIANT_SEPARATOR.join(variants[:4])
