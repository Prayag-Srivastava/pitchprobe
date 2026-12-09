"""
Citation Checker tool
=====================
Checks whether a cited source actually exists and plausibly supports a claim.

  check_citation(source, claim) -> CitationResult
    * URL sources: fetch the page (short timeout), strip HTML, score how many of
      the claim's key terms and numbers appear in the page.
    * Deck sources ("<deck> p.3" / "Page 3 of <deck>"): confirm the deck exists in
      the vector store and run a scoped similarity search for the claim.

The scoring is a heuristic (term + number overlap), not proof. The Fact-Check
agent combines it with web search before it gives a verdict.
"""

from __future__ import annotations

import html
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Optional

from langchain.tools import tool

FETCH_TIMEOUT = 8
MAX_BYTES = 600_000
USER_AGENT = "Mozilla/5.0 (compatible; PitchProbeCitationChecker/1.0)"

_STOPWORDS = set(
    """a an the and or of to in on for with by at from as is are was were be been it its this that
    these those has have had will would can could should may might than then into over under about
    their there they them which who whom what when where why how not no but also more most such
    company startup market""".split()
)
URL_RE = re.compile(r"https?://[^\s\]\)'\"<>,]+")
NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")


@dataclass
class CitationResult:
    source: str
    kind: str  # "url" | "deck" | "unknown"
    reachable: bool
    support_score: float  # 0..1
    matched_terms: list[str] = field(default_factory=list)
    note: str = ""

    @property
    def verdict(self) -> str:
        if not self.reachable:
            return "broken"
        if self.support_score >= 0.6:
            return "supports"
        if self.support_score >= 0.3:
            return "partial"
        return "no_support"

    def to_text(self) -> str:
        return (
            f"source={self.source} kind={self.kind} verdict={self.verdict} "
            f"score={self.support_score:.2f} matched={self.matched_terms[:10]} {self.note}".strip()
        )


# ---------------------------------------------------------------- helpers

def key_terms(claim: str) -> tuple[set[str], set[str]]:
    words = re.findall(r"[A-Za-z][A-Za-z\-]{2,}", claim.lower())
    terms = {w for w in words if w not in _STOPWORDS}
    numbers = {n.replace(",", "") for n in NUM_RE.findall(claim)}
    return terms, numbers


def html_to_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", html.unescape(raw)).lower()


def support_score(claim: str, text: str) -> tuple[float, list[str]]:
    """Fraction of key terms found, with numbers weighted double."""
    terms, numbers = key_terms(claim)
    text_l = text.lower()
    text_nums = {n.replace(",", "") for n in NUM_RE.findall(text_l)}
    matched = [t for t in terms if t in text_l] + [n for n in numbers if n in text_nums]
    total = len(terms) + 2 * len(numbers)
    if total == 0:
        return 0.0, []
    got = sum(1 for t in terms if t in text_l) + 2 * sum(1 for n in numbers if n in text_nums)
    return round(got / total, 3), matched


def default_fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT) as resp:  # noqa: S310 (http/https only)
        return resp.read(MAX_BYTES).decode(resp.headers.get_content_charset() or "utf-8", "replace")


_DECK_PAGE_RE = re.compile(r"(?:p\.?|page)\s*(\d+)", re.I)


def _deck_check(source: str, claim: str, decks: list[str], searcher) -> CitationResult:
    deck = next((d for d in decks if d.lower() in source.lower()), None)
    if deck is None:
        return CitationResult(source, "deck", False, 0.0, note="deck not loaded")
    hits = searcher(claim, deck)
    if not hits:
        return CitationResult(source, "deck", True, 0.0, note=f"no matching chunk in {deck}")
    text = " ".join(doc.page_content for doc, _ in hits)
    score, matched = support_score(claim, text)
    pages = sorted({(doc.metadata.get("page", 0) or 0) + 1 for doc, _ in hits})
    return CitationResult(source, "deck", True, score, matched, note=f"matching pages {pages}")


# ---------------------------------------------------------------- public API

def check_citation(
    source: str,
    claim: str,
    fetch: Callable[[str], str] = default_fetch,
    decks: Optional[list[str]] = None,
    deck_searcher=None,
) -> CitationResult:
    url_match = URL_RE.search(source)
    if url_match:
        url = url_match.group(0).rstrip(".")
        try:
            text = html_to_text(fetch(url))
        except Exception as e:  # network errors, 4xx/5xx, timeouts
            return CitationResult(url, "url", False, 0.0, note=f"fetch failed: {type(e).__name__}")
        score, matched = support_score(claim, text)
        return CitationResult(url, "url", True, score, matched)

    if decks is None or deck_searcher is None:
        try:
            from pitchprobe.tools.retrieval import get_available_decks, search_deck  # type: ignore
        except ImportError:
            from pitchprobe_agents.rag_retriever import get_available_decks, search_deck  # type: ignore
        try:
            decks = decks if decks is not None else get_available_decks()
        except Exception:
            decks = []
        deck_searcher = deck_searcher or (lambda q, d: search_deck(query=q, deck_name=d, k=3))

    if any(d.lower() in source.lower() for d in decks) or _DECK_PAGE_RE.search(source):
        return _deck_check(source, claim, decks, deck_searcher)
    return CitationResult(source, "unknown", False, 0.0, note="not a URL or a loaded deck")


@tool
def check_citations(claim: str, sources: list[str]) -> str:
    """
    Check whether the cited SOURCES actually back up a CLAIM.

    Args:
        claim: the factual statement to verify, e.g. "Airbnb had 448M nights booked in 2023"
        sources: URLs or deck references cited for it, e.g. ["https://...", "Airbnb deck p.4"]

    Returns one line per source with verdict supports / partial / no_support / broken.
    'broken' means the URL could not be fetched or the deck is not loaded.
    """
    if not sources:
        return "No sources given: the claim is uncited."
    return "\n".join(check_citation(s, claim).to_text() for s in sources[:5])
