from langchain_core.documents import Document

from pitchprobe.tools.citation_checker import check_citation, html_to_text, support_score

PAGE = """<html><head><script>var x=1</script></head><body>
<p>Airbnb reported revenue of $9.9 billion in 2023, with 448 million nights and experiences booked.</p>
</body></html>"""


def test_html_to_text_strips_scripts():
    t = html_to_text(PAGE)
    assert "var x" not in t and "448 million nights" in t


def test_support_score_high_when_terms_and_numbers_match():
    score, matched = support_score("Airbnb booked 448 million nights in 2023", html_to_text(PAGE))
    assert score >= 0.6 and "448" in matched


def test_url_supports():
    r = check_citation("https://example.com/airbnb", "Airbnb booked 448 million nights in 2023",
                       fetch=lambda u: PAGE)
    assert r.kind == "url" and r.verdict == "supports"


def test_url_number_mismatch_is_weaker():
    r = check_citation("https://example.com/airbnb", "Airbnb revenue reached 15.2 billion in 2021",
                       fetch=lambda u: PAGE)
    assert r.verdict in {"partial", "no_support"}


def test_broken_url():
    def boom(url):
        raise TimeoutError()

    r = check_citation("see https://dead.example.com/x.", "anything", fetch=boom)
    assert r.verdict == "broken" and r.source == "https://dead.example.com/x"


def test_deck_citation_checks_vector_store():
    doc = Document(page_content="Our TAM is $85 billion across short-term rentals", metadata={"page": 3})
    r = check_citation("Airbnb deck, page 4", "TAM of $85 billion in short-term rentals",
                       decks=["Airbnb"], deck_searcher=lambda q, d: [(doc, 0.4)])
    assert r.kind == "deck" and r.verdict == "supports" and "[4]" in r.note


def test_unknown_deck_is_broken():
    r = check_citation("Stripe deck p.2", "x", decks=["Airbnb"], deck_searcher=lambda q, d: [])
    assert r.verdict == "broken"
