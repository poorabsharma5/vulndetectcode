from vulndetect.detect.parse import parse_verdict


def test_strict_footer_vulnerable():
    v = parse_verdict("Looks bad.\nVERDICT: VULNERABLE\nCONFIDENCE: 0.9")
    assert v.pred == 1
    assert v.p_vuln == 0.9
    assert v.parsed_ok


def test_strict_footer_safe_flips_confidence():
    # Confidence-in-verdict on SAFE -> P(vuln) = 1 - 0.95
    v = parse_verdict("VERDICT: SAFE\nCONFIDENCE: 0.95")
    assert v.pred == 0
    assert abs(v.p_vuln - 0.05) < 1e-9


def test_last_marker_wins():
    v = parse_verdict("VERDICT: SAFE\n...revised...\nVERDICT: VULNERABLE\nCONFIDENCE: 0.6")
    assert v.pred == 1
    assert v.p_vuln == 0.6


def test_keyword_fallback():
    v = parse_verdict("This function is not vulnerable at all.")
    assert v.pred == 0
    assert not v.parsed_ok


def test_unparseable():
    v = parse_verdict("")
    assert v.pred is None
    assert not v.parsed_ok
