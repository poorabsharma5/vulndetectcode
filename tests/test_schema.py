from vulndetect.data.schema import Sample, load_jsonl, paired_view, save_jsonl
from vulndetect.data.smoke import smoke_samples


def test_sample_roundtrip():
    s = Sample(id="x", code="int f(){}", label=1, cwe="CWE-120", pair_id="p", variant="vulnerable")
    d = s.to_dict()
    s2 = Sample.from_dict(d)
    assert s2 == s


def test_from_dict_ignores_unknown_keys():
    s = Sample.from_dict({"id": "a", "code": "c", "label": 0, "bogus": 1})
    assert s.id == "a"
    assert s.label == 0


def test_jsonl_roundtrip(tmp_path):
    samples = smoke_samples()
    path = tmp_path / "s.jsonl"
    n = save_jsonl(samples, path)
    assert n == len(samples)
    loaded = load_jsonl(path)
    assert loaded == samples


def test_paired_view():
    pairs = list(paired_view(smoke_samples()))
    assert len(pairs) == 3
    for vuln, patched in pairs:
        assert vuln.label == 1 and patched.label == 0
        assert vuln.pair_id == patched.pair_id
