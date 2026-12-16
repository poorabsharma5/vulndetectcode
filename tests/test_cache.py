from vulndetect.cache.store import CacheStore, CachingClient, cache_key
from vulndetect.models.base import GenerationParams, Response


class FakeBackend:
    name = "fake"
    model = "fake-model"
    has_logprobs = False

    def __init__(self):
        self.calls = 0

    def complete(self, prompt, params):
        self.calls += 1
        return Response(text=f"reply-{self.calls}", model=self.model)


def test_cache_key_stability_and_sensitivity():
    p1 = GenerationParams(temperature=0.0, sample_idx=0)
    p2 = GenerationParams(temperature=0.0, sample_idx=0)
    p3 = GenerationParams(temperature=0.0, sample_idx=1)
    assert cache_key("m", "prompt", p1) == cache_key("m", "prompt", p2)
    assert cache_key("m", "prompt", p1) != cache_key("m", "prompt", p3)
    assert cache_key("m", "a", p1) != cache_key("m", "b", p1)


def test_cache_hit_avoids_second_backend_call(tmp_path):
    store = CacheStore(db_path=str(tmp_path / "c.sqlite"))
    backend = FakeBackend()
    client = CachingClient(backend, store=store)
    params = GenerationParams()

    r1 = client.complete("hello", params)
    assert r1.text == "reply-1"
    assert not r1.cached
    assert backend.calls == 1

    r2 = client.complete("hello", params)
    assert r2.text == "reply-1"  # same cached payload
    assert r2.cached
    assert backend.calls == 1  # backend NOT called again


def test_logprobs_roundtrip(tmp_path):
    store = CacheStore(db_path=str(tmp_path / "c.sqlite"))

    class LP(FakeBackend):
        def complete(self, prompt, params):
            return Response(
                text="x", model=self.model,
                token_logprobs=[{"token": "x", "logprob": -0.1}],
            )

    client = CachingClient(LP(), store=store)
    p = GenerationParams(logprobs=True)
    client.complete("p", p)
    hit = client.complete("p", p)
    assert hit.cached
    assert hit.token_logprobs == [{"token": "x", "logprob": -0.1}]
