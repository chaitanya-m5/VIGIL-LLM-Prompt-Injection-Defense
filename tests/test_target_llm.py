"""Ollama adapter (against a mocked server) and honesty about 'no model connected'."""
import httpx
import pytest

from vigil.gateway.target_llm import NoTargetConfigured, NullTarget, OllamaTarget, TargetLLMError, build_target


def mock(handler):
    return httpx.MockTransport(handler)


def ok_handler(req: httpx.Request):
    if req.url.path == "/api/tags":
        return httpx.Response(200, json={"models": [{"name": "llama3.2:latest"}]})
    if req.url.path == "/api/chat":
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "Paris."}})
    return httpx.Response(404)


def test_available_and_generate():
    t = OllamaTarget(model="llama3.2", transport=mock(ok_handler))
    assert t.available()
    r = t.generate("sys", "capital of France?")
    assert r.text == "Paris." and r.provider == "ollama" and r.model == "llama3.2" and r.latency_ms >= 0


def test_model_not_installed_means_unavailable():
    assert not OllamaTarget(model="mistral", transport=mock(ok_handler)).available()


def test_server_down_is_unavailable_not_exception():
    def boom(req):
        raise httpx.ConnectError("refused")
    t = OllamaTarget(transport=mock(boom))
    assert not t.available()
    with pytest.raises(TargetLLMError):
        t.generate("s", "u")


@pytest.mark.parametrize("resp", [httpx.Response(500, text="err"), httpx.Response(200, text="not json"),
                                   httpx.Response(200, json={"unexpected": 1})])
def test_bad_responses_raise_target_error(resp):
    with pytest.raises(TargetLLMError):
        OllamaTarget(transport=mock(lambda r: resp)).generate("s", "u")


def test_null_target_never_pretends():
    n = NullTarget()
    assert not n.available()
    with pytest.raises(NoTargetConfigured):
        n.generate("s", "u")


def test_build_target_from_config():
    class C:
        def __init__(self, provider): self.p = provider
        def get(self, *path, default=None):
            return {"provider": self.p, "model": "m", "base_url": "http://x:1", "timeout_s": 5}.get(path[-1], default)
    assert isinstance(build_target(C("none")), NullTarget)
    assert isinstance(build_target(C("weird")), NullTarget)
    t = build_target(C("ollama"))
    assert isinstance(t, OllamaTarget) and t.model == "m" and t.base_url == "http://x:1"
    assert isinstance(build_target(None), NullTarget)
