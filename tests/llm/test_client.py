import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from rsiv.llm.client import ChatError, ProxyGates, chat
from rsiv.llm.registry import ModelSpec, Proxy, load_models, load_registry, proxy_record

KEY = "sk-test-SECRET"
ERR = {"error": {"message": "boom"}}
GPT = ModelSpec("gpt-x", "gpt-x", "openai", "codex", {"reasoning_effort": "high"})
MSGS = [{"role": "user", "content": "hi"}]


def ok(usage=None, **msg):
    message = {"role": "assistant", "content": "OK", **msg}
    usage = usage if usage is not None else {
        "prompt_tokens": 12, "completion_tokens": 40,
        "completion_tokens_details": {"reasoning_tokens": 37},
        "prompt_tokens_details": {"cached_tokens": 5}}
    return {"model": "served-x", "choices": [{"message": message, "finish_reason": "stop"}], "usage": usage}


OK_GPT = ok()


@pytest.fixture
def fake_proxy():
    made = []

    def make(responses):
        script = list(responses)
        bodies, auths = [], []

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers["Content-Length"])
                bodies.append(json.loads(self.rfile.read(n)))
                auths.append(self.headers.get("Authorization"))
                status, hdrs, js = script.pop(0) if len(script) > 1 else script[0]
                raw = js if isinstance(js, bytes) else json.dumps(js).encode()
                self.send_response(status)
                for k, v in hdrs.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *a):
                pass

        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        made.append(srv)
        proxy = Proxy("codex", f"http://127.0.0.1:{srv.server_port}", "x.yaml", KEY)
        return SimpleNamespace(proxy=proxy, bodies=bodies, auths=auths)

    yield make
    for s in made:
        s.shutdown()
        s.server_close()


def test_retry_then_success(fake_proxy):
    p = fake_proxy([(429, {}, ERR), (503, {}, ERR), (200, {}, OK_GPT)]); sleeps = []
    r = chat(p.proxy, GPT, MSGS, sleep=sleeps.append)
    assert r.content == "OK" and r.reasoning_tokens == 37 and len(r.attempts) == 3 and sleeps == [10, 20]
    assert r.cached_tokens == 5 and r.tokens_in == 12 and r.tokens_out == 40 and r.served_model == "served-x"
    assert set(p.auths) == {f"Bearer {KEY}"}


def test_retry_after_honoured(fake_proxy):
    p = fake_proxy([(429, {"Retry-After": "3"}, ERR), (200, {}, OK_GPT)]); sleeps = []
    chat(p.proxy, GPT, MSGS, sleep=sleeps.append)
    assert sleeps == [3]


def test_retry_after_capped_and_unparseable(fake_proxy):
    p = fake_proxy([(429, {"Retry-After": "99999"}, ERR), (429, {"Retry-After": "soon"}, ERR),
                    (200, {}, OK_GPT)]); sleeps = []
    chat(p.proxy, GPT, MSGS, sleep=sleeps.append)
    assert sleeps == [600, 20]


def test_model_unavailable(fake_proxy):
    p = fake_proxy([(404, {}, ERR)])
    with pytest.raises(ChatError) as e:
        chat(p.proxy, GPT, MSGS, sleep=lambda s: None)
    assert e.value.kind == "model_unavailable" and e.value.status == 404 and len(p.bodies) == 1


def test_forbidden_not_retried(fake_proxy):
    p = fake_proxy([(403, {}, ERR)])
    with pytest.raises(ChatError) as e:
        chat(p.proxy, GPT, MSGS, sleep=lambda s: None)
    assert e.value.kind == "forbidden" and len(p.bodies) == 1


@pytest.mark.parametrize("status,kind", [(400, "bad_request"), (401, "bad_request"),
                                         (422, "bad_request"), (405, "bad_request"), (409, "bad_request")])
def test_other_non_retryable(fake_proxy, status, kind):
    p = fake_proxy([(status, {}, ERR)])
    with pytest.raises(ChatError) as e:
        chat(p.proxy, GPT, MSGS, sleep=lambda s: None)
    assert e.value.kind == kind and e.value.status == status and len(p.bodies) == 1


def test_exhausted(fake_proxy):
    p = fake_proxy([(503, {}, ERR)]); sleeps = []
    with pytest.raises(ChatError) as e:
        chat(p.proxy, GPT, MSGS, sleep=sleeps.append)
    assert e.value.kind == "exhausted" and e.value.status == 503
    assert len(p.bodies) == 8 and len(sleeps) == 7 and sleeps[:3] == [10, 20, 40] and max(sleeps) == 600


@pytest.mark.parametrize("bad", [b"not json", {"choices": []}, {"nochoices": 1}])
def test_bad_response_retried_and_bounded(fake_proxy, bad):
    p = fake_proxy([(200, {}, bad), (200, {}, OK_GPT)])
    r = chat(p.proxy, GPT, MSGS, sleep=lambda s: None)
    assert r.content == "OK" and r.attempts[0]["error_kind"] == "bad_response"
    q = fake_proxy([(200, {}, bad)])
    with pytest.raises(ChatError) as e:
        chat(q.proxy, GPT, MSGS, max_tries=3, sleep=lambda s: None)
    assert e.value.kind == "exhausted" and len(q.bodies) == 3


@pytest.mark.parametrize("status", [500, 507, 520, 524, 529, 599])
def test_every_5xx_is_retried(fake_proxy, status):
    p = fake_proxy([(status, {}, ERR), (200, {}, OK_GPT)]); sleeps = []
    r = chat(p.proxy, GPT, MSGS, sleep=sleeps.append)
    assert r.content == "OK" and [a["error_kind"] for a in r.attempts] == [f"http_{status}", None]
    assert sleeps == [10] and len(p.bodies) == 2


def test_529_exhausts_rather_than_stopping(fake_proxy):
    p = fake_proxy([(529, {}, ERR)])
    with pytest.raises(ChatError) as e:
        chat(p.proxy, GPT, MSGS, max_tries=3, sleep=lambda s: None)
    assert e.value.kind == "exhausted" and e.value.status == 529 and len(p.bodies) == 3


def test_decoding_error_is_a_retryable_transport_error(fake_proxy):
    # A body that claims gzip but is not: httpx raises DecodingError (a RequestError, not a TransportError).
    p = fake_proxy([(200, {"Content-Encoding": "gzip"}, b"definitely not gzip"), (200, {}, OK_GPT)])
    r = chat(p.proxy, GPT, MSGS, sleep=lambda s: None)
    assert r.content == "OK" and [a["error_kind"] for a in r.attempts] == ["transport", None]


def test_unparseable_200_body_snippet_is_kept(fake_proxy):
    long = b"<html>" + b"x" * 1000
    p = fake_proxy([(200, {}, b"not json at all"), (200, {}, long), (200, {}, OK_GPT)])
    r = chat(p.proxy, GPT, MSGS, sleep=lambda s: None)
    first, second, third = r.attempts
    assert first["error_kind"] == "bad_response" and first["body_snippet"] == "not json at all"
    assert len(second["body_snippet"]) == 300 and second["body_snippet"].startswith("<html>xxx")
    assert "body_snippet" not in third


def test_raw_body_is_returned(fake_proxy):
    body = {**ok(reasoning_extra="kept"), "id": "chatcmpl-123", "created": 1765000000,
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}}
    p = fake_proxy([(200, {}, body)])
    r = chat(p.proxy, GPT, MSGS)
    assert r.raw == body and r.raw["id"] == "chatcmpl-123" and r.raw["usage"]["total_tokens"] == 3


def test_transport_error_retried():
    p = Proxy("codex", "http://127.0.0.1:1", "x.yaml", KEY)
    with pytest.raises(ChatError) as e:
        chat(p, GPT, MSGS, max_tries=2, sleep=lambda s: None)
    assert e.value.kind == "exhausted" and e.value.status is None
    assert [a["error_kind"] for a in e.value.attempts] == ["transport", "transport"]


def test_claude_usage_without_details(fake_proxy):
    p = fake_proxy([(200, {}, ok(usage={"prompt_tokens": 3, "completion_tokens": 4}))])
    r = chat(p.proxy, GPT, MSGS)
    assert r.reasoning_tokens is None and r.cached_tokens is None and r.tokens_out == 4


def test_reasoning_text(fake_proxy):
    p = fake_proxy([(200, {}, ok(reasoning="because"))])
    assert chat(p.proxy, GPT, MSGS).reasoning_text == "because"


def test_request_shape(fake_proxy):
    p = fake_proxy([(200, {}, OK_GPT)])
    chat(p.proxy, GPT, MSGS)
    body = p.bodies[0]
    assert set(body) == {"model", "messages", "reasoning_effort"}
    assert [m["role"] for m in body["messages"]] == ["user"]


def test_key_never_leaks(fake_proxy):
    p = fake_proxy([(503, {}, ERR), (200, {}, OK_GPT)])
    r = chat(p.proxy, GPT, MSGS, sleep=lambda s: None)
    assert KEY not in repr(p.proxy) and KEY not in json.dumps(r.attempts) and KEY not in repr(r)
    q = fake_proxy([(503, {}, ERR)])
    with pytest.raises(ChatError) as e:
        chat(q.proxy, GPT, MSGS, sleep=lambda s: None)
    assert KEY not in str(e.value) and KEY not in repr(e.value) and KEY not in json.dumps(e.value.attempts)


def test_proxy_gates():
    g = ProxyGates({"claude": 1})
    with g.hold("claude"):
        assert not g._sems["claude"].acquire(blocking=False)
    assert g._sems["claude"].acquire(blocking=False)
    with pytest.raises(KeyError):
        with g.hold("nope"):
            pass


def test_load_registry(tmp_path):
    (tmp_path / "p.yaml").write_text(f"server: {{host: 0.0.0.0, port: 4321}}\naccess: {{api-keys: [{KEY}]}}\n")
    (tmp_path / "m.yaml").write_text(
        f"proxies:\n  codex: {{config: {tmp_path}/p.yaml}}\n"
        "models:\n  m1: {proxy: codex, family: openai, params: {reasoning_effort: high}}\n")
    models, proxies = load_registry(tmp_path / "m.yaml")
    assert proxies["codex"].base_url == "http://127.0.0.1:4321" and proxies["codex"].api_key == KEY
    assert models["m1"].request_id == "m1" and KEY not in repr(proxies["codex"])


def test_load_registry_error_hides_key(tmp_path):
    (tmp_path / "p.yaml").write_text(f"access: {{api-keys: [{KEY}]}}\n")
    (tmp_path / "m.yaml").write_text(f"proxies:\n  codex: {{config: {tmp_path}/p.yaml}}\nmodels: {{}}\n")
    with pytest.raises(ValueError) as e:
        load_registry(tmp_path / "m.yaml")
    assert KEY not in str(e.value)


def test_production_registry_loads():
    models, proxies = load_registry()
    assert len(models) == 8 and set(proxies) == {"claude", "codex", "antigravity"}
    assert {n: p.version for n, p in proxies.items()} == {"claude": "v8.0.23", "codex": "v8.1.17",
                                                         "antigravity": "v8.1.17"}
    assert load_models() == models


def test_load_models_reads_no_proxy_yaml(tmp_path):
    (tmp_path / "m.yaml").write_text(
        f"proxies:\n  codex: {{config: {tmp_path}/missing.yaml, version: v1}}\n"
        "models:\n  m1: {proxy: codex, family: openai}\n  m2: {proxy: nope, family: x}\n")
    with pytest.raises(ValueError, match="unknown proxy 'nope'"):
        load_models(tmp_path / "m.yaml")
    (tmp_path / "m.yaml").write_text(
        f"proxies:\n  codex: {{config: {tmp_path}/missing.yaml}}\nmodels:\n  m1: {{proxy: codex, family: openai}}\n")
    assert load_models(tmp_path / "m.yaml")["m1"].proxy == "codex"


def test_proxy_record():
    proxies = {"a": Proxy("a", "http://127.0.0.1:8792", "x.yaml", KEY, "v8.0.23"),
               "b": Proxy("b", "http://127.0.0.1:8794", "y.yaml", KEY)}
    assert proxy_record(proxies, {"b", "a"}) == {"a": {"port": 8792, "version": "v8.0.23"},
                                                "b": {"port": 8794, "version": None}}
    assert KEY not in json.dumps(proxy_record(proxies, proxies))


@pytest.mark.live
def test_live_ping():
    from rsiv.llm.ping import main
    assert main(["--models", "claude-sonnet-5-5"]) == 0


@pytest.mark.parametrize("body", [
    f"server: {{port: 1}}\naccess:\n  api-keys: [{KEY}\n  - : bad: [\n",   # malformed, key next to the error
    "server: {port: 1}\naccess: {api-keys: []}\n",
    "server: {port: 1}\naccess: {api-keys: [null]}\n",
    "server: {port: 1}\naccess: {api-keys: ['']}\n",
])
def test_load_registry_bad_proxy_yaml_hides_key(tmp_path, body):
    (tmp_path / "p.yaml").write_text(body)
    (tmp_path / "m.yaml").write_text(f"proxies:\n  codex: {{config: {tmp_path}/p.yaml}}\nmodels: {{}}\n")
    with pytest.raises(ValueError) as e:
        load_registry(tmp_path / "m.yaml")
    exc = e.value
    assert exc.__cause__ is None and exc.__context__ is None
    for text in (str(exc), repr(exc)):
        assert KEY not in text
