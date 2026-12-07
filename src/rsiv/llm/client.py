"""The one HTTP client for the local CLIProxyAPI proxies (OpenAI-compatible chat completions)."""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass

import httpx

from rsiv.llm.registry import ModelSpec, Proxy

RETRY_STATUS = {429, 500, 502, 503, 504}
_KIND_BY_STATUS = {404: "model_unavailable", 403: "forbidden", 400: "bad_request",
                   401: "bad_request", 422: "bad_request"}


@dataclass
class ChatResult:
    content: str
    reasoning_text: str | None
    finish_reason: str | None
    served_model: str | None
    tokens_in: int | None
    tokens_out: int | None
    reasoning_tokens: int | None
    cached_tokens: int | None
    http_status: int
    attempts: list[dict]
    wall_ms: int


class ChatError(Exception):
    def __init__(self, kind: str, status: int | None, attempts: list[dict] | None = None, message: str = ""):
        super().__init__(f"{kind} (status={status}){': ' + message if message else ''}")
        self.kind = kind
        self.status = status
        self.attempts = attempts or []


class ProxyGates:
    def __init__(self, limits: dict[str, int]):
        self._sems = {n: threading.BoundedSemaphore(k) for n, k in limits.items()}

    @contextmanager
    def hold(self, proxy_name: str):
        sem = self._sems[proxy_name]
        sem.acquire()
        try:
            yield
        finally:
            sem.release()


def _retry_after(headers) -> float | None:
    raw = headers.get("Retry-After")
    if raw is None:
        return None
    try:
        v = int(raw.strip())
    except ValueError:
        return None
    return min(600, max(0, v))


def _get(d, *path):
    for p in path:
        if not isinstance(d, dict):
            return None
        d = d.get(p)
    return d


def _parse(resp: httpx.Response):
    """Return the decoded body, or None if it is not usable."""
    try:
        body = resp.json()
        msg = body["choices"][0]["message"]
    except (ValueError, KeyError, IndexError, TypeError):
        return None
    return body if isinstance(msg, dict) else None


def chat(proxy: Proxy, model: ModelSpec, messages: list[dict], *, timeout_s: float = 900,
         max_tries: int = 8, sleep=time.sleep) -> ChatResult:
    payload = {"model": model.request_id, "messages": messages, **model.params}
    headers = {"Authorization": f"Bearer {proxy.api_key}"}
    url = f"{proxy.base_url}/v1/chat/completions"
    attempts: list[dict] = []
    t_start = time.monotonic()
    last_status: int | None = None
    with httpx.Client(timeout=timeout_s) as http:
        for n in range(max_tries):
            t0 = time.monotonic()
            status: int | None = None
            kind: str | None = None
            wait: float | None = None
            body = None
            try:
                resp = http.post(url, json=payload, headers=headers)
                status = resp.status_code
                if status == 200:
                    body = _parse(resp)
                    if body is None:
                        kind = "bad_response"
                elif status in RETRY_STATUS:
                    kind = f"http_{status}"
                    wait = _retry_after(resp.headers)
                else:
                    kind = _KIND_BY_STATUS.get(status, "bad_request")
            except httpx.TimeoutException:
                kind = "timeout"
            except httpx.TransportError:
                kind = "transport"
            last_status = status
            attempts.append({"status": status, "error_kind": kind,
                             "wall_ms": int((time.monotonic() - t0) * 1000)})
            if kind is None:
                break
            if status is not None and status != 200 and status not in RETRY_STATUS:
                raise ChatError(kind, status, attempts)
            if n < max_tries - 1:
                sleep(wait if wait is not None else min(600, 10 * 2 ** n))
        else:
            raise ChatError("exhausted", last_status, attempts, f"after {max_tries} tries")
    msg = body["choices"][0]["message"]
    usage = body.get("usage")
    return ChatResult(
        content=msg.get("content") or "",
        reasoning_text=msg.get("reasoning_content") or msg.get("reasoning") or None,
        finish_reason=body["choices"][0].get("finish_reason"),
        served_model=body.get("model"),
        tokens_in=_get(usage, "prompt_tokens"),
        tokens_out=_get(usage, "completion_tokens"),
        reasoning_tokens=_get(usage, "completion_tokens_details", "reasoning_tokens"),
        cached_tokens=_get(usage, "prompt_tokens_details", "cached_tokens"),
        http_status=200,
        attempts=attempts,
        wall_ms=int((time.monotonic() - t_start) * 1000),
    )
