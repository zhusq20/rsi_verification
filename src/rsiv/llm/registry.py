"""Model and proxy registry. Proxy keys are read from the proxy YAMLs at load time, never stored elsewhere."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from rsiv.paths import REPO


@dataclass(frozen=True)
class ModelSpec:
    name: str
    request_id: str
    family: str
    proxy: str
    params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Proxy:
    name: str
    base_url: str
    config_path: str
    api_key: str = field(repr=False)
    version: str | None = None  # declared in configs/models.yaml, not probed


def _load_proxy(name: str, config: str, version: str | None = None) -> Proxy:
    path = Path(config).expanduser()
    # Errors are raised outside the except blocks so no key-bearing cause/context is chained.
    port = key = None
    try:
        doc = yaml.safe_load(path.read_text())
        port = int(doc["server"]["port"])
        key = doc["access"]["api-keys"][0]
    except Exception:  # YAMLError messages quote source lines, which may hold the key
        pass
    if port is None or not isinstance(key, str) or not key.strip():
        raise ValueError(f"proxy {name!r}: {path} is unreadable or lacks server.port / access.api-keys[0]")
    return Proxy(name=name, base_url=f"http://127.0.0.1:{port}", config_path=str(path), api_key=key,
                 version=None if version is None else str(version))


def _models(doc: dict) -> dict[str, ModelSpec]:
    models = {}
    for name, m in doc["models"].items():
        if m["proxy"] not in doc["proxies"]:
            raise ValueError(f"model {name!r} names unknown proxy {m['proxy']!r}")
        models[name] = ModelSpec(name=name, request_id=name, family=m["family"],
                                 proxy=m["proxy"], params=dict(m.get("params") or {}))
    return models


def load_models(path: Path = REPO / "configs/models.yaml") -> dict[str, ModelSpec]:
    """The model specs alone; no proxy YAML (and so no key) is read."""
    return _models(yaml.safe_load(Path(path).read_text()))


def load_registry(path: Path = REPO / "configs/models.yaml") -> tuple[dict[str, ModelSpec], dict[str, Proxy]]:
    doc = yaml.safe_load(Path(path).read_text())
    proxies = {n: _load_proxy(n, p["config"], p.get("version")) for n, p in doc["proxies"].items()}
    return _models(doc), proxies


def proxy_record(proxies: dict[str, Proxy], names) -> dict[str, dict]:
    """{name: {port, version}} of the named proxies: the port from the base URL, the declared version."""
    return {n: {"port": urlsplit(proxies[n].base_url).port, "version": proxies[n].version} for n in sorted(names)}
