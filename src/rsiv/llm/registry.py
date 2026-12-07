"""Model and proxy registry. Proxy keys are read from the proxy YAMLs at load time, never stored elsewhere."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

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


def _load_proxy(name: str, config: str) -> Proxy:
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
    return Proxy(name=name, base_url=f"http://127.0.0.1:{port}", config_path=str(path), api_key=key)


def load_registry(path: Path = REPO / "configs/models.yaml") -> tuple[dict[str, ModelSpec], dict[str, Proxy]]:
    doc = yaml.safe_load(Path(path).read_text())
    proxies = {n: _load_proxy(n, p["config"]) for n, p in doc["proxies"].items()}
    models = {}
    for name, m in doc["models"].items():
        if m["proxy"] not in proxies:
            raise ValueError(f"model {name!r} names unknown proxy {m['proxy']!r}")
        models[name] = ModelSpec(name=name, request_id=name, family=m["family"],
                                 proxy=m["proxy"], params=dict(m.get("params") or {}))
    return models, proxies
