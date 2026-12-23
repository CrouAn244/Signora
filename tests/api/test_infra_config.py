"""Bất biến của hạ tầng đọc từ tệp cấu hình thật, không cần Docker."""

import json
import re
from pathlib import Path
from typing import Any

import pytest

from services.api.metrics import Metrics

yaml: Any = pytest.importorskip("yaml")
ROOT = Path(__file__).resolve().parents[2]
COMPOSE: dict[str, Any] = yaml.safe_load((ROOT / "infra/compose.yaml").read_text(encoding="utf-8"))
SERVICES: dict[str, dict[str, Any]] = COMPOSE["services"]
DIGEST = re.compile(r"@sha256:[0-9a-f]{64}$")


def test_every_port_is_loopback_and_as_documented() -> None:
    ports = {name: port for name, s in SERVICES.items() for port in s.get("ports", [])}
    assert ports == {
        "postgres": "127.0.0.1:5433:5432",
        "mlflow": "127.0.0.1:5001:5000",
        "api": "127.0.0.1:8000:8000",
        "prometheus": "127.0.0.1:9090:9090",
        "grafana": "127.0.0.1:3001:3000",
    }


def test_images_are_pinned_by_digest() -> None:
    for name, service in SERVICES.items():
        if "build" not in service:
            assert DIGEST.search(service["image"]), name
    dockerfile = (ROOT / "infra/Dockerfile.api").read_text(encoding="utf-8")
    bases = re.findall(r"^FROM (\S+)", dockerfile, re.M)
    assert bases and all(DIGEST.search(base) for base in bases)
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    assert ci["jobs"]["postgres"]["services"]["postgres"]["image"] == SERVICES["postgres"]["image"]


def test_memory_is_capped_under_five_gigabytes() -> None:
    units = {"m": 1, "g": 1024}
    limits = {name: s["mem_limit"] for name, s in SERVICES.items()}
    assert sum(int(v[:-1]) * units[v[-1]] for v in limits.values()) <= 5 * 1024


def test_only_needed_services_reach_database() -> None:
    assert {n for n, s in SERVICES.items() if "db" in s["networks"]} == {
        "postgres",
        "mlflow",
        "migrate",
        "api",
    }


def test_api_mounts_are_read_only_and_no_secret_in_example() -> None:
    assert all(v["read_only"] for v in SERVICES["api"]["volumes"])
    assert SERVICES["api"]["read_only"] is True
    example = (ROOT / "infra/.env.example").read_text(encoding="utf-8")
    assert re.findall(r"^\w*PASSWORD=(.*)$", example, re.M) == [""] * 4
    used = set(re.findall(r"\$\{(\w+)", (ROOT / "infra/compose.yaml").read_text(encoding="utf-8")))
    assert used == set(re.findall(r"^(\w+)=", example, re.M))


def test_dashboard_queries_only_existing_metrics() -> None:
    path = ROOT / "infra/grafana/dashboards/signora.json"
    dashboard = json.loads(path.read_text(encoding="utf-8"))
    queries = " ".join(t["expr"] for p in dashboard["panels"] for t in p["targets"])
    used = {re.sub(r"_bucket$", "", name) for name in re.findall(r"\bsignora_\w+", queries)}
    exported = {
        family.name + ("_total" if family.type == "counter" else "")
        for family in Metrics().registry.collect()
    }
    assert used and used <= exported, used - exported
