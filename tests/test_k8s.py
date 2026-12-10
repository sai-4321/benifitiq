"""BIQ-25: static checks of the Kubernetes manifests, plus the /ready endpoint.

The real deployment test runs in CI on a kind cluster (.github/workflows/ci.yml, job k8s-kind). These checks run
in plain pytest and catch the mistakes that are easy to make in YAML: a ConfigMap key with a typo (silently
ignored by the app), a probe pointing at a route that doesn't exist, an HPA aimed at the wrong Deployment, or a
container without resource limits.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from app.config import Settings

K8S = Path(__file__).resolve().parent.parent / "deploy" / "k8s"


def load(path: Path) -> list[dict]:
    return [d for d in yaml.safe_load_all(path.read_text(encoding="utf-8")) if d]


BASE = {doc["kind"] + "/" + doc["metadata"]["name"]: doc
        for f in sorted((K8S / "base").glob("*.yaml")) if f.name != "kustomization.yaml" for doc in load(f)}


def deployments() -> list[dict]:
    return [d for d in BASE.values() if d["kind"] == "Deployment"]


def containers(dep: dict) -> list[dict]:
    spec = dep["spec"]["template"]["spec"]
    return spec.get("initContainers", []) + spec["containers"]


def test_kustomization_lists_every_manifest():
    kust = load(K8S / "base" / "kustomization.yaml")[0]
    files = {f.name for f in (K8S / "base").glob("*.yaml")} - {"kustomization.yaml"}
    assert set(kust["resources"]) == files


def test_configmap_keys_are_real_settings():
    """A typo like EMBEDING_PROVIDER would be ignored by the app (extra='ignore'), so catch it here."""
    known = {name.upper() for name in Settings.model_fields}
    data = BASE["ConfigMap/benefitiq-config"]["data"]
    assert set(data) <= known, set(data) - known
    assert all(isinstance(v, str) for v in data.values())   # ConfigMap values must be strings


def test_no_secrets_in_manifests():
    text = "\n".join(f.read_text() for f in K8S.rglob("*.yaml")).upper()
    for secret in ("AWS_BEARER_TOKEN_BEDROCK", "AWS_SECRET_ACCESS_KEY", "LANGSMITH_API_KEY", "ABSK"):
        assert secret not in text


@pytest.mark.parametrize("dep", deployments(), ids=lambda d: d["metadata"]["name"])
def test_every_container_is_locked_down_and_sized(dep):
    pod = dep["spec"]["template"]["spec"]
    assert pod["securityContext"]["runAsNonRoot"] is True and pod["securityContext"]["runAsUser"] == 1000
    for c in containers(dep):
        assert c["image"] == "benefitiq", "use the kustomize image name; overlays set registry and tag"
        for kind in ("requests", "limits"):
            assert {"cpu", "memory"} <= set(c["resources"][kind])
        assert c["securityContext"]["allowPrivilegeEscalation"] is False
        assert c["securityContext"]["capabilities"]["drop"] == ["ALL"]


def test_api_probes_hit_real_routes():
    from app.api.main import app

    routes = {r.path for r in app.routes}
    api = BASE["Deployment/benefitiq-api"]["spec"]["template"]["spec"]["containers"][0]
    probes = {name: api[name]["httpGet"]["path"] for name in ("startupProbe", "livenessProbe", "readinessProbe")}
    assert probes == {"startupProbe": "/health", "livenessProbe": "/health", "readinessProbe": "/ready"}
    assert set(probes.values()) <= routes


def test_hpa_targets_the_api_and_scales_on_cpu():
    hpa = BASE["HorizontalPodAutoscaler/benefitiq-api"]["spec"]
    assert hpa["scaleTargetRef"] == {"apiVersion": "apps/v1", "kind": "Deployment", "name": "benefitiq-api"}
    assert 1 <= hpa["minReplicas"] < hpa["maxReplicas"]
    assert hpa["metrics"][0]["resource"]["name"] == "cpu"
    api = BASE["Deployment/benefitiq-api"]["spec"]["template"]["spec"]["containers"][0]
    assert "cpu" in api["resources"]["requests"]          # utilization targets need a CPU request


def test_services_select_their_pods():
    for name in ("benefitiq-api", "benefitiq-ui"):
        svc = BASE[f"Service/{name}"]["spec"]
        labels = BASE[f"Deployment/{name}"]["spec"]["template"]["metadata"]["labels"]
        assert svc["selector"].items() <= labels.items()
    ui = BASE["Deployment/benefitiq-ui"]["spec"]["template"]["spec"]["containers"][0]
    assert {"name": "API_URL", "value": "http://benefitiq-api:8000"} in ui["env"]


def test_init_container_builds_the_db_where_the_api_reads_it():
    pod = BASE["Deployment/benefitiq-api"]["spec"]["template"]["spec"]
    init, api = pod["initContainers"][0], pod["containers"][0]
    assert init["command"][-1] == "scripts/generate_synthetic_data.py"
    assert init["volumeMounts"] == api["volumeMounts"]
    assert BASE["ConfigMap/benefitiq-config"]["data"]["MEMBER_DB_PATH"].startswith(api["volumeMounts"][0]["mountPath"])


def test_overlays():
    kind = load(K8S / "overlays" / "kind" / "kustomization.yaml")[0]
    assert kind["images"][0]["newTag"] == "ci" and "EMBEDDING_PROVIDER" in kind["patches"][0]["patch"]
    eks = load(K8S / "overlays" / "eks" / "kustomization.yaml")[0]
    assert "eks.amazonaws.com/role-arn" in eks["patches"][0]["patch"]          # IRSA, not a stored key
    ingress = load(K8S / "overlays" / "eks" / "ingress.yaml")[0]
    assert ingress["metadata"]["annotations"]["alb.ingress.kubernetes.io/scheme"] == "internal"
    backends = {p["backend"]["service"]["name"] for r in ingress["spec"]["rules"] for p in r["http"]["paths"]}
    assert backends == {"benefitiq-ui"}                                       # the API is never exposed


# ---------------------------------------------------------------- /ready
def test_ready_endpoint(set_settings, tmp_path, member_db):
    from app.api.main import app

    with TestClient(app) as client:
        ok = client.get("/ready")
        assert ok.status_code == 200 and ok.json()["checks"]["member_db"] is True
        set_settings(member_db_path=str(tmp_path / "missing.db"))
        down = client.get("/ready")
        assert down.status_code == 503 and down.json()["ready"] is False
        assert client.get("/health").status_code == 200        # liveness stays up: don't restart, just wait
