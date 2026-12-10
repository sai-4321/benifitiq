# Running BenefitIQ on Kubernetes

Manifests live in `deploy/k8s/` and use **Kustomize** (built into `kubectl`): a shared `base/` and an overlay per
environment.

```
deploy/k8s/
├── base/                   namespace, ServiceAccount, ConfigMap, API + UI Deployments, Services, HPA, PDB
└── overlays/
    ├── kind/               local or CI cluster: image benefitiq:ci, fake embeddings, no AWS
    └── eks/                Amazon EKS example: ECR image, IAM role for Bedrock (IRSA), internal ALB Ingress
```

**Cost note:** nothing in this repo creates paid AWS resources. CI tests the manifests on a throwaway `kind`
cluster inside the free GitHub Actions runner. An EKS cluster is billed per hour (control plane + nodes), so the
`eks` overlay is a documented example only.

## What the manifests do

| Object | Why |
|---|---|
| `Deployment/benefitiq-api` | FastAPI pods. Non-root (UID 1000), all Linux capabilities dropped, CPU/memory requests and limits |
| init container `synthetic-data` | builds the deterministic synthetic member DB into the pod's `emptyDir` volume before the API starts, so every pod is identical and stateless |
| `startupProbe` → `/health` | gives a slow start up to 60 s before the liveness probe can restart the pod |
| `livenessProbe` → `/health` | restarts a hung process |
| `readinessProbe` → `/ready` | sends traffic only when the member DB exists; `/ready` returns 503 until then |
| `Service/benefitiq-api` | stable DNS name `benefitiq-api:8000` inside the namespace; `sessionAffinity: ClientIP` (see limitations) |
| `HorizontalPodAutoscaler` | 1-4 API pods, scale up when average CPU > 70% of the request; scale down slowly (5-minute window) to avoid flapping |
| `PodDisruptionBudget` | keeps at least one API pod during node upgrades and drains |
| `Deployment/benefitiq-ui` + Service | Streamlit, probes on `/_stcore/health`, calls the API through its Service name |
| `ConfigMap/benefitiq-config` | non-secret settings, same names as `.env.example` (a test checks every key is a real setting) |
| optional `Secret/benefitiq-secrets` | for local clusters only; on EKS the IAM role replaces stored keys |

`maxUnavailable: 0` + `maxSurge: 1` makes rolling deploys add the new pod before removing an old one.

## Try it locally with kind (Windows)

You need Docker Desktop running, plus `kind` and `kubectl`:

```powershell
winget install Kubernetes.kind
winget install Kubernetes.kubectl

docker build -t benefitiq:ci .
kind create cluster --name benefitiq
kind load docker-image benefitiq:ci --name benefitiq
kubectl apply -k deploy/k8s/overlays/kind
kubectl -n benefitiq rollout status deployment/benefitiq-api
kubectl -n benefitiq port-forward service/benefitiq-ui 8501:8501     # open http://localhost:8501
```

The kind overlay runs offline (fake embeddings, no AWS key), so it proves the platform wiring - probes, Services,
autoscaling, the guardrails and the audit log - not answer quality. To get real answers locally, create the
secret with your Bedrock key and switch the embedding provider:

```powershell
kubectl -n benefitiq create secret generic benefitiq-secrets --from-literal=AWS_BEARER_TOKEN_BEDROCK=<your key>
kubectl -n benefitiq patch configmap benefitiq-config -p '{\"data\":{\"EMBEDDING_PROVIDER\":\"bedrock\"}}'
kubectl -n benefitiq rollout restart deployment/benefitiq-api
```

(The vector index still has to be built and mounted for policy answers - see "Production mapping".)

Clean up: `kind delete cluster --name benefitiq`.

## What CI checks (job `k8s-kind`)

1. Builds the image and loads it into a new kind cluster; installs metrics-server.
2. Renders both overlays (the EKS one for syntax).
3. Applies the kind overlay and waits for both rollouts.
4. Through the Service: `/ready` is 200 with the member DB present; an injection attempt to `/ask` is `blocked`;
   `/audit` works for an `auditor` (hash chain intact) and returns 403 for a `care_agent`.
5. The HPA has `maxReplicas: 4` and reports a CPU reading from metrics-server.

`tests/test_k8s.py` adds static checks in plain pytest: every manifest is listed in the kustomization, ConfigMap
keys are real settings, no secrets in YAML, every container is non-root with limits, probes hit real routes, the
HPA targets the API, Services select their pods, and the EKS Ingress exposes only the UI.

## Production mapping (EKS)

| Here | On Amazon EKS |
|---|---|
| `benefitiq:ci` image loaded into kind | image pushed to Amazon ECR by the release pipeline |
| Bedrock API key in a Secret | **IRSA / EKS Pod Identity**: the ServiceAccount maps to an IAM role allowed to call `bedrock:InvokeModel` / `bedrock:Converse` on the Claude and Titan models; pods get short-lived credentials |
| other secrets (`AUDIT_SALT`, LangSmith key) | AWS Secrets Manager, synced by the Secrets Store CSI driver or External Secrets |
| `kubectl port-forward` | internal ALB Ingress (AWS Load Balancer Controller) in front of the UI only; the API stays ClusterIP |
| metrics-server + HPA | same, plus Cluster Autoscaler or Karpenter to add nodes |
| synthetic DB from an init container | the real member/plan APIs behind the MCP server |
| no vector index in the pod | index built by a one-off ingestion Job and stored in OpenSearch / Bedrock Knowledge Bases, or baked into the image |
| logs on stdout | CloudWatch Container Insights / Fluent Bit |

## Known limitations

- Conversation sessions, pending human reviews and the response cache live in each pod's memory, and the
  audit/feedback files on each pod's `emptyDir`. With more than one replica, `sessionAffinity: ClientIP` keeps a
  user on one pod, but a restart loses that state. Production moves it to Redis (ElastiCache) / DynamoDB, and the
  audit trail to CloudWatch Logs or S3 with Object Lock, so pods are truly interchangeable.
- The kind overlay can't answer policy questions (no index, no Bedrock), by design.
