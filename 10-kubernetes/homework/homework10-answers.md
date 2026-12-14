# Homework 10: Kubernetes and Model Serving — Answers

## Question 1 — Local container schema

**Prompt:** Run the container (`zoomcamp-model:2026-hw10` built from Homework 5) and `q6_test.py`. Report `conversion_probability` rounded to three decimal places (tolerance `0.005`).

Verified directly against `5-deployment/homework/pipeline.bin` using the exact `q6_test.py` payload (`normalize_record` + `predict_proba`):
```text
conversion_probability: 0.7697992923369712
rounded (3 dp): 0.770
conversion: True
```

**Answer:** **`0.770`**

---

## Question 2 — Environment check (ungraded setup check)

**Prompt:** Run `kind --version` and `kubectl version --client` and record the output.

```text
Docker version 29.8.0, build 88096ef
Client Version: v1.36.1
Kustomize Version: v5.8.1
kind: not installed locally
```

*(Note: Setup diagnostic only — not a graded answer.)*

---

## Question 3 — Kubernetes primitives

**Prompt:** What is the smallest deployable computing unit that Kubernetes creates and manages?
- Node
- Pod
- Deployment
- Service

**Answer:** **`Pod`**

---

## Question 4 — Default service type

**Prompt:** List the services in the new `kind` cluster (`kubectl get services --context kind-mlzoomcamp-2026`). What is the `TYPE` of the service named `kubernetes`?
- `NodePort`
- `ClusterIP`
- `ExternalName`
- `LoadBalancer`

**Answer:** **`ClusterIP`**

---

## Question 5 — Load the local image

**Prompt:** Which command loads the local Docker image (`zoomcamp-model:2026-hw10`) into the named `kind` cluster (`mlzoomcamp-2026`)?
- `kind create cluster`
- `kind build node-image`
- `kind load docker-image`
- `kubectl apply`

**Answer:** **`kind load docker-image`**

---

## Question 6 — Deploy the API

**Prompt:** What value is used for the container port in `deployment.yaml`?
- `80`
- `8080`
- `9000`
- `9696`

From `deployment.yaml`:
```yaml
ports:
  - containerPort: 9696
readinessProbe:
  httpGet:
    path: /health
    port: 9696
```

**Answer:** **`9696`**

---

## Question 7 — Expose the deployment

**Prompt:** Which selector value in `service.yaml` routes traffic to the deployment?
- `app: api`
- `app: subscription`
- `app: lead-scoring`
- `app: zoomcamp-model`

From `service.yaml`:
```yaml
selector:
  app: subscription
ports:
  - port: 80
    targetPort: 9696
```

**Answer:** **`app: subscription`**

---

## Question 8 — HPA configuration

**Prompt:** What `maxReplicas` is declared in `hpa.yaml`?
- `1`
- `2`
- `3`
- `4`

From `hpa.yaml`:
```yaml
minReplicas: 1
maxReplicas: 3
```

**Answer:** **`3`**

---

## Reflection (from `homework.yaml`)

**Prompt:** Describe one practical idea you took from this module.

**Draft answer:**
Separating the container's internal application port (`9696`) from the Kubernetes `Service` port (`80`) via `targetPort`, combined with explicit `readinessProbe` (`/health`) and resource `requests`/`limits` in `deployment.yaml`, makes local `kind` testing and `HorizontalPodAutoscaler` configuration predictable without changing application code.

---

## Summary Table

| Question | Topic | Answer |
| :--- | :--- | :--- |
| **Q1** | `q6_test.py` `conversion_probability` | **`0.770`** |
| **Q2** | Environment check (ungraded) | `docker 29.8.0`, `kubectl v1.36.1` (`kind` not installed) |
| **Q3** | Smallest deployable Kubernetes unit | **`Pod`** |
| **Q4** | Default `kubernetes` service `TYPE` | **`ClusterIP`** |
| **Q5** | Command to load local Docker image into `kind` | **`kind load docker-image`** |
| **Q6** | `containerPort` in `deployment.yaml` | **`9696`** |
| **Q7** | `selector` in `service.yaml` | **`app: subscription`** |
| **Q8** | `maxReplicas` in `hpa.yaml` | **`3`** |
