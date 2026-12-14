# Module 10 Homework: Kubernetes and Model Serving

This directory contains the Kubernetes manifests and solutions for **Homework 10** of **ML Zoomcamp 2026**—deploying the lead-scoring FastAPI service from [5-deployment/homework](../../5-deployment/homework) onto a local `kind` Kubernetes cluster.

## Files

- `homework.md` / `homework.yaml`: Official 2026 homework instructions and metadata.
- `deployment.yaml`: `Deployment` (`subscription`) running `zoomcamp-model:2026-hw10` on container port `9696` with `/health` readiness probe and CPU/memory resource requests and limits.
- `service.yaml`: `ClusterIP` `Service` (`subscription`) mapping port `80` to `targetPort: 9696` using selector `app: subscription`.
- `hpa.yaml`: `HorizontalPodAutoscaler` (`autoscaling/v2`, `subscription-hpa`) targeting 20% CPU utilization with `minReplicas: 1` and `maxReplicas: 3`.
- `homework10-answers.md`: Completed homework answers and verification notes.

## Quickstart

### 1. Build the Docker image (from `5-deployment/homework`)

```bash
cd ../../5-deployment/homework
docker build -t zoomcamp-model:2026-hw10 .
```

### 2. Create the `kind` cluster and load the image

```bash
cd ../../10-kubernetes/homework
kind create cluster --name mlzoomcamp-2026
kind load docker-image zoomcamp-model:2026-hw10 --name mlzoomcamp-2026
```

### 3. Deploy, expose, and configure autoscaling

```bash
kubectl apply -f deployment.yaml --context kind-mlzoomcamp-2026
kubectl rollout status deployment/subscription --context kind-mlzoomcamp-2026

kubectl apply -f service.yaml --context kind-mlzoomcamp-2026
kubectl apply -f hpa.yaml --context kind-mlzoomcamp-2026
```

### 4. Test via port-forwarding

```bash
kubectl port-forward service/subscription 9696:80 --context kind-mlzoomcamp-2026
python ../../5-deployment/homework/q6_test.py
```

Expected output:
```text
{'conversion_probability': 0.769799, 'conversion': True}
```

### 5. Clean up

```bash
kind delete cluster --name mlzoomcamp-2026
```
