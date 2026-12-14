# Real-Time Fraud Detection System using MLOps

A Random Forest (Scikit-learn) model that classifies financial transactions as **Fraudulent** or **Legitimate** in real time, with a full MLOps pipeline:

| Stage | Tool | Where in repo |
|---|---|---|
| Training + experiment tracking + model registry | MLflow | `src/train.py` |
| Prediction API | FastAPI | `app/main.py` |
| Containerization | Docker | `Dockerfile`, `docker-compose.yml` |
| Orchestration + scaling (3 replicas) | Kubernetes Deployment → ReplicaSet | `k8s/` |
| Infrastructure as Code | Terraform (namespaces, quota, Prometheus, Grafana) | `terraform/` |
| CI/CD | Jenkins + GitHub | `Jenkinsfile` |
| Monitoring + dashboards | Prometheus + Grafana | `monitoring/` |

## Architecture

```
                      ┌──────────── CI/CD ─────────────┐
 GitHub ──webhook──▶ Jenkins: train → test → quality gate → docker build → deploy
                                                                      │
 Terraform ──provisions──▶ ┌──────────── Minikube cluster ──────────────▼───────────┐
                           │ ns: fraud-detection                                    │
 User ──POST /predict──▶   │   Service (NodePort 30080)                             │
       ◀── Fraudulent /    │     └─ Deployment → ReplicaSet → 3 × Pod (FastAPI+RF)  │
           Legitimate      │                                     │ /metrics         │
                           │ ns: monitoring                      ▼                  │
                           │   Prometheus (30090) ──────▶ Grafana (30030)           │
                           └────────────────────────────────────────────────────────┘
 MLflow (tracking + registry) ◀── src/train.py ──▶ models/model.joblib (baked into image)
```

## Dataset

Features: `distance_from_home`, `distance_from_last_transaction`, `ratio_to_median_purchase_price`, `repeat_retailer`, `used_chip`, `used_pin_number`, `online_order` → target `fraud`.

- By default a realistic **synthetic** dataset (50,000 rows, ~8.7% fraud) is generated, so it works offline.
- To use real data, download Kaggle's **"Credit Card Fraud"** dataset (`card_transdata.csv`, by Dhanush Narayanan R) into `data/`. Training picks it up automatically.

---

## Prerequisites

Install: **Python 3.11+**, **Docker Desktop**, **Minikube**, **kubectl**, **Terraform**, **Git**, **Jenkins**.

> **Windows users:** run everything inside **WSL2 (Ubuntu)** with Docker Desktop's WSL integration turned on. The Jenkinsfile uses Linux `sh` commands.

---

## Step 1 — Train the model (MLflow)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train                # or: python -m src.train --data data/card_transdata.csv
mlflow ui --backend-store-uri sqlite:///mlflow.db    # open http://localhost:5000
```
In MLflow you'll see the run's params, metrics (accuracy, precision, recall, F1, ROC-AUC), the confusion matrix, feature importance, and the registered model `fraud-detection-rf`.

Try different hyperparameters to compare runs in MLflow:
```bash
python -m src.train --n-estimators 50 --max-depth 6
python -m src.train --n-estimators 300 --max-depth 16
```

## Step 2 — Run and test the API locally

```bash
pytest -q
uvicorn app.main:app --reload      # open http://localhost:8000/docs
```

## Step 3 — Quick Docker run (API + Prometheus + Grafana)

```bash
docker compose up --build
python scripts/load_test.py --url http://localhost:8000 --seconds 60
```
- API docs: http://localhost:8000/docs
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (admin/admin) → Dashboards → MLOps → *Fraud Detection - MLOps Monitoring*

Stop it with `docker compose down` before moving to Kubernetes.

## Step 4 — Start Kubernetes and provision with Terraform

```bash
minikube start --cpus=4 --memory=6g
cd terraform
terraform init
terraform apply          # type 'yes'
cd ..
```
This creates the `fraud-detection` and `monitoring` namespaces, a resource quota, Prometheus and Grafana (with the dashboard pre-loaded).

## Step 5 — Deploy the app to Kubernetes (manual first time)

```bash
docker build -t fraud-detection-api:latest .
minikube image load fraud-detection-api:latest
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
kubectl rollout status deployment/fraud-api -n fraud-detection
kubectl get deploy,rs,pods,svc -n fraud-detection

minikube ip                       # e.g. 192.168.49.2
python scripts/load_test.py --url http://$(minikube ip):30080 --seconds 120
```
> **Windows/WSL or Mac:** the Minikube IP is usually not reachable. Use port-forwarding instead (each in its own terminal):
> ```bash
> kubectl port-forward svc/fraud-api 8080:80 -n fraud-detection          # http://localhost:8080/docs
> kubectl port-forward svc/prometheus-server 9090:80 -n monitoring       # http://localhost:9090
> kubectl port-forward svc/grafana 3000:80 -n monitoring                 # http://localhost:3000
> python scripts/load_test.py --url http://localhost:8080 --seconds 120
> ```

URLs: API `:30080/docs`, Prometheus `:30090`, Grafana `:30030` (admin/admin).

## Step 6 — CI/CD with Jenkins + GitHub

1. Push this folder to a new GitHub repository.
2. Run Jenkins on the same machine as Minikube (inside WSL on Windows) and give it access to Docker:
   `sudo usermod -aG docker jenkins` and copy `~/.kube` and `~/.minikube` to the jenkins user (or run Jenkins as your own user).
3. Jenkins → New Item → **Pipeline** → *Pipeline script from SCM* → Git → your repo URL → Script Path `Jenkinsfile`.
4. Optional: add a GitHub webhook (`http://<jenkins>/github-webhook/`) and tick *GitHub hook trigger*. Use **ngrok** if Jenkins is on your laptop.
5. Click **Build with Parameters**.

Pipeline stages: Checkout → Setup Python → Train Model (MLflow) → Unit Tests → **Model Quality Gate** (blocks deploy if ROC-AUC < 0.90) → Build Docker Image → Publish (Minikube or Docker Hub) → Deploy to Kubernetes (rolling update) → Smoke Test. If it fails, it rolls back automatically.

---

## Viva / demo commands

```bash
# ReplicaSet created by the Deployment
kubectl get rs -n fraud-detection

# Self-healing: delete a pod, watch a new one appear
kubectl delete pod <pod-name> -n fraud-detection
kubectl get pods -n fraud-detection -w

# Scaling
kubectl scale deployment fraud-api --replicas=5 -n fraud-detection

# Load balancing: the "served_by" field shows different pods
curl -X POST http://$(minikube ip):30080/predict -H "Content-Type: application/json" -d @scripts/sample_transaction.json

# Rollout history and rollback
kubectl rollout history deployment/fraud-api -n fraud-detection
kubectl rollout undo deployment/fraud-api -n fraud-detection

# Standalone ReplicaSet demo
kubectl apply -f k8s/replicaset-demo.yaml
```

Optional autoscaling: `minikube addons enable metrics-server && kubectl apply -f k8s/hpa.yaml`

## API reference

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness/readiness check |
| GET | `/model-info` | MLflow run ID, metrics, training time |
| POST | `/predict` | Classify one transaction |
| POST | `/predict/batch` | Classify up to 1000 transactions |
| GET | `/metrics` | Prometheus metrics |

Example response:
```json
{"prediction": "Fraudulent", "is_fraud": true, "fraud_probability": 0.9982,
 "threshold": 0.5, "model_run_id": "f051e8...", "served_by": "fraud-api-7c9d8-abcde"}
```

## Monitoring metrics

`fraud_predictions_total{result}`, `fraud_probability` (histogram), `http_requests_total{method,path,status}`, `http_request_duration_seconds` (histogram), `model_loaded`.
Grafana panels: total predictions, fraud rate, running replicas, p95 latency, predictions/sec by result, requests per pod, latency percentiles, HTTP errors.

## Screenshots to capture for your report

1. MLflow runs comparison and the registered model
2. FastAPI `/docs` with a Fraudulent and a Legitimate prediction
3. `docker images` / `docker ps`
4. `terraform apply` output
5. `kubectl get deploy,rs,pods,svc -n fraud-detection` and the self-healing demo
6. Jenkins Stage View (all green) and test results
7. Prometheus Targets page (pods UP)
8. Grafana dashboard under load

## Troubleshooting

- **`ErrImageNeverPull` / `ImagePullBackOff`**: you forgot `minikube image load <image>`, or the tag doesn't match.
- **Pods `Pending`**: give Minikube more resources (`minikube delete && minikube start --cpus=4 --memory=6g`).
- **Jenkins `permission denied` on docker.sock**: add jenkins to the docker group and restart Jenkins.
- **Jenkins can't find kubectl context**: the jenkins user needs its own `~/.kube/config` pointing at Minikube.
- **Grafana dashboard empty**: send traffic with `scripts/load_test.py` and wait about 30 seconds. Check Prometheus → Status → Targets.
