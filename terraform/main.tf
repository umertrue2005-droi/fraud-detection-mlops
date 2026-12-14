# Infrastructure as Code for the fraud detection platform.
# Provisions on the local Minikube cluster:
#   - namespaces (fraud-detection, monitoring)
#   - resource quota for the app namespace
#   - Prometheus (Helm chart) with Kubernetes pod auto-discovery
#   - Grafana (Helm chart) with Prometheus datasource + dashboard pre-loaded
#
#   cd terraform && terraform init && terraform apply

terraform {
  required_version = ">= 1.5.0"
  required_providers {
    kubernetes = {
      source  = "hashicorp/kubernetes"
      version = "~> 2.35"
    }
    helm = {
      source  = "hashicorp/helm"
      version = "~> 2.17"
    }
  }
}

provider "kubernetes" {
  config_path    = pathexpand(var.kubeconfig_path)
  config_context = var.kube_context
}

provider "helm" {
  kubernetes {
    config_path    = pathexpand(var.kubeconfig_path)
    config_context = var.kube_context
  }
}

# ---------------- Namespaces ----------------
resource "kubernetes_namespace" "app" {
  metadata {
    name   = var.app_namespace
    labels = { project = "fraud-detection", managed-by = "terraform" }
  }
}

resource "kubernetes_namespace" "monitoring" {
  metadata {
    name   = "monitoring"
    labels = { project = "fraud-detection", managed-by = "terraform" }
  }
}

resource "kubernetes_resource_quota" "app" {
  metadata {
    name      = "fraud-detection-quota"
    namespace = kubernetes_namespace.app.metadata[0].name
  }
  spec {
    hard = {
      pods              = "12"
      "requests.cpu"    = "2"
      "requests.memory" = "3Gi"
      "limits.cpu"      = "4"
      "limits.memory"   = "6Gi"
    }
  }
}

# ---------------- Prometheus ----------------
resource "helm_release" "prometheus" {
  name       = "prometheus"
  repository = "https://prometheus-community.github.io/helm-charts"
  chart      = "prometheus"
  namespace  = kubernetes_namespace.monitoring.metadata[0].name
  timeout    = 600

  values = [yamlencode({
    alertmanager               = { enabled = false }
    "kube-state-metrics"       = { enabled = false }
    "prometheus-node-exporter" = { enabled = false }
    "prometheus-pushgateway"   = { enabled = false }
    server = {
      global           = { scrape_interval = "5s", scrape_timeout = "4s" }
      persistentVolume = { enabled = false }
      service          = { type = "NodePort", nodePort = 30090 }
    }
  })]
}

# ---------------- Grafana ----------------
resource "helm_release" "grafana" {
  name       = "grafana"
  repository = "https://grafana.github.io/helm-charts"
  chart      = "grafana"
  namespace  = kubernetes_namespace.monitoring.metadata[0].name
  timeout    = 600
  depends_on = [helm_release.prometheus]

  values = [yamlencode({
    adminPassword = var.grafana_admin_password
    service       = { type = "NodePort", nodePort = 30030 }
    datasources = {
      "datasources.yaml" = {
        apiVersion = 1
        datasources = [{
          name      = "Prometheus"
          uid       = "prometheus"
          type      = "prometheus"
          access    = "proxy"
          url       = "http://prometheus-server.monitoring.svc.cluster.local"
          isDefault = true
        }]
      }
    }
    dashboardProviders = {
      "dashboardproviders.yaml" = {
        apiVersion = 1
        providers = [{
          name            = "default"
          folder          = "MLOps"
          type            = "file"
          disableDeletion = false
          options         = { path = "/var/lib/grafana/dashboards/default" }
        }]
      }
    }
    dashboards = {
      default = {
        fraud-detection = {
          json = file("${path.module}/../monitoring/grafana/dashboards/fraud-detection.json")
        }
      }
    }
  })]
}
