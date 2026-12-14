output "app_namespace" {
  value = kubernetes_namespace.app.metadata[0].name
}

output "access_urls" {
  description = "Run `minikube ip` and use these NodePorts"
  value = {
    fraud_api  = "http://<minikube-ip>:30080/docs"
    prometheus = "http://<minikube-ip>:30090"
    grafana    = "http://<minikube-ip>:30030  (admin / your grafana_admin_password)"
  }
}
