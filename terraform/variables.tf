variable "kubeconfig_path" {
  description = "Path to kubeconfig"
  type        = string
  default     = "~/.kube/config"
}

variable "kube_context" {
  description = "kubectl context to deploy into"
  type        = string
  default     = "minikube"
}

variable "app_namespace" {
  description = "Namespace for the fraud detection API"
  type        = string
  default     = "fraud-detection"
}

variable "grafana_admin_password" {
  description = "Grafana admin password"
  type        = string
  default     = "admin"
  sensitive   = true
}
