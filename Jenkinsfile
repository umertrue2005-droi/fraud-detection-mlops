// CI/CD pipeline: Train -> Test -> Quality gate -> Build image -> Deploy to Kubernetes -> Smoke test
// Agent needs: python3, docker, kubectl, minikube (Linux / WSL / macOS)
pipeline {
    agent any

    parameters {
        booleanParam(name: 'PUSH_TO_DOCKERHUB', defaultValue: false,
                     description: 'Push the image to Docker Hub instead of loading it into Minikube')
        string(name: 'DOCKERHUB_USER', defaultValue: '', description: 'Docker Hub username (only if pushing)')
        string(name: 'MIN_ROC_AUC', defaultValue: '0.90', description: 'Quality gate: minimum ROC-AUC to deploy')
    }

    environment {
        APP_NAME  = 'fraud-detection-api'
        NAMESPACE = 'fraud-detection'
        TAG       = "${env.BUILD_NUMBER}"
        MLFLOW_DISABLE_TELEMETRY = 'true'
    }

    options {
        timestamps()
        timeout(time: 30, unit: 'MINUTES')
        buildDiscarder(logRotator(numToKeepStr: '10'))
    }

    stages {
        stage('Checkout') {
            steps { checkout scm }
        }

        stage('Setup Python') {
            steps {
                sh '''
                    python3 -m venv .venv
                    . .venv/bin/activate
                    pip install --upgrade pip -q
                    pip install -r requirements.txt -q
                '''
            }
        }

        stage('Train Model (MLflow)') {
            steps {
                sh '''
                    . .venv/bin/activate
                    python -m src.train
                    cat models/metadata.json
                '''
                archiveArtifacts artifacts: 'models/*', fingerprint: true
            }
        }

        stage('Unit Tests') {
            steps {
                sh '''
                    . .venv/bin/activate
                    mkdir -p reports
                    pytest -q --junitxml=reports/junit.xml
                '''
            }
            post { always { junit 'reports/junit.xml' } }
        }

        stage('Model Quality Gate') {
            steps {
                sh '''
                    . .venv/bin/activate
                    python -c "import json,sys; m=json.load(open('models/metadata.json'))['metrics']; print('ROC-AUC:', m['roc_auc']); sys.exit(0 if m['roc_auc'] >= float('${MIN_ROC_AUC}') else 1)"
                '''
            }
        }

        stage('Build Docker Image') {
            steps {
                script {
                    env.IMAGE = params.PUSH_TO_DOCKERHUB ?
                        "${params.DOCKERHUB_USER}/${APP_NAME}:${TAG}" : "${APP_NAME}:${TAG}"
                }
                sh 'docker build -t $IMAGE .'
            }
        }

        stage('Publish Image') {
            steps {
                script {
                    if (params.PUSH_TO_DOCKERHUB) {
                        withCredentials([usernamePassword(credentialsId: 'dockerhub-creds',
                                usernameVariable: 'DH_USER', passwordVariable: 'DH_PASS')]) {
                            sh '''
                                echo "$DH_PASS" | docker login -u "$DH_USER" --password-stdin
                                docker push $IMAGE
                            '''
                        }
                    } else {
                        sh 'minikube image load $IMAGE'
                    }
                }
            }
        }

        stage('Deploy to Kubernetes') {
            steps {
                sh '''
                    kubectl get ns $NAMESPACE || kubectl apply -f k8s/namespace.yaml
                    kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
                    kubectl set image deployment/fraud-api fraud-api=$IMAGE -n $NAMESPACE
                    kubectl rollout status deployment/fraud-api -n $NAMESPACE --timeout=180s
                    kubectl get deploy,rs,pods,svc -n $NAMESPACE
                '''
            }
        }

        stage('Smoke Test') {
            steps {
                sh '''
                    # port-forward works on every OS (minikube ip is often unreachable on Windows/Mac)
                    kubectl port-forward svc/fraud-api 18080:80 -n $NAMESPACE > /dev/null 2>&1 &
                    PF_PID=$!
                    trap "kill $PF_PID" EXIT
                    sleep 5
                    curl -sf http://localhost:18080/health
                    curl -sf -X POST http://localhost:18080/predict -H "Content-Type: application/json" -d @scripts/sample_transaction.json
                '''
            }
        }
    }

    post {
        success { echo "Deployed ${env.IMAGE} to namespace ${NAMESPACE}" }
        failure {
            echo 'Pipeline failed - rolling back deployment (if one exists)'
            sh 'kubectl rollout undo deployment/fraud-api -n $NAMESPACE || true'
        }
    }
}
