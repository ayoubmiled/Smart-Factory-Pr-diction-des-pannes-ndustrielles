pipeline {
    agent any

    options {
        timestamps()
        timeout(time: 60, unit: 'MINUTES')
        disableConcurrentBuilds()
    }

    triggers {
        // Déclenche le build sur réception d'un push GitHub (webhook /github-webhook/).
        githubPush()
    }

    stages {

        // ── 1. TESTS ───────────────────────────────────────────────────────
        // Équivalent job « tests » de ci.yml.
        // docker-plugin absent : docker run explicite avec --volumes-from jenkins
        // pour accéder au workspace (jenkins_home est un volume Docker nommé,
        // pas un bind-mount d'un chemin hôte — -v "$WORKSPACE:/app" ne fonctionnerait pas).
        // --user et -e HOME=/tmp évitent de créer des fichiers root dans le workspace.
        // PIP_CACHE_DIR pointe vers /var/jenkins_home/.pip-cache (dans le volume
        // jenkins, hors workspace) : le cache survit entre les builds et évite
        // de retélécharger les wheels à chaque exécution.
        stage('Tests') {
            steps {
                checkout scm
                sh '''
                    docker run --rm \
                        --volumes-from jenkins \
                        -w "$WORKSPACE" \
                        --user "$(id -u):$(id -g)" \
                        -e HOME=/tmp \
                        -e PIP_CACHE_DIR=/var/jenkins_home/.pip-cache \
                        python:3.12 \
                        sh -c "
                            python -m venv .ci-venv &&
                            .ci-venv/bin/pip install --quiet -r requirements-dev.txt &&
                            .ci-venv/bin/pytest -v &&
                            .ci-venv/bin/python ci/entrainer_ci.py
                        "
                '''
            }
            post {
                always {
                    sh 'rm -rf .ci-venv || true'
                }
            }
        }

        // ── 2. SMOKE TEST Docker ───────────────────────────────────────────
        // Équivalent job « docker » de ci.yml.
        // Jenkins est dans jenkins_default ; api-ci est lancé sur ce même réseau
        // et joint par son nom DNS. curl est disponible dans Jenkins ✅.
        // L'image python:3.12-slim n'a ni curl ni wget : on appelle
        // http://api-ci:8000 avec curl depuis Jenkins directement.
        stage('Docker smoke test') {
            steps {
                checkout scm
                sh 'docker build --target api -t smart-factory-api-ci .'
                sh 'docker run -d --name api-ci --network jenkins_default smart-factory-api-ci'
                sh '''
                    for i in $(seq 1 30); do
                        curl -sf http://api-ci:8000/health && echo " — API prête." && break
                        echo "Tentative $i/30…"
                        sleep 2
                    done
                    curl -f http://api-ci:8000/health || (echo "ECHEC : /health ne répond pas" && exit 1)
                '''
                sh '''
                    curl -f -X POST http://api-ci:8000/predict \
                        -H "Content-Type: application/json" \
                        -d '{"type":"L","air_temp":300,"process_temp":310,"rot_speed":1300,"torque":65,"tool_wear":230}' \
                        | grep '"failure":1'
                '''
            }
            post {
                always {
                    sh 'docker logs api-ci || true'
                    sh 'docker rm -f api-ci || true'
                }
            }
        }

        // ── 3. PUBLICATION GHCR ───────────────────────────────────────────
        // Équivalent job « publish » de ci.yml.
        // Avec agent any, GIT_BRANCH est défini dès le début du pipeline.
        // Sur un Pipeline simple : GIT_BRANCH = "develop".
        // Sur un Multibranch (futur) : GIT_BRANCH = "origin/develop".
        // Les deux sont couverts par anyOf.
        // Image publiée sous ghcr.io/ahmedboudriga (compte propriétaire du token).
        stage('Publish GHCR') {
            when {
                anyOf {
                    environment name: 'GIT_BRANCH', value: 'develop'
                    environment name: 'GIT_BRANCH', value: 'origin/develop'
                }
            }
            steps {
                checkout scm
                withCredentials([
                    usernamePassword(
                        credentialsId: 'ghcr-credentials',
                        usernameVariable: 'GHCR_USER',
                        passwordVariable: 'GHCR_TOKEN'
                    )
                ]) {
                    sh 'echo "$GHCR_TOKEN" | docker login ghcr.io -u "$GHCR_USER" --password-stdin'
                    sh """
                        docker build --target api \\
                            -t ghcr.io/ahmedboudriga/smart-factory-api:latest \\
                            -t ghcr.io/ahmedboudriga/smart-factory-api:${GIT_COMMIT} \\
                            .
                    """
                    sh 'docker push ghcr.io/ahmedboudriga/smart-factory-api:latest'
                    sh "docker push ghcr.io/ahmedboudriga/smart-factory-api:${GIT_COMMIT}"
                }
            }
            post {
                always {
                    sh 'docker logout ghcr.io || true'
                }
            }
        }
    }

    post {
        failure { echo 'Build échoué — consulter les logs ci-dessus.' }
        success { echo 'Pipeline terminé avec succès.' }
    }
}
