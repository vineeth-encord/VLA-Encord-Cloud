#!/bin/bash
# Deploy VLA Editor Agents to GCP Cloud Functions (gen2).
#
# Prerequisites:
#   1. gcloud CLI authenticated: gcloud auth login
#   2. Project selected: gcloud config set project <PROJECT_ID>
#   3. Secrets created in Secret Manager:
#      - ENCORD_SSH_KEY: contents of your Encord SSH private key
#   4. Environment variables set:
#      - GOOGLE_API_KEY: Gemini API key
#      - VLA_PROJECT_HASH: Encord project hash for the VLA project
#
# Usage:
#   export GOOGLE_API_KEY=<your-key>
#   export VLA_PROJECT_HASH=<from-project_hashes.json>
#   bash deploy.sh

set -e

if [ -z "$GOOGLE_API_KEY" ]; then
    echo "ERROR: GOOGLE_API_KEY not set"
    exit 1
fi

if [ -z "$VLA_PROJECT_HASH" ]; then
    echo "ERROR: VLA_PROJECT_HASH not set"
    exit 1
fi

REGION="${GCP_REGION:-us-central1}"

echo "=== Deploying VLA Frame Agent ==="
gcloud functions deploy vla_frame_agent \
    --entry-point vla_frame_agent \
    --source . \
    --runtime python311 \
    --trigger-http \
    --allow-unauthenticated \
    --gen2 \
    --region "$REGION" \
    --memory 512Mi \
    --timeout 60s \
    --set-secrets="ENCORD_SSH_KEY=ENCORD_SSH_KEY:latest" \
    --set-env-vars="GOOGLE_API_KEY=${GOOGLE_API_KEY},VLA_PROJECT_HASH=${VLA_PROJECT_HASH}"

echo ""
echo "=== Deploying VLA Video Agent ==="
gcloud functions deploy vla_video_agent \
    --entry-point vla_video_agent \
    --source . \
    --runtime python311 \
    --trigger-http \
    --allow-unauthenticated \
    --gen2 \
    --region "$REGION" \
    --memory 1Gi \
    --timeout 600s \
    --set-secrets="ENCORD_SSH_KEY=ENCORD_SSH_KEY:latest" \
    --set-env-vars="GOOGLE_API_KEY=${GOOGLE_API_KEY},VLA_PROJECT_HASH=${VLA_PROJECT_HASH},FRAME_INTERVAL=5"

echo ""
echo "=== Deployment Complete ==="
echo ""
echo "Next steps:"
echo "  1. Copy the two Cloud Function URLs from the output above"
echo "  2. In Encord: Project Settings > Editor Agents > Add Agent"
echo "  3. Register both URLs as editor agents"
echo "  4. Open the Label Editor and click the agent button to test"
