#!/usr/bin/env bash
# Create (or re-apply) the Azure resources for the hosted demo. Safe to run again.
# Needs a signed-in Azure CLI with the Owner role; Azure Cloud Shell (Bash) works with nothing installed.
#
#   bash scripts/azure_provision.sh            # budget, registry, identities, environment
#   bash scripts/azure_provision.sh app TAG    # create the app from image medguard:TAG, reachable only inside Azure
#
# The app becomes public only in scripts/azure_configure.ps1, after the access code and Gemini key are set.
set -euo pipefail
export MSYS_NO_PATHCONV=1
RG=${RG:-medguard-rg}; LOC=${LOC:-uaenorth}; ACR=${ACR:-medguard2acr5910}; ENVN=${ENVN:-medguard-env}; APP=${APP:-medguard}
# GitHub's OIDC subject carries permanent ids:  gh api repos/OWNER/NAME --jq '"\(.owner.login)@\(.owner.id)/\(.name)@\(.id)"'
REPO=${REPO:-benedict5910@251849661/medguard-2@1486294662}; BRANCH=${BRANCH:-medguard-assistant}; BUDGET=${BUDGET:-900}   # budget is in the billing currency (here INR)
SUB=$(az account show --query id -o tsv | tr -d '\r')

if [ "${1:-infra}" = app ]; then
  PULL=$(az identity show -g "$RG" -n medguard-pull --query id -o tsv | tr -d '\r')
  # One replica at most: rate limits and the daily model-call budget are counted in memory.
  az containerapp create -g "$RG" -n "$APP" --environment "$ENVN" --image "$ACR.azurecr.io/medguard:$2" \
    --user-assigned "$PULL" --registry-server "$ACR.azurecr.io" --registry-identity "$PULL" \
    --cpu 2 --memory 4Gi --min-replicas 0 --max-replicas 1 --ingress internal --target-port 7860 \
    --env-vars MEDGUARD_RATE_LIMIT=1 MEDGUARD_DAILY_LLM_CAP=400 \
    --query "properties.{state:provisioningState,fqdn:configuration.ingress.fqdn}" -o json
  exit
fi

START=$(date -u +%Y-%m-01); END=$(( $(date -u +%Y) + 1 ))-12-31
N() { echo "\"$1\":{\"enabled\":true,\"operator\":\"GreaterThanOrEqualTo\",\"threshold\":$2,\"thresholdType\":\"$3\",\"contactEmails\":[],\"contactRoles\":[\"Owner\"]}"; }
BURL="https://management.azure.com/subscriptions/$SUB/providers/Microsoft.Consumption/budgets/medguard-monthly?api-version=2023-05-01"
az rest --method get --url "$BURL" -o none 2>/dev/null || az rest --method put --url "$BURL" -o none --body \
  "{\"properties\":{\"category\":\"Cost\",\"amount\":$BUDGET,\"timeGrain\":\"Monthly\",\"timePeriod\":{\"startDate\":\"${START}T00:00:00Z\",\"endDate\":\"${END}T00:00:00Z\"},\"notifications\":{$(N Actual50 50 Actual),$(N Actual80 80 Actual),$(N Actual100 100 Actual),$(N Forecast100 100 Forecasted)}}}"
echo "budget ok"
for p in Microsoft.App Microsoft.ContainerRegistry Microsoft.ManagedIdentity; do az provider register -n $p --wait -o none; done
az group create -n "$RG" -l "$LOC" --tags project=medguard -o none
az acr create -g "$RG" -n "$ACR" -l "$LOC" --sku Basic --admin-enabled false -o none; echo "registry ok"
SCOPE=$(az acr show -n "$ACR" --query id -o tsv | tr -d '\r')
grant() {   # identity role
  az identity create -g "$RG" -n "$1" -l "$LOC" -o none
  local P; P=$(az identity show -g "$RG" -n "$1" --query principalId -o tsv | tr -d '\r')
  az role assignment create --assignee-object-id "$P" --assignee-principal-type ServicePrincipal --role "$2" --scope "$SCOPE" -o none
}
grant medguard-pull AcrPull      # used by the app to fetch its image
grant medguard-ci AcrPush        # used by .github/workflows/azure-image.yml through GitHub OIDC
az identity federated-credential create -g "$RG" --identity-name medguard-ci -n github --audiences api://AzureADTokenExchange \
  --issuer https://token.actions.githubusercontent.com --subject "repo:$REPO:ref:refs/heads/$BRANCH" -o none; echo "identities ok"
az containerapp env show -g "$RG" -n "$ENVN" -o none 2>/dev/null || \
  az containerapp env create -g "$RG" -n "$ENVN" -l "$LOC" --logs-destination none -o none
echo "environment: $(az containerapp env show -g "$RG" -n "$ENVN" --query properties.defaultDomain -o tsv)"
echo "GitHub variables: AZURE_ACR=$ACR AZURE_CLIENT_ID=$(az identity show -g "$RG" -n medguard-ci --query clientId -o tsv)"
