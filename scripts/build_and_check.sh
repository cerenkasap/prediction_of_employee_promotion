#!/usr/bin/env bash
# Build the image (which trains the model), then test the API, the quality gate and data drift.
# Usage: scripts/build_and_check.sh IMAGE VERSION
# Leaves the model files in ./image-artifacts, so a release ships exactly what was checked.
set -euo pipefail

image=$1
version=$2
container=promotion-check
python=.venv/bin/python

docker buildx build --load --build-arg MODEL_VERSION="$version" -t "$image" .

docker rm -f "$container" >/dev/null 2>&1 || true
docker run -d --name "$container" -p 8000:8000 -v "$PWD/data:/data:ro" "$image"
trap 'docker logs "$container" | tail -40; docker rm -f "$container" >/dev/null' EXIT

curl --retry 15 --retry-delay 2 --retry-all-errors -fsS localhost:8000/health
curl -fsS localhost:8000/predict -H 'content-type: application/json' -d @tests/example_request.json
curl -fsS localhost:8000/explain -H 'content-type: application/json' -d "$(jq '.[0]' tests/example_request.json)"
curl -fsS localhost:8000/model | jq -e '.metrics and .drift' >/dev/null
curl -fsS localhost:8000/ | grep -q '<title>'
curl -fsS localhost:8000/metrics | grep '^promotion_employees_scored_total 2.0'

# The newest release holds the metrics to beat. Before the first release there are none.
released=$(mktemp)
latest=$(gh release list --limit 1 --json tagName --jq '.[0].tagName // ""')
if [ -n "$latest" ]; then
  gh release download "$latest" --pattern metrics.json --output "$released" --clobber
fi
docker exec -i "$container" $python -m promotion.gate --released - <"$released"

# The same model also has to load on ARM servers. Training is cached, so only the API is rebuilt.
docker run --rm --privileged tonistiigi/binfmt --install arm64 >/dev/null
docker buildx build --load --platform linux/arm64 --build-arg MODEL_VERSION="$version" \
  -t promotion-arm64 .
docker run --rm --platform linux/arm64 promotion-arm64 $python -c "
import joblib
print('ARM image loads', joblib.load('artifacts/model.joblib')['name'])"

rm -rf image-artifacts
docker cp "$container:/app/artifacts" image-artifacts
docker exec "$container" $python -m promotion.drift --data /data/employees_current.csv \
  | tee image-artifacts/drift.json
