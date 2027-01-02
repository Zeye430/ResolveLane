#!/bin/sh
# Run N containers of each service we scale: the API, the worker and the order-event consumer.
#
#   scripts/scale.sh 2      # two of each (the kill tests of DESIGN §10)
#   scripts/scale.sh 1      # back to one of each
#
# nginx (web) re-resolves the `api` name through Docker's DNS, and Prometheus finds every API
# container the same way, so nothing else changes. Consumers share the order-events partitions
# through their consumer group.
set -eu
count="${1:-}"
case "$count" in
    ''|*[!0-9]*|0) echo "usage: $0 <count>   (1 or more)" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/.."
docker compose up --detach --wait --wait-timeout 300 --no-recreate \
    --scale api="$count" --scale worker="$count" --scale consumer="$count"
for service in api worker consumer; do
    running=$(docker compose ps --status running --quiet "$service" | wc -l | tr -d ' ')
    healthy=$(docker compose ps "$service" --format '{{.Health}}' | grep -c '^healthy$' || true)
    echo "$service: $running running, $healthy healthy"
    if [ "$running" != "$count" ] || [ "$healthy" != "$count" ]; then
        echo "expected $count healthy $service containers" >&2
        exit 1
    fi
done
