#!/usr/bin/env bash
# Replays the race forever: a clean backend, one race, the results held on screen, again.
#   ./loop.sh            (run it under systemd: see README.md)
set -uo pipefail
cd "$(dirname "$0")"
HOLD=${HOLD:-420}   # seconds the final results stay up before the next race

docker compose up -d grafana loki-cache caddy
while true; do
  docker compose up -d --force-recreate backend
  until docker compose exec -T backend curl -sf -o /dev/null -X POST -H 'content-type: application/json' -d '{}' http://localhost:4318/v1/logs; do
    sleep 2
  done
  sleep 10   # Loki is a few seconds behind the collector
  echo "$(date -u +%FT%TZ) race starting"
  docker compose run --rm replay || echo "$(date -u +%FT%TZ) race failed"
  echo "$(date -u +%FT%TZ) race over; holding ${HOLD}s"
  sleep "$HOLD"
done
