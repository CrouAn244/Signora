Compose, API Dockerfile, Prometheus, Grafana and initial SQL. Owner: B.

Hướng dẫn chạy: `docs/ops/chay-local.md`. Image pin theo digest; đổi phiên bản thì đổi cả tag và
digest trong `compose.yaml`, `Dockerfile.api` và service của job `postgres` trong `ci.yml`.
