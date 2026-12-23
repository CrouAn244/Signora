#!/bin/bash
# Chạy một lần khi volume còn trống. Role API chỉ đọc; bảng do migration (superuser) tạo.
set -euo pipefail
psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d signora \
  -v api_password="$SIGNORA_API_DB_PASSWORD" -v mlflow_password="$SIGNORA_MLFLOW_DB_PASSWORD" <<'SQL'
CREATE ROLE signora_api LOGIN PASSWORD :'api_password';
CREATE ROLE mlflow LOGIN PASSWORD :'mlflow_password';
CREATE DATABASE mlflow OWNER mlflow;
REVOKE CONNECT ON DATABASE signora, mlflow, postgres FROM PUBLIC;
GRANT CONNECT ON DATABASE signora TO signora_api;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO signora_api;
SQL
