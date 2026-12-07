#!/usr/bin/env bash
set -euo pipefail

echo "=== 1/8 Validation des donnees ==="
python -m src.validate_data

echo "=== 2/8 Preparation et decoupage ==="
python -m src.prepare_data

echo "=== 3/8 Entrainement ==="
python -m src.train

echo "=== 4/8 Quality gate ==="
python -m src.quality_gate

echo "=== 5/8 Promotion ==="
python -m src.promote promote --motif "Pipeline automatique"

echo "=== 6/8 Export du modele de production ==="
python -m src.export_model

echo "=== 7/8 Tests ==="
python -m pytest -q

echo "=== 8/8 Construction et lancement de l'API et du monitoring ==="
mkdir -p data/predictions
docker compose up --build -d

echo "Pipeline termine :"
echo "  API        : http://localhost:8000/docs"
echo "  Prometheus : http://localhost:9090"
echo "  Grafana    : http://localhost:3000"
