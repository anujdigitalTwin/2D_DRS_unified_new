#!/bin/bash

echo "Restarting DRS inference service..."

cd /opt/edgefleet-prod/2D_DRS_unified || exit 1

docker compose restart

echo ""
echo "DRS inference service restarted."

docker ps | grep drs-api
