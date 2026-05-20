#!/bin/bash

echo "Stopping DRS inference service..."

cd /opt/edgefleet-prod/2D_DRS_unified || exit 1

docker compose down

echo ""
echo "DRS inference service stopped."

