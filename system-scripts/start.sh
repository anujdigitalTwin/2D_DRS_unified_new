#!/bin/bash

echo "Starting DRS inference service..."

cd /opt/edgefleet-prod/2D_DRS_unified || exit 1

docker compose up -d

echo ""
echo "DRS inference service started."

docker ps | grep drs-api1~#!/bin/bash

echo "Starting DRS inference service..."

cd /opt/edgefleet-prod/2D_DRS_unified || exit 1

docker compose up -d

echo ""
echo "DRS inference service started."

docker ps | grep drs-api
