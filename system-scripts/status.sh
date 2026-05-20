#!/bin/bash

echo "===== CONTAINER STATUS ====="

docker ps | grep drs-api

echo ""
echo "===== HEALTH ====="

docker inspect \
--format='{{json .State.Health}}' \
drs-api

echo ""
echo "===== GPU ====="

nvidia-smi

echo ""
echo "===== DISK USAGE ====="

du -sh /opt/edgefleet-prod/2D_DRS_unified/data
