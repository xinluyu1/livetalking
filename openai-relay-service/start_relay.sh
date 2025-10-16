#!/bin/bash

pm2 start ./relay-server/index.js --name demo_relay_local --max-memory-restart 1024M
