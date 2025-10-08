#!/usr/bin/env bash
set -e
CONFIG=${1:-configs/default.yaml}
python train.py --config $CONFIG

