#!/bin/bash
# temporal net v2: noise model calibrated on the step-16000 frame model's real errors + real UNIPD windows
cd "$(dirname "$0")/.."
export FAST_W=${FAST_W:-3} ENERGY_W=${ENERGY_W:-40} LIFT_SHRINK=0.3 SWAP_LIFT=0.3 LEVEL=0.2,1.2 REAL_W=1.0 LEG_W=1.5 STEPS=${STEPS:-15000} DEV=cuda OUT=${OUT:-temporal_net.pt}
${PYTHON:-python} -u models/temporal_net.py train > ${LOGF:-temporal_net_train.out} 2>&1
