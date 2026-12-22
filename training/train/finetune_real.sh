#!/usr/bin/env bash
# EgoBody run (2026-12-07): fine-tune the deployed pose-run step-10000 weights with real two-person EgoBody frames.
#   Batches: 65% real (EgoBody 69% of those = 45% overall, UNIPD 31% = 20% overall), 35% simulated (as the pose run).
#   EgoBody: every frame of every camera of the training people (egobody_set.py), both people per frame, hidden joints
#   supervised from the multi-camera fits; rare poses drawn more often (EGO_POSE_W). Held out: S24 S25 S31-S34 (test),
#   S12 S20 (validation). SMPL-X joint-definition offsets carried over from the pose run (src_off).
# usage: ./finetune_real.sh
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
SRC=_archive/depth_pose_step10000_final.pt
export INIT=$SRC STEPS=${STEPS:-16000} LR_SCALE=0.2 WARMUP=500 EVAL_EVERY=1000 \
  REAL= SCENE_WORKERS=1 GPU_FRAC=0.76 UNIPD_TRAIN=1 REAL_FRAC=0.65 REAL_W=1.0 EGO=1 EGO_SHARE=0.69 \
  LEG_FOCUS=1 LEG_W=1.5 UNIPD_TRAIN_DIR="$KJT_DATA/unipd_train_v2" MOTION_W="bend:4,point:4,jog:4,squat:3,throw:2" \
  POSE_FOCUS=1 AMASS_BANK_FILE="$KJT_DATA/amass_bank_aug.npz" \
  CLOSE_P=0.1 SCAN_P=0.2 HARD_P=0.3 IGNORE=1 MOCAP_P=0.6 GEN_P=0.15 SHAPE_MIX=0.5 \
  SIM_V3=1 SX_P=0.5 SPRITE_P=0.12 TRAMP_P=0.2 REALBG_P=0.2 CAM_WIDE=1 CROWD_P=0.15 \
  OCC_W=0.25 BONE_W=2 BONE_ARM=0.3 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  EVENT="EgoBody: real 2-person frames 45%, UNIPD 20%, sim 35%; from pose-run step 10000 (deployed)"
unset RESUME
mkdir -p _archive/dash_arms_final && cp -n dash/metrics.json dash/honest.json _archive/dash_arms_final/
$PY -c "import torch; c = torch.load('$SRC', map_location='cpu', weights_only=False); torch.save(dict(model=c['model'], step=0, src_off=c['src_off']), 'depth_last.pt')"
echo "$(date '+%m-%d %H:%M') EgoBody run from pose-run step-10000 weights (45% EgoBody / 20% UNIPD / 35% sim, $STEPS steps)" >> retrain.log
: > train_loop.log
nohup ./train/train_loop.sh > /dev/null 2>&1 &
