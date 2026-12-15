#!/bin/zsh
# Waits for the first unet3d_hr run (PID 13354) to finish, re-scores it, then trains the
# artifact-fixed variant: bilinear resize-conv upsampling + reflect padding + residual linear base.
# nohup + caffeinate: keeps running if this window closes and keeps the Mac awake.
cd /Users/macbook/code-intensive/srganMedium
PY=../hands-on-ml/.venv/bin/python
OLD=downscaling_lab/runs/unet3d_hr/20261202-125051
RUN=downscaling_lab/runs/unet3d_hr/bilinear_reflect_res
echo "waiting for the running unet3d_hr training (PID 13354) to finish ..."
while kill -0 13354 2>/dev/null; do sleep 60; done
echo "=== re-evaluating $OLD ==="
$PY downscaling_lab/evaluate.py --run $OLD
echo "=== training $RUN ==="
$PY downscaling_lab/train.py --arch unet3d_hr --epochs 20 --patience 5 --name bilinear_reflect_res --overwrite \
    --hp upsample=bilinear pad=reflect residual=true \
  && $PY downscaling_lab/evaluate.py --run $RUN --save-netcdf \
  && $PY downscaling_lab/compare.py
echo "\n=== finished (exit $?) ==="
