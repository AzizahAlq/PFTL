#!/bin/bash
#SBATCH --job-name=TF_CUDA_TEST
#SBATCH --partition=PRO6000
#SBATCH --qos=low-priority
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=tf_cuda_%j.out
#SBATCH --error=tf_cuda_%j.err

set -e

PYTHON=/nfs/aalqahtani/venv/bin/python

nvidia-smi

"$PYTHON" - <<'PY'
import sys
import tensorflow as tf

print("Python:", sys.executable)
print("TensorFlow:", tf.__version__)
print("CUDA enabled:", tf.test.is_built_with_cuda())

gpus = tf.config.list_physical_devices("GPU")
print("Available GPUs:", gpus)

if not gpus:
    raise RuntimeError("TensorFlow cannot detect CUDA GPU")

with tf.device("/GPU:0"):
    a = tf.random.normal((1024, 1024))
    b = tf.matmul(a, a)

print("Matrix multiplication device:", b.device)
print("GPU test successful")
PY
