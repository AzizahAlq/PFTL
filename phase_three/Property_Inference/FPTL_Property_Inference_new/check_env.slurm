#!/bin/bash
#SBATCH --job-name=CHECK_ENV
#SBATCH --partition=PRO6000
#SBATCH --qos=low-priority
#SBATCH --nodelist=issnode8
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=check_env_%j.out
#SBATCH --error=check_env_%j.err

PYTHON=/nfs/aalqahtani/venv/bin/python

echo "NODE: $(hostname)"
echo "PYTHON VERSION:"
"$PYTHON" --version

echo "PYTHON PREFIXES:"
"$PYTHON" -c "import sys; print('Executable:',sys.executable); print('Prefix:',sys.prefix); print('Base:',sys.base_prefix)"

echo "TENSORFLOW PACKAGE:"
"$PYTHON" -m pip show tensorflow

echo "TENSORFLOW IMPORT:"
"$PYTHON" -c "import tensorflow as tf; print('TensorFlow:',tf.__version__)"
