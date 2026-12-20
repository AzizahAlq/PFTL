#!/bin/bash
#SBATCH --job-name=CHECK_PY312
#SBATCH --partition=PRO6000
#SBATCH --qos=low-priority
#SBATCH --nodelist=issnode8
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:02:00
#SBATCH --output=check_py312_%j.out

echo "Node: $(hostname)"

for PY in /usr/bin/python3.12 /usr/local/bin/python3.12; do
    if [ -x "$PY" ]; then
        "$PY" --version
        ls -l "$PY"
    fi
done

echo "Available Python modules:"
module avail python 2>&1
