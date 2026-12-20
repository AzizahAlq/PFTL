#!/bin/bash
#SBATCH --job-name=FIND_PYTHON
#SBATCH --partition=PRO6000
#SBATCH --qos=low-priority
#SBATCH --nodelist=issnode8
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:03:00
#SBATCH --output=find_python_%j.out

echo "NODE: $(hostname)"

echo "Available Python commands:"
type -a python python3 python3.12 2>&1 || true

echo "Python installations:"
ls -l /usr/bin/python* /usr/local/bin/python* /opt/conda/bin/python* /opt/miniconda*/bin/python* 2>/dev/null || true

echo "Conda availability:"
command -v conda || true

echo "Environment modules:"
ls /etc/profile.d/*modules* /usr/share/modules/init/bash /usr/share/lmod/lmod/init/bash 2>/dev/null || true
