#!/usr/bin/env python3
import sys
from pathlib import Path
from PFTL.phase_three.Membership_Inference.PFTL_Membership_Inference.scripts.verify_mia import check
if __name__ == '__main__':
    sys.exit(check(Path(sys.argv[1])))
