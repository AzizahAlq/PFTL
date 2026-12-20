#!/usr/bin/env python3
"""Independent FedAvg CNN process for client6; same architecture as PFTL."""
import os
os.environ["CLIENT_ID"]="client6"
from PFTL.phase_three.Membership_Inference.Homogeneous_MIA_Three_Methods.FedAvg.fedavg_base.code.fedavg_client_CNN import main
if __name__=="__main__":
    main()
