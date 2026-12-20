#!/usr/bin/env python3
"""Independent homogeneous CNN client1."""
import os
os.environ["CLIENT_ID"]="client1"
from PFTL.phase_three.Membership_Inference.Homogeneous_MIA_Three_Methods.FedProto.fedproto_client_CNN import main
if __name__=="__main__":main()
