#!/usr/bin/env python3
"""Independent FedAvg CNN process for client4; same architecture as PFTL."""
import os
os.environ["CLIENT_ID"]="client4"
from fedavg_client_CNN import main
if __name__=="__main__":
    main()
