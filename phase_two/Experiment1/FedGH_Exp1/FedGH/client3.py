#!/usr/bin/env python3
"""FedGH Experiment 1 — Client 3. CNN extractor follows the corresponding PFTL client configuration.
FedGH protocol: train local extractor/header; upload per-class mean embeddings.
"""
from client_common import BaseFedGHClient, DATASETS, ARCH, BATCH

CLIENT_ID = 3
DATASET_FILENAME = DATASETS[CLIENT_ID]
ARCHITECTURE = ARCH[CLIENT_ID]
DEFAULT_BATCH_SIZE = BATCH[CLIENT_ID]

class Client3(BaseFedGHClient):
    def __init__(self, dataset_dir, mapping, args, tf):
        from pathlib import Path
        super().__init__(CLIENT_ID, Path(dataset_dir) / DATASET_FILENAME,
                         mapping[f'client{CLIENT_ID}'], args, tf)
