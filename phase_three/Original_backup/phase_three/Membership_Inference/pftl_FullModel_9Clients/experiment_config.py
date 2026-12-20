from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA_DIR = Path("/Users/azizahalq/Desktop/PFTL/datasets/phase_three_datasets")
FL_CLIENTS = tuple(range(1, 10))
NUM_FL_CLIENTS = 9
TARGET_CLIENT = 1
SEED = 64
ROUNDS = 30
PORT = 50157
MAX_SECONDS = 28800
MIA_N_PER_SIDE = 2000
RESULTS_NAME = "results_fullmodel_fedavg_9clients_fedmia_ready"
SERVER_CAPTURE_UPDATES = True
def csv_path(i):
    return DATA_DIR / f"cic2017_client{i:02d}.csv"
