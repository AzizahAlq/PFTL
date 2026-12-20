import os
import sys
import csv
import time
import argparse
import subprocess
from pathlib import Path
from datetime import datetime

import psutil

BASE = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument("--seeds", nargs="+", type=int, default=[64])
args = parser.parse_args()

ROOT = BASE / "memory_benchmark" / datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)
ROOT.mkdir(parents=True, exist_ok=False)

FILES = [
    "client1_CIC-IoT-2022.csv",
    "client2_CIC_BCCC_NRC.csv",
    "client3_cic_iot_2023.csv",
    "client4_Balanced_TON_IOT.csv",
    "client5_nusw_nb15.csv",
    "client6_cic_ids_2017.csv"
]

ENV = dict(
    os.environ,
    SPLIT_SEED="42",
    PRIVATE_DIM="4",
    SHARED_DIM="4",
    GAMMA_GLOBAL="0.3",
    POOLING="gap",
    ADAPTER_DEPTH="1",
    SHARED_DEPTH="1",
    CUDA_VISIBLE_DEVICES="-1",
    OMP_NUM_THREADS="1",
    TF_NUM_INTRAOP_THREADS="1",
    TF_NUM_INTEROP_THREADS="1"
)

for i, name in enumerate(FILES, 1):
    path = BASE / "datasets/phase_one_datasets" / name
    assert path.is_file(), path
    ENV[f"CSV_PATH_CLIENT{i}"] = str(path)

MIB = 1024 ** 2

def monitor(command, env, cwd, log_path, standalone=None):
    peaks = {}
    total_peak = 0
    start = time.monotonic()

    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("w") as log:
        proc = subprocess.Popen(
            command,
            env=env,
            cwd=cwd,
            stdout=log,
            stderr=subprocess.STDOUT
        )

        root = psutil.Process(proc.pid)

        while proc.poll() is None:
            try:
                processes = [root] + root.children(recursive=True)
            except psutil.NoSuchProcess:
                break

            total = 0

            for p in processes:
                try:
                    cmd = " ".join(p.cmdline())
                    rss = p.memory_info().rss / MIB

                    role = None

                    if standalone and p.pid == proc.pid:
                        role = standalone
                    elif "aggregator_ptflCOM.py" in cmd:
                        role = "aggregator"
                    else:
                        for i in range(1, 7):
                            if f"client{i}_PFTL.py" in cmd:
                                role = f"client{i}"
                                break

                    if role is not None:
                        peaks[role] = max(
                            peaks.get(role, 0), rss
                        )
                        total += rss

                except (
                    psutil.NoSuchProcess,
                    psutil.AccessDenied
                ):
                    continue

            total_peak = max(total_peak, total)
            time.sleep(0.1)

        code = proc.wait()

    if code != 0:
        raise RuntimeError(f"Execution failed: {log_path}")

    return peaks, total_peak, time.monotonic() - start


rows = []
systems = []

def save():
    for filename, records in [
        ("memory_per_process.csv", rows),
        ("memory_system.csv", systems)
    ]:
        if records:
            with (ROOT / filename).open("w", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=list(records[0])
                )
                writer.writeheader()
                writer.writerows(records)


for seed in args.seeds:
    env = dict(
        ENV,
        SEED=str(seed),
        PYTHONHASHSEED=str(seed)
    )

    # Standalone: sequential clients
    sa_total = 0
    sa_time = 0

    for i in range(1, 7):
        client = f"client{i}"
        print(f"Standalone | seed={seed} | {client}", flush=True)

        peaks, total, elapsed = monitor(
            [
                sys.executable,
                str(BASE / "standalone" /
                    f"{client}_standalone.py")
            ],
            dict(
                env,
                STANDALONE_RESULTS_DIR=str(ROOT / "standalone")
            ),
            BASE / "standalone",
            ROOT / "logs" / f"seed_{seed}" /
            f"standalone_{client}.log",
            standalone=client
        )

        assert client in peaks, f"Missing memory: {client}"

        rows.append(dict(
            method="Standalone",
            seed=seed,
            process=client,
            peak_rss_mib=round(peaks[client], 3)
        ))

        sa_total = max(sa_total, total)
        sa_time += elapsed
        save()

    systems.append(dict(
        method="Standalone",
        seed=seed,
        peak_total_rss_mib=round(sa_total, 3),
        wall_time_sec=round(sa_time, 3)
    ))
    save()

    # PFTL: concurrent clients and aggregator
    print(f"PFTL | seed={seed}", flush=True)

    peaks, total, elapsed = monitor(
        [
            sys.executable,
            str(BASE / "run_all_pftl_30_seeds.py"),
            "--results-dir", str(ROOT / "pftl"),
            "--seeds", str(seed),
            "--fail-fast"
        ],
        env,
        BASE,
        ROOT / "logs" / f"seed_{seed}" / "pftl.log"
    )

    expected = {"aggregator"} | {
        f"client{i}" for i in range(1, 7)
    }

    assert expected.issubset(peaks), (
        f"Missing processes: {expected - set(peaks)}"
    )

    for role, peak in sorted(peaks.items()):
        rows.append(dict(
            method="PFTL",
            seed=seed,
            process=role,
            peak_rss_mib=round(peak, 3)
        ))

    systems.append(dict(
        method="PFTL",
        seed=seed,
        peak_total_rss_mib=round(total, 3),
        wall_time_sec=round(elapsed, 3)
    ))

    save()

print("\nResults:", ROOT)

for row in rows:
    print(row)

for row in systems:
    print(row)
