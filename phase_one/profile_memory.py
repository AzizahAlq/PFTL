import os, sys, time, csv, re, shutil
import psutil, subprocess, tempfile, socket
from pathlib import Path

method = sys.argv[1].lower()
seed = int(sys.argv[2])

base = Path.home() / "Desktop/PFTL"
phase = base / "phase_one"
data = base / "datasets/phase_one_datasets"

configs = {
    "fedavg": ("baselines/fedavg", "FedAvg", "aggregator_ptflCOM.py"),
    "fedbn": ("baselines/fedbn", "", "aggregator.py"),
    "fedprox": ("baselines/fedprox", "", "aggregator.py"),
    "fedclassavg": ("baselines/fedclassavg", "FedclassAvg", "aggregator_ptflCOM.py"),
    "fedper": ("baselines/fedper", "FedPer", "aggregator_fedper_no_model.py"),
    "fedrep": ("baselines/fedrep", "FedRep", "aggregator_fedREP.py"),
    "pftl": ("pftl_binary_pahse1", "PFTL", "aggregator_ptflCOM.py"),
    "standalone": ("standalone_phase1", "Standalone", None)
}

folder, suffix, aggregator = configs[method]
src = phase / folder

datasets = [
    "client1_CIC-IoT-2022.csv",
    "client2_CIC_BCCC_NRC.csv",
    "client3_cic_iot_2023.csv",
    "client4_Balanced_TON_IOT.csv",
    "client5_nusw_nb15.csv",
    "client6_cic_ids_2017.csv"
]

root = phase / "resource_profile_seed32"
root.mkdir(exist_ok=True)

out = Path(tempfile.mkdtemp(prefix=method+"_", dir=root))

with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = 50054 if method == "fedper" else s.getsockname()[1]

env = os.environ.copy()
env.pop("DATA_PATH", None)
env.update(
    SEED=str(seed),
    PORT=str(port),
    CUDA_VISIBLE_DEVICES="-1",
    PYTHONUNBUFFERED="1",
    PFTL_RESULTS_DIR=str(out / "results")
)

for f in src.glob("*.py"):
    code = f.read_text()

    # Use the requested seed in legacy scripts.
    code = re.sub(
        r"(?m)^SEED\s*=.*$",
        f"SEED = {seed}", code
    )

    # Use an isolated port.
    code = re.sub(
        r"(?m)^SERVER_ADDRESS\s*=.*$",
        f'SERVER_ADDRESS = "localhost:{port}"',
        code
    )

    code = re.sub(r"\[::\]:\d+", f"[::]:{port}", code)

    (out / f.name).write_text(code)

scripts = {}

for i, filename in enumerate(datasets, 1):
    candidates = [
        out / f"client{i}.py",
        out / f"client{i}_{suffix}.py"
    ]

    script = next((p for p in candidates if p.exists()), None)

    if script is None:
        raise FileNotFoundError(f"Missing client{i} script")

    path = data / filename
    if not path.exists():
        raise FileNotFoundError(path)

    code = script.read_text()
    code = re.sub(
        r"(?m)^DATA_PATH\s*=.*$",
        f"DATA_PATH = {str(path)!r}", code
    )
    script.write_text(code)

    env[f"CSV_PATH_CLIENT{i}"] = str(path)
    scripts[i] = script.name

# Regenerate compatible gRPC files.
if aggregator:
    proto = src / "myproto.proto"

    if not proto.exists():
        proto = phase / "baselines/fedavg/myproto.proto"

    shutil.copy2(proto, out / "myproto.proto")

    subprocess.run(
        [sys.executable, "-m", "grpc_tools.protoc",
         "-I.", "--python_out=.", "--grpc_python_out=.",
         "myproto.proto"],
        cwd=out, check=True
    )

def launch(script):
    with open(out / f"{script}.log", "w") as log:
        return subprocess.Popen(
            [sys.executable, "-u", script],
            cwd=out, env=env,
            stdout=log, stderr=subprocess.STDOUT
        )

print("Method:", method, flush=True)
print("Seed:", seed, flush=True)
print("Results:", out, flush=True)

server = None
clients = {}
samples = {i: [] for i in range(1, 7)}
cpu_previous = {}
cpu_seconds = {i: 0.0 for i in range(1, 7)}
cpu_elapsed = {i: 0.0 for i in range(1, 7)}
cpu_cores = psutil.cpu_count(logical=True) or 1
finished = set()

try:
    if aggregator:
        server = launch(aggregator)
        time.sleep(3)

        if server.poll() is not None:
            raise RuntimeError("Aggregator failed")

    for i in range(1, 7):
        clients[i] = launch(scripts[i])

    start = time.monotonic()

    while len(finished) < 6:
        if time.monotonic() - start > 14400:
            raise TimeoutError("Run timed out")

        for i, p in clients.items():
            if i in finished:
                continue

            if p.poll() is None:
                try:
                    proc = psutil.Process(p.pid)
                    rss = sum(
                        x.memory_info().rss
                        for x in [proc] + proc.children(recursive=True)
                    ) / 1048576

                    samples[i].append(rss)

                    now = time.monotonic()
                    total_cpu = 0.0

                    for child in [proc] + proc.children(recursive=True):
                        t = child.cpu_times()
                        total_cpu += t.user + t.system

                    if i in cpu_previous:
                        prev_time, prev_cpu = cpu_previous[i]
                        delta_cpu = total_cpu - prev_cpu

                        if delta_cpu >= 0:
                            cpu_seconds[i] += delta_cpu
                            cpu_elapsed[i] += now - prev_time

                    cpu_previous[i] = (now, total_cpu)

                except psutil.Error:
                    pass

            elif p.returncode != 0:
                raise RuntimeError(f"Client {i} failed")

            else:
                finished.add(i)
                print(f"Client {i} completed", flush=True)

        if server and len(finished) < 6:
            if server.poll() is not None:
                raise RuntimeError("Aggregator stopped")

        time.sleep(0.25)

    if not all(samples.values()):
        raise RuntimeError("Missing memory samples")

    rows = [
        [method, seed, f"client{i}",
         sum(v)/len(v), max(v), len(v)]
        for i, v in samples.items()
    ]

    with open(out / "memory_results.csv", "w") as f:
        w = csv.writer(f)
        w.writerow([
            "method", "seed", "client",
            "memory_average_mb",
            "memory_peak_mb", "memory_samples"
        ])
        w.writerows(rows)

    print("\nAverage memory:",
          round(sum(r[3] for r in rows)/6, 2), "MB")

    cpu_rows = []

    for i in range(1, 7):
        if cpu_elapsed[i] <= 0:
            raise RuntimeError(f"Missing CPU measurements for client{i}")

        cpu_pct = 100 * cpu_seconds[i] / cpu_elapsed[i]
        normalized = cpu_pct / cpu_cores

        cpu_rows.append([
            method, seed, f"client{i}", cpu_pct, normalized
        ])

    with open(out / "cpu_results.csv", "w") as f:
        w = csv.writer(f)
        w.writerow([
            "method", "seed", "client",
            "cpu_percent_single_core_basis",
            "cpu_percent_total_capacity"
        ])
        w.writerows(cpu_rows)

    print("Average CPU (% of total capacity):",
          round(sum(r[4] for r in cpu_rows)/6, 2))

    print("Results saved:", out)

finally:
    processes = list(clients.values())
    if server:
        processes.append(server)

    for p in processes:
        if p.poll() is None:
            p.terminate()

    for p in processes:
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
