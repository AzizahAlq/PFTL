# PFTL Phase Two — Docker image

## Quick start: regenerate Table 13 (Experiment 4) with one command

The published image bundles the code, pinned environments (TensorFlow 2.16.2,
Keras 3.3.3), the Experiment 4 data and the fixed splits. No mounts are needed.

```bash
docker pull azizhalq/pftl-phase2
docker run --rm azizhalq/pftl-phase2 phase2-run 4 verify     # check split hashes
docker run --rm azizhalq/pftl-phase2 phase2-run table4       # train + build table
```

`phase2-run table4` trains PFTL and FedProto with the 20 paper seeds and 30
rounds, then prints and writes `table_exp4.csv`, `table_exp4.tex` and
`paired_test_exp4.csv`. Add `--gpus all` on an NVIDIA host. Without a GPU it
runs on CPU (about 35 minutes on an 8-core laptop outside Docker; slower under
emulation). To keep the outputs, mount a folder: `-v "$PWD/out:/results"`.
CPU and GPU results agree closely but are not bit-identical.

---

## Building the image yourself

This package is a build recipe, not an already-built image. It deliberately uses
your latest validated local source folders, rather than older archived code versions.
It contains no datasets, weights, SSH keys, or experimental results.

## 1. Extract the four recipe files into PFTL_2

The folder should have phase_two/Experiment1, Experiment2, Experiment3,
Experiment4, and Phase2_PFTL_Studies, plus Dockerfile.phase2,
Dockerfile.phase2.dockerignore, phase2-entrypoint.sh and this README.
Ensure the revised Experiment4 (1000 per class) and the locally patched source
versions are present. The Dockerfile-specific ignore file is important.

Build on a machine with Docker (for example Docker Desktop on the Mac).
Do not install a Docker daemon inside the existing rented container.

```bash
cd /path/to/PFTL_2
docker buildx build --platform linux/amd64 --load \
  -f Dockerfile.phase2 -t pftl-phase2:tf2.16.2 .
```

The image uses tensorflow/tensorflow:2.16.2-gpu and two separate venvs.
Exp1/studies share their exact requirements. Exp2/3/4 use their compatible
requirements (<1.7 scikit-learn). Transitive versions are resolved at build time;
archive the resulting image, or later freeze the resolved dependencies.
The GPU base is several GB and the build can take time.

## 2. Run on a Linux NVIDIA GPU host

You need a Docker-enabled host with NVIDIA Container Toolkit, not merely an
existing container with SSH. On an Apple Silicon Mac, building linux/amd64
may use emulation; building there does not validate GPU execution.

Use the full, verified datasets and split manifests from the Mac. Keep them
outside the image. The mount /splits is read-only, so the runner cannot silently
replace your fixed train/validation/test splits.

```bash
cd /path/to/PFTL_2
mkdir -p docker_results
docker run --rm --gpus all pftl-phase2:tf2.16.2 phase2-run studies gpu-check
```

For a quick GPU test of Experiment 2:

```bash
docker run --rm --gpus all --shm-size=8g \
  -v "$PWD/datasets:/data:ro" \
  -v "$PWD/phase_two:/splits:ro" \
  -v "$PWD/docker_results:/results" \
  pftl-phase2:tf2.16.2 phase2-run 2 all --seed 123 --rounds 1 --tag gpu_smoke --execute --resume
```

For full Experiment 2 (40 rounds; the paper uses the first 20 seeds), omit the runner arguments:

```bash
docker run --rm --gpus all --shm-size=8g \
  -v "$PWD/datasets:/data:ro" \
  -v "$PWD/phase_two:/splits:ro" \
  -v "$PWD/docker_results:/results" \
  pftl-phase2:tf2.16.2 phase2-run 2
```

Use 1, 2, 3, 4 or studies to select other experiments. With no runner arguments,
the studies use the paper suite (10 configurations, 10 seeds, 20 rounds).
Full Exp1/2/3/4 run all methods at their respective default rounds (20/40/50/50)
and 30 seeds. Do not launch multiple federations on one GPU until memory usage is known.
The --resume flag skips completed and verified runs; an incomplete run may require
a separate tag according to its runner.

The launcher expects the exact recovered Exp1 split directory,
Exp2/3 splits_fixed42, and the revised Exp4 split directory.
If a dataset/split sits in a differently named folder, provide the actual
container path with Docker -e DATASET_DIR=/data/... or -e SPLIT_DIR=/splits/....
If any verification fails, recover the matching source files; do not weaken the checks.

## 3. Save the built image

```bash
docker save pftl-phase2:tf2.16.2 | gzip > pftl-phase2-tf2.16.2.tar.gz
```

On another Docker-enabled GPU host:

```bash
gunzip -c pftl-phase2-tf2.16.2.tar.gz | docker load
```

For a provider that accepts custom registry images, push to a private registry
when you are ready; do not publish unpublished code publicly by default.
This recipe includes sshd and tmux but does not configure SSH credentials or a
provider-specific startup command. Configure the provider's connection mechanism
separately if deploying as a managed GPU pod.

## Status

The recipe is not GPU-tested here. Before treating the image as a final
reproducibility artifact, build it, verify the mounted dataset and split hashes,
and perform GPU smoke tests for each experiment plus the studies (two rounds).
