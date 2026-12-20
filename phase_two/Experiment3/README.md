# Experiment 3 — heterogeneous architectures, aligned ten-class labels

Code-only RunPod package for the five existing methods. The source ZIP is untouched. No previous results, Python caches, outdated scripts, duplicate old AlignFed implementations, or datasets are included.

## Experimental protocol
- Nine disjoint virtual ToN-IoT clients: actual complete files `ton_iot_client01.csv` through `ton_iot_client09.csv`; client 10 is not used.
- 20,000 rows and 77 numeric features per client, ten aligned class IDs in the canonical order: Benign, xss, password, injection, ransomware, scanning, backdoor, mitm, ddos, dos.
- **Fixed stratified split seed 42**: 14,000 train, 3,000 validation, 3,000 test. Dataset SHA-256, split hash and source_row_id manifests verified across seeds and methods; train-only StandardScaler and training class weights. Exclude source IDs and labels from features, replace nonfinite numeric feature values with zero as original scripts did.
- Uses exactly the same 30 training seeds as standardized Experiment 1/2: 32,123,12,999,308,5,77,45,101,190,17,42,88,202,314,512,777,888,2026,4096,64,256,321,456,567,678,789,1024,2048,3141. This replaces the original Experiment 3 list that contained different last-ten seeds.
- 50 communication rounds (the original Experiment 3 setting), one local epoch per round; Standalone 50 epochs. Batch size 128. Private adapter and common interface dimensions 8. The original model family and widths are retained per client.
- C1, C5, C9 MLP (64,32); C2 CNN (32,64); C6 CNN (64,128); C3/C7 LSTM (64 units then Dense32); C4/C8 transformer (32-D feature projection, 4 attention heads, FF64). No clients changed architecture. MLP input is (N,77), other clients (N,77,1). FedProto C5's previous accidental channel dimension removed.
- Standalone, FedProto, PFTL, FedGH use their original local Adam 0.001 settings. FedGH preserves original server class-mean SGD, default 1 header epoch and LR .01; AlignFed preserves original SGD .01, momentum .5, cosine alignment with annealed lambda 20→2, and fixed optimized target vectors. Its original CE is unweighted; the loader still computes balanced training class weights. These are method-specific choices retained from supplied code, not official reproduction claims or the same hyperparameters as Experiment 2's newly implemented adaptations.
- PFTL adaptive gamma and original client-specific epsilon retained (C6 .01, others .001). FedProto preserves original class-wise prototype aggregation. PFTL server already publishes its first full aggregate only after nine submissions. All servers restricted to loopback and fresh per seed.
- AlignFed's bundled compressed/redundant model loader was replaced with inspectable, model-only definitions from the supplied matching FedGH/PFTL architectures; no algorithm change to AlignFed's local objective/aggregation.
- Original source metrics/communication accounting are retained, but their scope varies between methods. The canonical result collector also computes a common server-observed serialized application-payload metric (upload once per accepted client/round; download once per new server model version; counts the AlignFed initial global header and targets, excludes empty initial state for other methods). Repeated download payloads are reported separately. These bytes exclude protobuf envelope and network-layer traffic; don't mix with legacy logs or compare against Experiment 2 tensor-byte simulations directly.

## Prepare on RunPod
Place the code at PFTL_2/phase_two/Experiment3. Put the complete dataset at PFTL_2/datasets/phase_two_datasets/ton_iot_10_virtual_clients. If using a different path, set DATASET_DIR to the full absolute dataset folder. The previously uploaded dataset archives available in chat were truncated; use the original files from your MacBook. This package refuses truncated, wrongly labeled or overlapping client partitions.

From the Experiment3 directory:
```bash
python -m pip install -r requirements_experiment3.txt
bash regenerate_proto.sh
python fixed_protocol.py check-data
python fixed_protocol.py prepare
```
The original protobuf stubs were generated with protobuf 6; regenerate with grpcio-tools 1.62.3 to match TensorFlow 2.16.2 and protobuf 4. Do not copy the Mac venv or replace working CUDA.

## Smoke test
```bash
python run_batch.py all --seed 32 --rounds 1 --tag smoke --execute
```
Use a uniquely named tag for reduced-round smoke tests. Dry run without --execute is safe. Federated methods start nine TensorFlow client processes concurrently with memory growth enabled and one CPU thread requested; Standalone runs sequentially. This may still exceed available GPU memory, particularly for Transformer/LSTM clients. Verify a complete seed before training all 30. Do not launch multiple full federations simultaneously on one RTX A4000.

## Full experiment
```bash
tmux new -s exp3
bash run_experiment.sh all
```
Or run one method at a time:
```bash
bash run_experiment.sh FedGH
bash run_experiment.sh AlignFed
```
For one full 50-round seed:
```bash
python run_batch.py PFTL --seed 32 --execute --resume
```
The default tag matched30 is reserved for 50-round runs. Completed seed results are immutable and --resume skips only validated complete results; failed or partial runs are preserved, and require a new tag for retries.

## Outputs
Each method/seed/client has a separate result folder under results/matched30. Every successful federation has all 50 server aggregation rounds with all nine clients; each client final-test row is validated against its identical split manifest. Read run.log on failure. Save the results to persistent storage or transfer them off the pod before stopping/terminating it.

```bash
python collect_fixed_results.py --tag matched30
```
Creates all_final_metrics.csv and seed_coverage.csv. Keep incomplete seed information and compare only common seeds for paired tests. Use the common communication fields for comparable payload accounting and retain each method's original raw logs.

## Validation scope
Python syntax, shell syntax, dry run, synthetic fixed-split/data-shape/seed-identity tests, and synthetic final-metric validator checks have been performed. The editing environment lacks TensorFlow and gRPC; no genuine GPU training or scientific metrics have been generated. Run a smoke test on your TensorFlow 2.16.2 server before committing expensive GPU time.
