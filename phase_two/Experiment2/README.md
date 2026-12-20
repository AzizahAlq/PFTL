# Experiment 2 — nine-client aligned-label comparison (fixed split 42)
Code only. No dataset files, old metrics, or fabricated results are bundled.

## Protocol
- Methods: Standalone, FedProto, PFTL (adaptive), FedGH, AlignFed.
- Nine disjoint ToN-IoT virtual clients, files `ton_iot_client01.csv` through `ton_iot_client09.csv`. Client 10 is intentionally unused.
- Expected per client: 20,000 samples, 77 numeric features, ten aligned Attack classes, globally nonoverlapping source_row_id. Source row ID, Label, Attack and related label fields are excluded from the feature matrix.
- Fixed stratified split seed 42: 14,000 train / 3,000 validation / 3,000 test. A single immutable per-client row manifest, dataset SHA-256, and split hash are checked across methods and seeds. StandardScaler and balanced class weights are fitted on training only. Numeric nonfinite values are replaced with zero before scaling, matching the original behavior. Unknown labels, missing classes, incorrect sizes/schema or duplicate IDs fail closed.
- Same 30 training seeds for all methods: 32,123,12,999,308,5,77,45,101,190,17,42,88,202,314,512,777,888,2026,4096,64,256,321,456,567,678,789,1024,2048,3141.
- 40 FL rounds, 1 local epoch/round, 40 Standalone epochs, batch 128, Adam 0.001, 8-D private dense and 8-D interface. No early stopping or selection on the test split.
- Matched private CNNs, retaining PFTL's original widths: C1 16/32; C2 32/64; C3 64/128; C4 8/16/32; C5 32/64; C6 64/128; C7 16/32/64; C8 32/128/128; C9 64/64/128. Each conv uses valid padding, ReLU and BN; first conv followed by maxpool2 and dropout .25, global average pooling at the end.
- Standalone C1/C4/C7 previously used 50 epochs and different architectures; matched here to 40 and PFTL. Other Standalone mismatches fixed (C8/C9) and FedProto C8 first conv corrected. Standalone IDs C5/C6/C8/C9 and dataset paths C5/C6/C9, and output path C4/C7 fixed. All 27 original data loaders use the common protocol, and hardcoded filesystem paths and stale protobuf imports are removed.
- Original PFTL adaptive mixing/gate retained (epsilon .01 for C6/C7 and .001 for other clients). No partial first-round server weights are published: first aggregate only after all nine updates; rejects/timeouts stop the run. Server uses localhost only. FedProto keeps the original class-count-weighted aligned prototype aggregation.
- FedGH: adaptation of the Experiment 1 implementation. Private encoders, global 8x10 head, one 8-D mean per class per client (equal weight per client-class mean for server CE), five server head training steps per round; broadcasts updated classifier.
- AlignFed: adaptation of Experiment 1 implementation. Private encoders, common classifier, 10 fixed normalized 8-D targets optimized for separation (300 Adam steps, temperature .1), local weighted CE plus squared Euclidean target-alignment loss (weight 1), training-sample-weighted head aggregation. The 10 class vectors in eight dimensions are optimized, not claimed to be an exact simplex.
- FedGH and AlignFed simulate synchronous server/client interactions in one process: their communication logs count logical tensor bytes, **not** measured gRPC wire traffic. Do not compare these directly to serialized payload bytes or use their wall times as network measurements. These additions are aligned-label adaptations, not official reproduction packages.
- GPU nondeterminism and implementation differences may still affect results. No actual TensorFlow training has been executed in this editing environment; run a one-round smoke test on RunPod before launching 30 seeds.

## RunPod preparation
Place this folder inside `PFTL_2/phase_two/Experiment2` and the complete original dataset folder at `PFTL_2/datasets/phase_two_datasets/ton_iot_10_virtual_clients`.
Alternatively set DATASET_DIR explicitly to the absolute path of the nine original CSVs. The attached dataset copies were truncated, so use the actual complete original files from your Mac and check them first. Ensure results are written to mounted persistent storage or copy them to your Mac before terminating the rented GPU.

From the Experiment2 directory:
```bash
python -m pip install -r requirements_experiment2.txt
bash regenerate_proto.sh
python fixed_protocol.py check-data
python fixed_protocol.py prepare
python run_batch.py all --seed 32 --rounds 1 --tag smoke --execute
```
The protobuf stubs originally required protobuf 6; regenerate using grpcio-tools 1.62.3 to work with TF 2.16.2's protobuf constraint. Do not reinstall CUDA or use the transferred Mac venv. The GPU image already has TensorFlow 2.16.2; pip should keep that version.
If the GPU smoke test succeeds:
```bash
tmux new -s exp2
bash run_experiment.sh all
```
Or one method / selected seed:
```bash
python run_batch.py FedGH --seed 32 123 --execute --resume
python run_batch.py AlignFed --seed 32 123 --execute --resume
```
Default tag matched30 is reserved for full 40-round runs. PFTL and FedProto run nine TensorFlow client processes concurrently, while Standalone trains sequentially and the two added methods share a single process. Memory growth and limited CPU threads are set. A GPU with limited VRAM may still OOM; smoke test first. Do not launch multiple full runs on your A4000 simultaneously.

## Outputs
`results/matched30/<method>/seed_<seed>/client1/...client9`, including logs, split metadata, scalers and final test CSVs. Each seed is marked completed only after all nine result files and split audits validate (and all gRPC server aggregation rounds are present). A partial/failed run is never overwritten. A new tag can be used to retry, preserving existing results.
```bash
python collect_fixed_results.py --tag matched30
```
Writes all_final_metrics.csv and seed_coverage.csv. Use common completed seeds for paired statistics; no silently dropped failed seeds. See per-client run.log or launcher/run.log for troubleshooting.

## Validation
`python tests/test_protocol.py` checks nine synthetic clients, split reproducibility, training-only scaling, tamper/truncation/overlap rejection, and original client script IDs. This is not a training or scientific evaluation.
