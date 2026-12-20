# AlignFed — Experiment 1

Restored from your AlignFed_Exp1_with_analysis.zip (2026-12-08).
Six gRPC clients exchange a global classifier with the server; fixed unit
hypersphere targets and the original target-alignment loss are retained. This is a
fine-grained label-mapped adaptation, not the authors' original implementation.
With 61 global classes in 8 dimensions, the targets are approximately spread on a
hypersphere, not an exact regular simplex. The server runs on CPU when launched by
the shared batch runner; clients use the GPU. The prior results and log archives
were deliberately not copied into the new fixed-split evaluation.

All six clients load the same canonical mapped datasets, precomputed split seed 42,
features and training seeds as the other methods. See the root README for commands.

Training is not validated end-to-end; run the one-round smoke test first.
