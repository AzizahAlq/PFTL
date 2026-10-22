#!/usr/bin/env python3.10



"""

Standalone Client 4 — Transformer

=================================



Architecture:



    Feature Projection Dense(32) + Feature-ID Embedding

        ->

    Transformer Encoder

        - 4-head self-attention

        - key_dim = 8

        - FFN = 64

        - residual connections

        - layer normalization

        ->

    Global Average Pooling

        ->

    Private Dense(32)

        ->

    Private Adapter Dense(8)

        ->

    Local Interface Dense(8)

        ->

    Private 10-class Classifier





Standalone:

    - No server communication

    - No federated aggregation

    - No validation gate

    - No gamma blending

    - No prototype sharing





OUTPUT:



All seeds are stored in ONE CSV:



    client4_standalone_final_metrics.csv



Each seed = one row.



If the same seed is rerun, the previous row for that

seed is replaced.

"""





# ============================================================

# Imports

# ============================================================



import os

import random

import time

from pathlib import Path





# ============================================================

# Reproducibility

# ============================================================



SEED = 45



os.environ["PYTHONHASHSEED"] = str(SEED)

os.environ["TF_DETERMINISTIC_OPS"] = "1"

os.environ["TF_CUDNN_DETERMINISTIC"] = "1"

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"



random.seed(SEED)



import numpy as np

np.random.seed(SEED)



import pandas as pd

import tensorflow as tf



tf.random.set_seed(SEED)



tf.config.threading.set_intra_op_parallelism_threads(1)

tf.config.threading.set_inter_op_parallelism_threads(1)



from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.utils.class_weight import compute_class_weight

from sklearn.metrics import (

    accuracy_score,

    precision_recall_fscore_support,

)



from tensorflow.keras import (

    layers,

    models,

    optimizers,

)





# ============================================================

# Experiment settings

# ============================================================



CLIENT_ID = "client4"

ARCHITECTURE = "Transformer"



NUM_EPOCHS = 50

BATCH_SIZE = 128

LEARNING_RATE = 0.001



PRIVATE_DIM = 8

INTERFACE_DIM = 8



CLIP_NORM = 1.0



TEST_SIZE = 0.15

VAL_SIZE_FROM_TRAIN = (

    0.15 / (1.0 - TEST_SIZE)

)





# ============================================================

# Transformer settings

# ============================================================



EMBED_DIM = 32



NUM_HEADS = 4



KEY_DIM = 8



FF_DIM = 64



PRIVATE_DENSE = 32



TRANSFORMER_DROPOUT = 0.10





# ============================================================

# Paths

# ============================================================



BASE_DIR = Path(

    "/nfs/aalqahtani/Proto_PFTL_Multi_class/"

    "PFTL_Multi_Models"

)



DATA_DIR = Path(

    "/nfs/aalqahtani/Proto_PFTL_Multi_class/"

    "FedProtoVsPFTL"

)



CSV_PATH = (

    DATA_DIR

    / "Multi_class_Datasets"

    / "ton_iot_10_virtual_clients"

    / "ton_iot_client04.csv"

)





# ============================================================

# Output

# ============================================================



OUT_DIR = (

    BASE_DIR

    / "standalone_logs"

    / "client4_transformer"

)



OUT_DIR.mkdir(

    parents=True,

    exist_ok=True,

)





# ============================================================

# ONE CSV FOR ALL SEEDS

# ============================================================



FINAL_METRICS_CSV = (

    OUT_DIR

    / "client4_standalone_final_metrics.csv"

)





# ============================================================

# Labels

# ============================================================



LABEL_COL = "Attack"



CLASS_NAMES = [

    "Benign",

    "xss",

    "password",

    "injection",

    "ransomware",

    "scanning",

    "backdoor",

    "mitm",

    "ddos",

    "dos",

]



CLASS_TO_ID = {

    name: idx

    for idx, name in enumerate(CLASS_NAMES)

}





# ============================================================

# Data loading

# ============================================================



def load_data():



    if not CSV_PATH.exists():



        raise FileNotFoundError(

            f"Dataset not found: {CSV_PATH}"

        )



    print()

    print("=" * 80)

    print("LOADING DATA")

    print("=" * 80)



    print(

        f"Dataset: {CSV_PATH}"

    )



    df = pd.read_csv(

        CSV_PATH,

        low_memory=False,

    )



    # --------------------------------------------------------

    # Clean column names

    # --------------------------------------------------------



    df.columns = (

        df.columns

        .astype(str)

        .str.replace(

            "\ufeff",

            "",

            regex=False,

        )

        .str.strip()

    )



    # --------------------------------------------------------

    # Check label

    # --------------------------------------------------------



    if LABEL_COL not in df.columns:



        raise ValueError(

            f"Label column '{LABEL_COL}' not found."

        )



    # --------------------------------------------------------

    # Clean labels

    # --------------------------------------------------------



    labels = (

        df[LABEL_COL]

        .astype(str)

        .str.replace(

            "\ufeff",

            "",

            regex=False,

        )

        .str.replace(

            "�",

            "-",

            regex=False,

        )

        .str.replace(

            r"\s+",

            " ",

            regex=True,

        )

        .str.strip()

    )



    # --------------------------------------------------------

    # Unknown labels

    # --------------------------------------------------------



    unknown = sorted(

        set(labels.unique())

        - set(CLASS_NAMES)

    )



    if unknown:



        raise ValueError(

            f"Unexpected labels: {unknown}"

        )



    # --------------------------------------------------------

    # Require aligned 10 classes

    # --------------------------------------------------------



    missing = sorted(

        set(CLASS_NAMES)

        - set(labels.unique())

    )



    if missing:



        raise ValueError(

            "Aligned-label experiment requires "

            f"all 10 classes. Missing: {missing}"

        )



    # --------------------------------------------------------

    # Map labels

    # --------------------------------------------------------



    y = (

        labels

        .map(CLASS_TO_ID)

        .astype(np.int32)

        .to_numpy()

    )



    # --------------------------------------------------------

    # Remove metadata

    # --------------------------------------------------------



    excluded = {

        LABEL_COL,

        "source_row_id",

        "Label",

        "binary_label",

        "local_label_id",

        "semantic_label",

        "original_label",

    }



    Xdf = (

        df.drop(

            columns=[

                c

                for c in excluded

                if c in df.columns

            ],

            errors="ignore",

        )

        .select_dtypes(

            include=[np.number]

        )

        .replace(

            [np.inf, -np.inf],

            np.nan,

        )

        .fillna(0.0)

    )



    if Xdf.shape[1] == 0:



        raise ValueError(

            "No numeric features remained."

        )



    X = Xdf.to_numpy(

        dtype=np.float32

    )



    idx = np.arange(

        len(y),

        dtype=np.int64,

    )



    # ========================================================

    # Dataset information

    # ========================================================



    print()

    print("Dataset information")

    print("-" * 80)



    print(

        f"Total samples:   {len(y)}"

    )



    print(

        f"Input features:  {X.shape[1]}"

    )



    print(

        f"Number classes:  {len(np.unique(y))}"

    )



    print(

        f"Seed:            {SEED}"

    )



    # ========================================================

    # Train / test

    # ========================================================



    train_idx, test_idx = train_test_split(



        idx,



        test_size=TEST_SIZE,



        random_state=SEED,



        stratify=y,

    )



    # ========================================================

    # Train / validation

    # ========================================================



    train_idx, val_idx = train_test_split(



        train_idx,



        test_size=VAL_SIZE_FROM_TRAIN,



        random_state=SEED,



        stratify=y[train_idx],

    )



    # ========================================================

    # Standardization

    #

    # Fit only on training data

    # ========================================================



    scaler = StandardScaler()



    X_train = scaler.fit_transform(

        X[train_idx]

    ).astype(np.float32)



    X_val = scaler.transform(

        X[val_idx]

    ).astype(np.float32)



    X_test = scaler.transform(

        X[test_idx]

    ).astype(np.float32)



    # ========================================================

    # Transformer input

    #

    # Each network feature = one token

    #

    # (samples, features)

    #       ->

    # (samples, features, 1)

    # ========================================================



    X_train = (

        X_train[..., np.newaxis]

        .astype(np.float32)

    )



    X_val = (

        X_val[..., np.newaxis]

        .astype(np.float32)

    )



    X_test = (

        X_test[..., np.newaxis]

        .astype(np.float32)

    )



    # --------------------------------------------------------

    # Labels

    # --------------------------------------------------------



    y_train = (

        y[train_idx]

        .astype(np.int32)

    )



    y_val = (

        y[val_idx]

        .astype(np.int32)

    )



    y_test = (

        y[test_idx]

        .astype(np.int32)

    )



    # ========================================================

    # Class weights

    # ========================================================



    classes = np.unique(

        y_train

    )



    weights = compute_class_weight(



        class_weight="balanced",



        classes=classes,



        y=y_train,

    )



    class_weight = {



        int(c): float(w)



        for c, w in zip(

            classes,

            weights,

        )

    }



    # ========================================================

    # Split information

    # ========================================================



    print()

    print("Split information")

    print("-" * 80)



    print(

        f"Train samples: {len(y_train)}"

    )



    print(

        f"Val samples:   {len(y_val)}"

    )



    print(

        f"Test samples:  {len(y_test)}"

    )



    print(

        f"Transformer input shape: "

        f"{X_train.shape}"

    )



    print()



    return (

        X_train,

        X_val,

        X_test,

        y_train,

        y_val,

        y_test,

        class_weight,

    )





# ============================================================

# Transformer block

# ============================================================



class FeatureIdentityEmbedding(layers.Layer):
    """Learned identity vector for each fixed IDS feature/token."""

    def __init__(self, num_features, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_features = int(num_features)
        self.embed_dim = int(embed_dim)

    def build(self, input_shape):
        self.feature_embeddings = self.add_weight(
            name="feature_embeddings",
            shape=(1, self.num_features, self.embed_dim),
            initializer="glorot_uniform",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        return inputs + self.feature_embeddings


def transformer_block(

    x,

    embed_dim,

    num_heads,

    key_dim,

    ff_dim,

    dropout_rate,

):



    # ========================================================

    # Multi-head self-attention

    # ========================================================



    attention_output = layers.MultiHeadAttention(



        num_heads=num_heads,



        key_dim=key_dim,



        dropout=dropout_rate,



        name="private_multihead_attention",



    )(

        x,

        x,

    )



    attention_output = layers.Dropout(



        dropout_rate,



        name="private_attention_dropout",



    )(attention_output)



    # ========================================================

    # Residual connection

    # ========================================================



    x = layers.Add(

        name="private_attention_residual"

    )([

        x,

        attention_output,

    ])



    x = layers.LayerNormalization(



        epsilon=1e-6,



        name="private_attention_norm",



    )(x)



    # ========================================================

    # Feed-forward network

    # ========================================================



    ff_output = layers.Dense(



        ff_dim,



        activation="relu",



        name="private_transformer_ff1",



    )(x)



    ff_output = layers.Dropout(



        dropout_rate,



        name="private_transformer_ff_dropout",



    )(ff_output)



    ff_output = layers.Dense(



        embed_dim,



        activation=None,



        name="private_transformer_ff2",



    )(ff_output)



    # ========================================================

    # Residual connection

    # ========================================================



    x = layers.Add(

        name="private_ff_residual"

    )([

        x,

        ff_output,

    ])



    x = layers.LayerNormalization(



        epsilon=1e-6,



        name="private_ff_norm",



    )(x)



    return x





# ============================================================

# Client 4 Transformer

# ============================================================



def build_model(

    input_shape,

    num_classes,

):



    inputs = layers.Input(



        shape=input_shape,



        name="input",

    )



    # ========================================================

    # Feature projection

    #

    # Each scalar feature becomes a 32-D token

    # ========================================================



    x = layers.Dense(



        EMBED_DIM,



        activation=None,



        name="private_feature_projection",



    )(inputs)

    # Give every fixed IDS column its own learned identity.
    # This is lightweight and does not add another Transformer block.
    x = FeatureIdentityEmbedding(
        num_features=input_shape[0],
        embed_dim=EMBED_DIM,
        name="private_feature_identity",
    )(x)




    # ========================================================

    # Transformer encoder

    # ========================================================



    x = transformer_block(



        x=x,



        embed_dim=EMBED_DIM,



        num_heads=NUM_HEADS,



        key_dim=KEY_DIM,



        ff_dim=FF_DIM,



        dropout_rate=TRANSFORMER_DROPOUT,

    )



    # ========================================================

    # Global pooling

    # ========================================================



    x = layers.GlobalAveragePooling1D(



        name="private_transformer_pool"



    )(x)



    # ========================================================

    # Private representation

    # ========================================================



    x = layers.Dense(



        PRIVATE_DENSE,



        activation="relu",



        name="private_transformer_dense",



    )(x)



    x = layers.Dropout(



        0.25,



        name="private_transformer_dropout",



    )(x)



    # ========================================================

    # Private adapter

    # ========================================================



    x = layers.Dense(



        PRIVATE_DIM,



        activation="relu",



        name="private_adapter",



    )(x)



    # ========================================================

    # Interface Dense(8)

    #

    # Standalone = local

    # PFTL       = shared

    # ========================================================



    x = layers.Dense(



        INTERFACE_DIM,



        activation="relu",



        name="shared_interface",



    )(x)



    # ========================================================

    # Private classifier

    # ========================================================



    logits = layers.Dense(



        num_classes,



        activation=None,



        name="local_classifier_logits",



    )(x)



    return models.Model(



        inputs=inputs,



        outputs=logits,



        name="Standalone_Client4_Transformer",

    )





# ============================================================

# Evaluation

# ============================================================



def evaluate(

    model,

    X,

    y,

):



    logits = model.predict(



        X,



        batch_size=BATCH_SIZE,



        verbose=0,

    )



    predictions = np.argmax(

        logits,

        axis=1,

    )



    # ========================================================

    # Accuracy

    # ========================================================



    accuracy = accuracy_score(

        y,

        predictions,

    )



    # ========================================================

    # Macro

    # ========================================================



    (

        macro_precision,

        macro_recall,

        macro_f1,

        _,

    ) = precision_recall_fscore_support(



        y,



        predictions,



        average="macro",



        zero_division=0,

    )



    # ========================================================

    # Weighted

    # ========================================================



    (

        weighted_precision,

        weighted_recall,

        weighted_f1,

        _,

    ) = precision_recall_fscore_support(



        y,



        predictions,



        average="weighted",



        zero_division=0,

    )



    return {



        "accuracy":

            float(accuracy),



        "macro_precision":

            float(macro_precision),



        "macro_recall":

            float(macro_recall),



        "macro_f1":

            float(macro_f1),



        "weighted_precision":

            float(weighted_precision),



        "weighted_recall":

            float(weighted_recall),



        "weighted_f1":

            float(weighted_f1),

    }





# ============================================================

# Save all seeds in ONE CSV

# ============================================================



def save_result(

    final_row,

):



    new_result = pd.DataFrame(

        [final_row]

    )



    # --------------------------------------------------------

    # If CSV already exists

    # --------------------------------------------------------



    if FINAL_METRICS_CSV.exists():



        existing = pd.read_csv(

            FINAL_METRICS_CSV

        )



        # ----------------------------------------------------

        # Remove current seed if it already exists

        #

        # Rerunning seed 308 replaces the old seed 308.

        # ----------------------------------------------------



        if "seed" in existing.columns:



            existing = existing[

                existing["seed"] != SEED

            ].copy()



        combined = pd.concat(

            [

                existing,

                new_result,

            ],

            ignore_index=True,

        )



    else:



        combined = new_result



    # --------------------------------------------------------

    # Sort by seed

    # --------------------------------------------------------



    combined = (

        combined

        .sort_values(

            by="seed"

        )

        .reset_index(

            drop=True

        )

    )



    # --------------------------------------------------------

    # Save ONE CSV

    # --------------------------------------------------------



    combined.to_csv(

        FINAL_METRICS_CSV,

        index=False,

    )



    return combined





# ============================================================

# Main

# ============================================================



def main():



    print()

    print("=" * 80)

    print("CLIENT 4 — STANDALONE TRANSFORMER")

    print("=" * 80)



    print(

        f"Client:       {CLIENT_ID}"

    )



    print(

        f"Architecture: {ARCHITECTURE}"

    )



    print(

        f"Seed:         {SEED}"

    )



    print(

        f"Epochs:       {NUM_EPOCHS}"

    )



    print(

        f"Batch size:   {BATCH_SIZE}"

    )



    print(

        f"LR:           {LEARNING_RATE}"

    )



    print()



    print(

        "Architecture: "

        "Projection(32) + Feature-ID -> "

        "Transformer(4 heads, FF64) -> "

        "Dense(32) -> "

        "Private Adapter(8) -> "

        "Interface(8) -> "

        "Classifier"

    )



    print("=" * 80)



    # ========================================================

    # Load data

    # ========================================================



    (

        X_train,

        X_val,

        X_test,

        y_train,

        y_val,

        y_test,

        class_weight,

    ) = load_data()



    # ========================================================

    # Build model

    # ========================================================



    model = build_model(



        input_shape=(

            X_train.shape[1],

            X_train.shape[2],

        ),



        num_classes=len(

            CLASS_NAMES

        ),

    )



    # ========================================================

    # Compile

    # ========================================================



    model.compile(



        optimizer=optimizers.Adam(



            learning_rate=

                LEARNING_RATE,



            clipnorm=

                CLIP_NORM,

        ),



        loss=

            tf.keras.losses

            .SparseCategoricalCrossentropy(

                from_logits=True

            ),



        metrics=[

            tf.keras.metrics

            .SparseCategoricalAccuracy(

                name="accuracy"

            )

        ],

    )



    model.summary()



    TOTAL_PARAMETERS = int(

        model.count_params()

    )



    print()

    print(

        f"Total parameters: "

        f"{TOTAL_PARAMETERS:,}"

    )

    print()



    # ========================================================

    # Training

    #

    # Time ONLY model.fit()

    # ========================================================



    print("=" * 80)

    print("START TRAINING")

    print("=" * 80)



    start_time = time.perf_counter()



    model.fit(



        X_train,



        y_train,



        validation_data=(

            X_val,

            y_val,

        ),



        epochs=

            NUM_EPOCHS,



        batch_size=

            BATCH_SIZE,



        class_weight=

            class_weight,



        shuffle=True,



        verbose=2,

    )



    total_training_time_sec = (

        time.perf_counter()

        - start_time

    )



    # ========================================================

    # Validation

    # ========================================================



    print()

    print("=" * 80)

    print("FINAL VALIDATION EVALUATION")

    print("=" * 80)



    val_metrics = evaluate(

        model,

        X_val,

        y_val,

    )



    # ========================================================

    # Test

    # ========================================================



    print()

    print("=" * 80)

    print("FINAL TEST EVALUATION")

    print("=" * 80)



    test_metrics = evaluate(

        model,

        X_test,

        y_test,

    )



    # ========================================================

    # Final row

    # ========================================================



    final_row = {



        # ----------------------------------------------------

        # Identity

        # ----------------------------------------------------



        "client_id":

            CLIENT_ID,



        "architecture":

            ARCHITECTURE,



        "seed":

            SEED,



        # ----------------------------------------------------

        # Dataset

        # ----------------------------------------------------



        "samples_train":

            len(y_train),



        "samples_val":

            len(y_val),



        "samples_test":

            len(y_test),



        "input_features":

            int(

                X_train.shape[1]

            ),



        # ----------------------------------------------------

        # Transformer architecture

        # ----------------------------------------------------



        "transformer_embed_dim":

            EMBED_DIM,



        "transformer_heads":

            NUM_HEADS,



        "transformer_key_dim":

            KEY_DIM,



        "transformer_ff_dim":

            FF_DIM,



        "private_dense":

            PRIVATE_DENSE,



        # ----------------------------------------------------

        # Adapter / interface

        # ----------------------------------------------------



        "private_adapter_dim":

            PRIVATE_DIM,



        "interface_dim":

            INTERFACE_DIM,



        "num_classes":

            len(CLASS_NAMES),



        # ----------------------------------------------------

        # Training configuration

        # ----------------------------------------------------



        "epochs":

            NUM_EPOCHS,



        "batch_size":

            BATCH_SIZE,



        "learning_rate":

            LEARNING_RATE,



        "total_parameters":

            TOTAL_PARAMETERS,



        # ----------------------------------------------------

        # TRAINING TIME

        # ----------------------------------------------------



        "total_training_time_sec":

            float(

                total_training_time_sec

            ),



        # ====================================================

        # Validation

        # ====================================================



        "val_accuracy":

            val_metrics[

                "accuracy"

            ],



        "val_macro_precision":

            val_metrics[

                "macro_precision"

            ],



        "val_macro_recall":

            val_metrics[

                "macro_recall"

            ],



        "val_macro_f1":

            val_metrics[

                "macro_f1"

            ],



        "val_weighted_precision":

            val_metrics[

                "weighted_precision"

            ],



        "val_weighted_recall":

            val_metrics[

                "weighted_recall"

            ],



        "val_weighted_f1":

            val_metrics[

                "weighted_f1"

            ],



        # ====================================================

        # Test

        # ====================================================



        "test_accuracy":

            test_metrics[

                "accuracy"

            ],



        "test_macro_precision":

            test_metrics[

                "macro_precision"

            ],



        "test_macro_recall":

            test_metrics[

                "macro_recall"

            ],



        "test_macro_f1":

            test_metrics[

                "macro_f1"

            ],



        "test_weighted_precision":

            test_metrics[

                "weighted_precision"

            ],



        "test_weighted_recall":

            test_metrics[

                "weighted_recall"

            ],



        "test_weighted_f1":

            test_metrics[

                "weighted_f1"

            ],

    }



    # ========================================================

    # Save all seeds together

    # ========================================================



    all_results = save_result(

        final_row

    )



    # ========================================================

    # Print final results

    # ========================================================



    print()

    print("=" * 80)

    print("FINAL STANDALONE RESULTS")

    print("=" * 80)



    print(

        f"Client:                  "

        f"{CLIENT_ID}"

    )



    print(

        f"Architecture:            "

        f"{ARCHITECTURE}"

    )



    print(

        f"Seed:                    "

        f"{SEED}"

    )



    print("-" * 80)



    print("VALIDATION")



    print(

        f"Accuracy:                "

        f"{val_metrics['accuracy']:.6f}"

    )



    print(

        f"Macro-Precision:         "

        f"{val_metrics['macro_precision']:.6f}"

    )



    print(

        f"Macro-Recall:            "

        f"{val_metrics['macro_recall']:.6f}"

    )



    print(

        f"Macro-F1:                "

        f"{val_metrics['macro_f1']:.6f}"

    )



    print(

        f"Weighted-Precision:      "

        f"{val_metrics['weighted_precision']:.6f}"

    )



    print(

        f"Weighted-Recall:         "

        f"{val_metrics['weighted_recall']:.6f}"

    )



    print(

        f"Weighted-F1:             "

        f"{val_metrics['weighted_f1']:.6f}"

    )



    print("-" * 80)



    print("TEST")



    print(

        f"Accuracy:                "

        f"{test_metrics['accuracy']:.6f}"

    )



    print(

        f"Macro-Precision:         "

        f"{test_metrics['macro_precision']:.6f}"

    )



    print(

        f"Macro-Recall:            "

        f"{test_metrics['macro_recall']:.6f}"

    )



    print(

        f"Macro-F1:                "

        f"{test_metrics['macro_f1']:.6f}"

    )



    print(

        f"Weighted-Precision:      "

        f"{test_metrics['weighted_precision']:.6f}"

    )



    print(

        f"Weighted-Recall:         "

        f"{test_metrics['weighted_recall']:.6f}"

    )



    print(

        f"Weighted-F1:             "

        f"{test_metrics['weighted_f1']:.6f}"

    )



    print("-" * 80)



    print(

        f"Training time:           "

        f"{total_training_time_sec:.6f} sec"

    )



    print(

        f"Total parameters:        "

        f"{TOTAL_PARAMETERS:,}"

    )



    print(

        f"Seeds currently saved:   "

        f"{len(all_results)}"

    )



    print("=" * 80)



    print(

        f"All seed results saved to:\n"

        f"{FINAL_METRICS_CSV}"

    )



    print("=" * 80)





# ============================================================

# Entry

# ============================================================



if __name__ == "__main__":

    main()