#!/usr/bin/env python3.10







# ============================================================







# PTFL Client (Design-B + STRICT BARRIER)







# ============================================================







# What you asked (fixed):







# 1) Client does NOT send anything at init. It starts LOCAL training first.







# 2) After finishing local training for server_round=r, it sends shared weights for round=r







# 3) STRICT BARRIER: after sending round=r, client blocks until server_round >= r+1







# 4) No "set_weights length 0" crash: never set_shared unless weights has (kernel,bias) len==2







# 5) Uses YOUR generated modules: myproto_pb2 / myproto_pb2_grpc







# 6) Logs include SEED and CURVE_CSV stores ONLY macro-f1 (local vs global), as in your v2 style







# ============================================================















import os, time, csv, pickle, random







from datetime import datetime















# -------------------------







# Reproducibility







# -------------------------







SEED = 45















os.environ["PYTHONHASHSEED"] = str(SEED)







os.environ["TF_DETERMINISTIC_OPS"] = "1"







os.environ["TF_CUDNN_DETERMINISTIC"] = "1"







os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"















random.seed(SEED)







import numpy as np







np.random.seed(SEED)















import tensorflow as tf







tf.random.set_seed(SEED)







tf.config.threading.set_intra_op_parallelism_threads(1)







tf.config.threading.set_inter_op_parallelism_threads(1)















import pandas as pd







import grpc















from sklearn.model_selection import train_test_split







from sklearn.preprocessing import LabelEncoder, StandardScaler







from sklearn.utils.class_weight import compute_class_weight







from sklearn.metrics import (







    accuracy_score,







    precision_recall_fscore_support,







    classification_report,







    confusion_matrix







)















from tensorflow.keras import layers, models, optimizers















# IMPORTANT: use YOUR proto-generated modules







import myproto_pb2







import myproto_pb2_grpc























# -------------------------







# PTFL Settings







# -------------------------







SERVER_ADDRESS = os.environ.get("SERVER_ADDRESS", "localhost:50051")







CLIENT_ID      = os.environ.get("CLIENT_ID", "client8")







NUM_ROUNDS     = int(os.environ.get("NUM_ROUNDS", "50"))















PRIVATE_DIM = 8







SHARED_DIM  = 8







EMBED_DIM = 32



NUM_HEADS = 4



KEY_DIM = 8



FF_DIM = 64



TRANSFORMER_DROPOUT = 0.10















# -------------------------







# Data / Paths







# -------------------------







CSV_PATH  = os.environ.get(







    "CSV_PATH",







    "/nfs/aalqahtani/Proto_PFTL_Multi_class/FedProtoVsPFTL/Multi_class_Datasets/ton_iot_10_virtual_clients/ton_iot_client08.csv"







)







LABEL_COL = os.environ.get("LABEL_COL", "Attack")















# Fixed aligned CIC-ToN-IoT label space (same IDs as FedProto)







CLASS_NAMES = ['Benign', 'xss', 'password', 'injection', 'ransomware', 'scanning', 'backdoor', 'mitm', 'ddos', 'dos']







CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}















OUT_DIR = os.environ.get(



    "OUT_DIR",



    "/nfs/aalqahtani/Proto_PFTL_Multi_class/PFTL_Multi_Models/pftl_logs/client8_transformer"



)







os.makedirs(OUT_DIR, exist_ok=True)















COMM_LOG    = os.path.join(OUT_DIR, f"{CLIENT_ID}_comm_log.csv")







METRICS_LOG = os.path.join(OUT_DIR, f"{CLIENT_ID}_metrics_log.csv")  # two rows per round: LOCAL + GLOBAL







CURVE_CSV   = os.path.join(OUT_DIR, f"{CLIENT_ID}_local_vs_global_curve.csv")  # macro-f1 only







FINAL_TEST_CSV = os.path.join(OUT_DIR, f"{CLIENT_ID}_pftl_final_metrics.csv")















# -------------------------







# Split style (70/15/15)







# -------------------------







TEST_SIZE = 0.15







VAL_SIZE_FROM_TRAIN = 0.17647058823529413  # 0.15 / (1-0.15)















# Train config







EPOCHS_PER_ROUND = 1







BATCH_SIZE       = 128







LR               = 1e-3















# -------------------------







# Safety Switch + Adaptive Gamma







# -------------------------







ADAPT_GAMMA = True







EPS = 0.001 # MACRO-F1 margin















GAMMA_GLOBAL_INIT = 0.50







ETA = 0.05







TAU = 0.05







GAMMA_MIN = 0.10







GAMMA_MAX = 0.90















# -------------------------







# Networking + waiting







# -------------------------







MAX_GRPC_MSG = 50 * 1024 * 1024















WAIT_FOR_SERVER_MAX_SEC = 600







WAIT_FOR_SERVER_SLEEP_SEC = 2.0















# Barrier: after sending server_round=r, wait until server_round >= r+1







BARRIER_TIMEOUT_SEC = 900







BARRIER_POLL_SEC = 1.0























# ============================================================







# Utils







# ============================================================







def now_str():







    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")























def clip(x, lo, hi):







    return float(max(lo, min(hi, x)))























def safe_unpickle_weights(b: bytes):







    try:







        return pickle.loads(b)







    except Exception:







        return None























def is_valid_shared(weights_obj) -> bool:







    # shared_dense expects [kernel, bias] (len==2)







    return isinstance(weights_obj, (list, tuple)) and len(weights_obj) == 2























def predict_labels(model, X_batch, num_classes):







    probs = model.predict(X_batch, batch_size=1024, verbose=0)







    if num_classes == 2:







        return (probs.reshape(-1) >= 0.5).astype(int)







    return np.argmax(probs, axis=1)























def eval_all_metrics(model, X_eval, y_eval, num_classes):







    y_hat = predict_labels(model, X_eval, num_classes)







    acc = float(accuracy_score(y_eval, y_hat))















    mp, mr, mf1, _ = precision_recall_fscore_support(







        y_eval, y_hat, average="macro", zero_division=0







    )







    wp, wr, wf1, _ = precision_recall_fscore_support(







        y_eval, y_hat, average="weighted", zero_division=0







    )







    return acc, float(mp), float(mr), float(mf1), float(wp), float(wr), float(wf1)























def apply_unified_safety_adaptation(







    gamma_global,







    f1_local,







    f1_mixed,







    eps=EPS,







    eta=ETA,







    tau=TAU,







    adapt_gamma=ADAPT_GAMMA,







):







    # One unified signal is used for both the safety gate and gamma adaptation.







    delta = float(f1_mixed - f1_local)







    gate_margin = float(delta - float(eps))







    switch_on = int(gate_margin >= 0.0)















    if adapt_gamma:







        step = float(eta) * float(







            np.tanh(gate_margin / max(float(tau), 1e-8))







        )







        gamma_global = clip(







            float(gamma_global) + step,







            GAMMA_MIN,







            GAMMA_MAX,







        )







    else:







        gamma_global = float(gamma_global)















    gamma_local = 1.0 - gamma_global







    return gamma_local, gamma_global, delta, gate_margin, switch_on























def ensure_csv_headers():







    if not os.path.exists(COMM_LOG):







        with open(COMM_LOG, "w", newline="") as f:







            csv.writer(f).writerow(["seed", "round", "bytes_sent", "rtt_sec", "barrier_wait_sec", "timestamp"])















    if not os.path.exists(METRICS_LOG):







        with open(METRICS_LOG, "w", newline="") as f:







            csv.writer(f).writerow([







                "seed",







                "round",







                "stage",  # LOCAL / GLOBAL















                "train_loss", "train_acc",







                "val_loss", "val_acc",















                "acc",







                "macro_precision", "macro_recall", "macro_f1",







                "weighted_precision", "weighted_recall", "weighted_f1",















                "switch_on",







                "eps_margin",







                "gamma_local",







                "gamma_global",







                "delta_macro_f1_mixed_minus_local",







                "sent_weights_type",















                "local_train_time_sec",







                "mix_time_sec",







                "round_total_time_sec",















                "timestamp"







            ])















    if not os.path.exists(CURVE_CSV):







        with open(CURVE_CSV, "w", newline="") as f:







            # macro-f1 only, like your v2 clients







            csv.writer(f).writerow(["seed", "round", "local_macro_f1", "global_macro_f1", "switch_on", "gamma_global"])































def save_final_test_result(seed, acc, macro_p, macro_r, macro_f1, weighted_p, weighted_r, weighted_f1,



                           total_pftl_time_sec, total_local_training_time_sec, total_round_time_sec,



                           total_bytes_sent, samples_train, samples_val, samples_test, input_features, total_parameters):



    row = {"client_id": CLIENT_ID, "method": "PFTL", "architecture": "Transformer", "seed": int(seed),



           "samples_train": int(samples_train), "samples_val": int(samples_val), "samples_test": int(samples_test),



           "input_features": int(input_features), "transformer_embed_dim": EMBED_DIM, "transformer_heads": NUM_HEADS,



           "transformer_key_dim": KEY_DIM, "transformer_ff_dim": FF_DIM, "feature_identity_embedding": True, "private_dense": 32,



           "private_adapter_dim": PRIVATE_DIM, "shared_dim": SHARED_DIM, "num_classes": len(CLASS_NAMES),



           "rounds": NUM_ROUNDS, "epochs_per_round": EPOCHS_PER_ROUND, "batch_size": BATCH_SIZE, "learning_rate": LR,



           "total_parameters": int(total_parameters), "total_pftl_time_sec": float(total_pftl_time_sec),



           "total_local_training_time_sec": float(total_local_training_time_sec), "total_round_time_sec": float(total_round_time_sec),



           "total_bytes_sent": int(total_bytes_sent), "test_accuracy": float(acc), "test_macro_precision": float(macro_p),



           "test_macro_recall": float(macro_r), "test_macro_f1": float(macro_f1), "test_weighted_precision": float(weighted_p),



           "test_weighted_recall": float(weighted_r), "test_weighted_f1": float(weighted_f1), "timestamp": now_str()}



    new = pd.DataFrame([row])



    if os.path.exists(FINAL_TEST_CSV):



        old = pd.read_csv(FINAL_TEST_CSV)



        if "seed" in old.columns: old = old[old["seed"] != int(seed)].copy()



        new = pd.concat([old, new], ignore_index=True)



    new.sort_values("seed").reset_index(drop=True).to_csv(FINAL_TEST_CSV, index=False)



    print(f"[{CLIENT_ID}] Final metrics saved: {FINAL_TEST_CSV}")











def log_stage_row(







    seed, round_id, stage,







    train_loss, train_acc, val_loss, val_acc,







    acc, mp, mr, mf1, wp, wr, wf1,







    switch_on, eps_margin,







    gamma_local, gamma_global, delta_f1,







    sent_type,







    local_train_time, mix_time, round_total_time,







):







    with open(METRICS_LOG, "a", newline="") as f:







        csv.writer(f).writerow([







            int(seed),







            int(round_id),







            str(stage),







            f"{float(train_loss):.6f}", f"{float(train_acc):.6f}",







            f"{float(val_loss):.6f}",   f"{float(val_acc):.6f}",















            f"{float(acc):.6f}",







            f"{float(mp):.6f}", f"{float(mr):.6f}", f"{float(mf1):.6f}",







            f"{float(wp):.6f}", f"{float(wr):.6f}", f"{float(wf1):.6f}",















            int(switch_on),







            f"{float(eps_margin):.6f}",







            f"{float(gamma_local):.6f}",







            f"{float(gamma_global):.6f}",







            f"{float(delta_f1):+.6f}",







            str(sent_type),















            f"{float(local_train_time):.4f}",







            f"{float(mix_time):.4f}",







            f"{float(round_total_time):.4f}",















            now_str()







        ])























# ============================================================







# Model







# ============================================================







class FeatureIdentityEmbedding(layers.Layer):

    """Learned identity vector for each fixed IDS feature."""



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





def transformer_block(x):



    attention = layers.MultiHeadAttention(num_heads=NUM_HEADS, key_dim=KEY_DIM, dropout=TRANSFORMER_DROPOUT, name="private_multihead_attention")(x, x)



    attention = layers.Dropout(TRANSFORMER_DROPOUT, name="private_attention_dropout")(attention)



    x = layers.Add(name="private_attention_residual")([x, attention])



    x = layers.LayerNormalization(epsilon=1e-6, name="private_attention_norm")(x)



    ff = layers.Dense(FF_DIM, activation="gelu", name="private_transformer_ff1")(x)



    ff = layers.Dropout(TRANSFORMER_DROPOUT, name="private_transformer_ff_dropout")(ff)



    ff = layers.Dense(EMBED_DIM, activation=None, name="private_transformer_ff2")(ff)



    x = layers.Add(name="private_ff_residual")([x, ff])



    return layers.LayerNormalization(epsilon=1e-6, name="private_ff_norm")(x)











def build_transformer(input_shape, num_classes):



    inp = layers.Input(shape=input_shape, name="input")



    x = layers.Dense(EMBED_DIM, activation=None, name="private_feature_projection")(inp)



    # Same feature identity used in the Standalone Client 8 model.

    x = FeatureIdentityEmbedding(

        num_features=input_shape[0],

        embed_dim=EMBED_DIM,

        name="private_feature_identity",

    )(x)



    x = transformer_block(x)



    x = layers.GlobalAveragePooling1D(name="private_transformer_pool")(x)



    x = layers.Dense(32, activation="relu", name="private_transformer_dense")(x)



    x = layers.Dropout(0.25, name="private_transformer_dropout")(x)



    x = layers.Dense(PRIVATE_DIM, activation="relu", name="private_adapter")(x)



    x = layers.Dense(SHARED_DIM, activation="relu", name="shared_dense")(x)  # only federated layer



    out = layers.Dense(num_classes, activation=None, name="y_out")(x)



    model = models.Model(inp, out, name=f"PFTL_{CLIENT_ID}_Transformer")



    model.compile(optimizer=optimizers.Adam(learning_rate=LR, clipnorm=1.0), loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")])



    return model











# ============================================================



# Client



# ============================================================



class PTFLClientDesignB_StrictBarrier:







    def __init__(self):







        ensure_csv_headers()















        self.current_round = 0  # must follow server round







        self.gamma_global = float(GAMMA_GLOBAL_INIT)







        self.gamma_local  = 1.0 - self.gamma_global















        self.channel = grpc.insecure_channel(







            SERVER_ADDRESS,







            options=[







                ("grpc.max_send_message_length", MAX_GRPC_MSG),







                ("grpc.max_receive_message_length", MAX_GRPC_MSG),







            ],







        )







        self.stub = myproto_pb2_grpc.AggregatorStub(self.channel)















        self._load_data()







        self.model = build_transformer(self.input_shape, self.num_classes)















        print("\n==== Model Summary ====")







        self.model.summary()















        self.wait_for_aggregator_reachable()















        # Initial synchronization: align ONLY the round counter.







        # Do NOT install server global weights here.







        # Round 1 starts from this client's own local initialization.







        _w, r = self.pull_global_shared()







        self.current_round = int(r)















        print(







            f"[{CLIENT_ID}] Initial sync: "







            f"aligned server_round={r}; kept LOCAL initialization. "







            f"Round 1 starts with LOCAL training."







        )















    # -------------------------







    # gRPC helpers







    # -------------------------







    def wait_for_aggregator_reachable(self):







        t0 = time.perf_counter()







        print(f"[{CLIENT_ID}] Waiting for aggregator at {SERVER_ADDRESS} ...")







        while True:







            try:







                _w, r = self.pull_global_shared()







                print(f"[{CLIENT_ID}] Aggregator reachable (server_round={r}).")







                return







            except Exception as e:







                if time.perf_counter() - t0 > WAIT_FOR_SERVER_MAX_SEC:







                    raise RuntimeError(f"[{CLIENT_ID}] Aggregator not reachable after {WAIT_FOR_SERVER_MAX_SEC}s: {e}")







                time.sleep(WAIT_FOR_SERVER_SLEEP_SEC)















    def pull_global_shared(self):







        resp = self.stub.GetSharedWeights(







            myproto_pb2.EmptyRequest(),







            metadata=[("client_id", CLIENT_ID)]







        )







        w = safe_unpickle_weights(resp.weights)







        return w, int(resp.round)















    def send_shared_update(self, shared_weights, num_samples: int):







        payload = pickle.dumps(shared_weights)







        req = myproto_pb2.SharedUpdate(







            weights=payload,







            round=int(self.current_round),







            num_samples=int(num_samples)







        )







        t0 = time.perf_counter()







        ack = self.stub.SendSharedUpdate(req, metadata=[("client_id", CLIENT_ID)])







        rtt = time.perf_counter() - t0







        # your proto returns Ack{bool ok}







        ok = bool(getattr(ack, "ok", False))







        return ok, len(payload), rtt















    def send_update_retry_once(self, shared_weights, num_samples: int):







        ok, bytes_sent, rtt = self.send_shared_update(shared_weights, num_samples)







        if ok:







            return ok, bytes_sent, rtt















        # resync round and retry once







        _w, srv_round = self.pull_global_shared()







        if int(srv_round) != int(self.current_round):







            print(f"[{CLIENT_ID}] Resync after reject: {self.current_round} -> {srv_round}")







            self.current_round = int(srv_round)















        ok2, bytes_sent2, rtt2 = self.send_shared_update(shared_weights, num_samples)







        return ok2, bytes_sent2, rtt2















    def wait_for_server_round(self, target_round: int, timeout_sec: float):







        t0 = time.perf_counter()







        while True:







            w, r = self.pull_global_shared()







            if int(r) >= int(target_round):







                return w, int(r), (time.perf_counter() - t0)







            if (time.perf_counter() - t0) > timeout_sec:







                return w, int(r), (time.perf_counter() - t0)







            time.sleep(BARRIER_POLL_SEC)















    # -------------------------







    # Data







    # -------------------------







    def _load_data(self):







        df = pd.read_csv(CSV_PATH, low_memory=False)







        df.columns = df.columns.astype(str).str.replace("\ufeff", "", regex=False).str.strip()















        if LABEL_COL not in df.columns:







            raise ValueError(f"Label column '{LABEL_COL}' not found. Available columns:\n{list(df.columns)}")















        label_names = (







            df[LABEL_COL].astype(str)







              .str.replace("\ufeff", "", regex=False)







              .str.replace("�", "-", regex=False)







              .str.replace(r"\s+", " ", regex=True)







              .str.strip()







        )















        unknown = sorted(set(label_names.unique()) - set(CLASS_NAMES))







        if unknown:







            raise ValueError(f"Unexpected labels: {unknown}")















        missing = sorted(set(CLASS_NAMES) - set(label_names.unique()))







        if missing:







            raise ValueError(







                f"Aligned-label experiment requires all 10 classes in every client. Missing: {missing}"







            )















        y = label_names.map(CLASS_TO_ID).astype(np.int32).to_numpy()







        self.num_classes = len(CLASS_NAMES)















        excluded_columns = {







            LABEL_COL, "source_row_id", "Label", "binary_label",







            "local_label_id", "semantic_label", "original_label"







        }







        X_df = (







            df.drop(columns=[c for c in excluded_columns if c in df.columns], errors="ignore")







              .select_dtypes(include=[np.number])







              .copy()







        )







        X_df = X_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)







        X = X_df.values.astype(np.float32)















        # Keep class names available for the final classification report.







        self.le = type("AlignedLabelInfo", (), {"classes_": np.array(CLASS_NAMES, dtype=object)})()















        # 70/15/15 split







        X_train, X_test, y_train, y_test = train_test_split(







            X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y







        )







        X_train, X_val, y_train, y_val = train_test_split(







            X_train, y_train, test_size=VAL_SIZE_FROM_TRAIN, random_state=SEED, stratify=y_train







        )















        self.scaler = StandardScaler()







        X_train = self.scaler.fit_transform(X_train)







        X_val   = self.scaler.transform(X_val)







        X_test  = self.scaler.transform(X_test)















        X_train = X_train[..., np.newaxis]







        X_val   = X_val[..., np.newaxis]







        X_test  = X_test[..., np.newaxis]















        self.X_train, self.X_val, self.X_test = X_train, X_val, X_test







        self.y_train, self.y_val, self.y_test = y_train, y_val, y_test







        self.input_shape = (X_train.shape[1], 1)















        classes_idx = np.unique(self.y_train)







        cw = compute_class_weight(class_weight="balanced", classes=classes_idx, y=self.y_train)







        self.class_weight = {int(i): float(w) for i, w in zip(classes_idx, cw)}















        print("\n=== PTFL Client Readiness Summary ===")







        print(f"Client : {CLIENT_ID}")







        print(f"CSV    : {CSV_PATH}")







        print(f"Samples: {X.shape[0]}")







        print(f"Features: {X.shape[1]}")







        print(f"Classes : {self.num_classes}")







        print("Splits:", len(self.X_train), len(self.X_val), len(self.X_test))















    # -------------------------







    # Shared layer helpers







    # -------------------------







    def get_shared(self):







        return self.model.get_layer("shared_dense").get_weights()















    def set_shared(self, w):







        if not is_valid_shared(w):







            return







        if any(np.isnan(x).any() for x in w):







            return







        self.model.get_layer("shared_dense").set_weights(list(w))















    def blend(self, local_w, global_w):







        gl = float(self.gamma_local)







        gg = float(self.gamma_global)







        return [gl * l + gg * g for l, g in zip(local_w, global_w)]















    # -------------------------







    # Train







    # -------------------------







    def train_one_epoch(self):







        hist = self.model.fit(







            self.X_train, self.y_train,







            validation_data=(self.X_val, self.y_val),







            epochs=EPOCHS_PER_ROUND,







            batch_size=BATCH_SIZE,







            class_weight=self.class_weight,







            verbose=1







        )







        train_loss = float(hist.history["loss"][0])







        val_loss   = float(hist.history["val_loss"][0])







        train_acc  = float(hist.history.get("accuracy", [np.nan])[0])







        val_acc    = float(hist.history.get("val_accuracy", [np.nan])[0])







        return train_loss, train_acc, val_loss, val_acc















    # -------------------------







    # Main loop (STRICT BARRIER)







    # -------------------------







    def run(self):







        pftl_start = time.perf_counter()



        total_local_training_time = 0.0



        total_round_time = 0.0



        total_bytes_sent = 0







        for local_iter in range(NUM_ROUNDS):







            round_id = local_iter + 1







            round_start = time.perf_counter()















            # Align only the round counter before training.







            # IMPORTANT: do NOT overwrite the client's accepted personalized







            # shared layer with the server weights here. The client trains from







            # its own accepted state, then evaluates the new global candidate







            # after local training through the safety gate.







            _w_srv, srv_round = self.pull_global_shared()







            if int(srv_round) != int(self.current_round):







                print(f"[{CLIENT_ID}] Align current_round {self.current_round} -> {srv_round}")







                self.current_round = int(srv_round)















            print(f"\n[{CLIENT_ID}] ===== Round {round_id}/{NUM_ROUNDS} (server_round={self.current_round}) =====")















            # local train







            t0 = time.perf_counter()







            train_loss, train_acc, val_loss, val_acc = self.train_one_epoch()







            local_train_time = time.perf_counter() - t0



            total_local_training_time += local_train_time















            local_w = self.get_shared()















            # eval local (VAL)







            local_acc, local_mp, local_mr, local_mf1, local_wp, local_wr, local_wf1 = eval_all_metrics(







                self.model, self.X_val, self.y_val, self.num_classes







            )















            # pull global and mix (if no global -> fallback local)







            t1 = time.perf_counter()







            global_w, _ = self.pull_global_shared()







            if not is_valid_shared(global_w):







                global_w = local_w















            mixed_w = self.blend(local_w, global_w)







            self.set_shared(mixed_w)







            mix_time = time.perf_counter() - t1















            # eval mixed (VAL)







            mixed_acc, mixed_mp, mixed_mr, mixed_mf1, mixed_wp, mixed_wr, mixed_wf1 = eval_all_metrics(







                self.model, self.X_val, self.y_val, self.num_classes







            )















            # Unified safety gate + bidirectional adaptive gamma (macro-F1).







            # The mixed candidate above uses the current gamma. The updated gamma







            # produced here is used in the NEXT round.







            (







                self.gamma_local,







                self.gamma_global,







                delta_f1,







                gate_margin,







                switch_on,







            ) = apply_unified_safety_adaptation(







                self.gamma_global,







                local_mf1,







                mixed_mf1,







            )















            if switch_on:







                sent_type = "mixed"







                weights_to_send = mixed_w







            else:







                # Safety rollback: keep the locally trained personalized state.







                self.set_shared(local_w)







                sent_type = "local"







                weights_to_send = local_w















            print(







                f"[{CLIENT_ID}] MacroF1 Local={local_mf1:.6f} | Mixed={mixed_mf1:.6f} | "







                f"Switch={'ON' if switch_on else 'OFF'} (eps={EPS}) | "







                f"Send={sent_type} | gamma_global={self.gamma_global:.3f} (Δ={delta_f1:+.6f})"







            )















            # curve csv (macro-f1 only)







            with open(CURVE_CSV, "a", newline="") as f:







                csv.writer(f).writerow([







                    int(SEED),







                    int(round_id),







                    f"{local_mf1:.16f}",







                    f"{mixed_mf1:.16f}",







                    int(switch_on),







                    f"{self.gamma_global:.16f}",







                ])















            # send update (retry once if rejected)







            send_t0 = time.perf_counter()







            ok, bytes_sent, rtt = self.send_update_retry_once(weights_to_send, self.X_train.shape[0])







            total_bytes_sent += int(bytes_sent)







            if not ok:







                print(f"[{CLIENT_ID}] SendSharedUpdate rejected (ok=False) even after retry. Will resync next loop.")















            # STRICT BARRIER: wait until server advances to current_round + 1







            target_round = int(self.current_round) + 1







            w_new, new_round, waited = self.wait_for_server_round(target_round, timeout_sec=BARRIER_TIMEOUT_SEC)















            barrier_wait = waited







            if int(new_round) >= target_round:







                self.current_round = int(new_round)







                # Keep the client's accepted personalized shared layer.







                # The fresh server aggregate is evaluated as a candidate in the







                # next round instead of being installed unconditionally here.







                print(f"[{CLIENT_ID}] Barrier passed -> server_round={self.current_round} (waited {barrier_wait:.1f}s)")







            else:







                print(f"[{CLIENT_ID}] Barrier TIMEOUT: server_round={new_round}, expected>={target_round}")















            # comm log







            with open(COMM_LOG, "a", newline="") as f:







                csv.writer(f).writerow([







                    int(SEED),







                    int(round_id),







                    int(bytes_sent),







                    f"{float(rtt):.3f}",







                    f"{float(barrier_wait):.3f}",







                    now_str()







                ])















            # metrics log (two rows)







            round_total_time = time.perf_counter() - round_start



            total_round_time += round_total_time















            log_stage_row(







                SEED, round_id, "LOCAL",







                train_loss, train_acc, val_loss, val_acc,







                local_acc, local_mp, local_mr, local_mf1, local_wp, local_wr, local_wf1,







                switch_on, EPS,







                self.gamma_local, self.gamma_global, delta_f1,







                sent_type,







                local_train_time, mix_time, round_total_time,







            )







            log_stage_row(







                SEED, round_id, "GLOBAL",







                train_loss, train_acc, val_loss, val_acc,







                mixed_acc, mixed_mp, mixed_mr, mixed_mf1, mixed_wp, mixed_wr, mixed_wf1,







                switch_on, EPS,







                self.gamma_local, self.gamma_global, delta_f1,







                sent_type,







                local_train_time, mix_time, round_total_time,







            )















        # End-to-end PFTL time excludes final test evaluation.



        total_pftl_time_sec = time.perf_counter() - pftl_start







        # FINAL TEST







        print(f"\n[{CLIENT_ID}] ===== FINAL TEST EVALUATION =====")







        y_pred = predict_labels(self.model, self.X_test, self.num_classes)















        acc = float(accuracy_score(self.y_test, y_pred))







        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(







            self.y_test, y_pred, average="macro", zero_division=0







        )







        w_p, w_r, w_f1, _ = precision_recall_fscore_support(







            self.y_test, y_pred, average="weighted", zero_division=0







        )















        save_final_test_result(



            SEED, acc, macro_p, macro_r, macro_f1, w_p, w_r, w_f1,



            total_pftl_time_sec=total_pftl_time_sec, total_local_training_time_sec=total_local_training_time,



            total_round_time_sec=total_round_time, total_bytes_sent=total_bytes_sent,



            samples_train=len(self.y_train), samples_val=len(self.y_val), samples_test=len(self.y_test),



            input_features=self.X_train.shape[1], total_parameters=self.model.count_params(),



        )















        print("\n===== PFTL FINAL TEST RESULTS =====")







        print(f"Accuracy        : {acc:.6f}")







        print(f"Macro-Precision : {macro_p:.6f}")







        print(f"Macro-Recall    : {macro_r:.6f}")







        print(f"Macro-F1        : {macro_f1:.6f}")















        print("\n===== WEIGHTED (support-weighted) METRICS =====")







        print(f"Weighted-Precision : {w_p:.6f}")







        print(f"Weighted-Recall    : {w_r:.6f}")







        print(f"Weighted-F1        : {w_f1:.6f}")















        print("\n==== Classification Report ====")







        print(classification_report(self.y_test, y_pred, target_names=self.le.classes_, zero_division=0))















        print("\n==== Confusion Matrix ====")







        print(confusion_matrix(self.y_test, y_pred))















        print("\n===== SAVED (CSV ONLY) =====")







        print("Curve CSV  :", CURVE_CSV)







        print("Metrics CSV:", METRICS_LOG)







        print("Comm CSV   :", COMM_LOG)







        print("Final Test CSV:", FINAL_TEST_CSV)























if __name__ == "__main__":







    PTFLClientDesignB_StrictBarrier().run()
