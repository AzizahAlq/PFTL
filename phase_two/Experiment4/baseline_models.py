import tensorflow as tf
PRIVATE_ADAPTER_DIM=8
INTERFACE_DIM=8
NUM_CLASSES=11
LEARNING_RATE=.001
D_MODEL=32
NUM_HEADS=4
KEY_DIM=8
FF_DIM=64
TRANSFORMER_DROPOUT=.10


def build_client1(
    input_features,
):

    # No global session reset.

    inputs = tf.keras.Input(
        shape=(input_features,),
        name="input",
    )

    # --------------------------------------------------------
    # Private feature extractor
    # --------------------------------------------------------

    x = tf.keras.layers.Dense(
        64,
        activation="relu",
        name="private_dense_64",
    )(inputs)

    x = tf.keras.layers.BatchNormalization(
        name="private_bn",
    )(x)

    x = tf.keras.layers.Dropout(
        0.25,
        name="private_dropout",
    )(x)

    x = tf.keras.layers.Dense(
        32,
        activation="relu",
        name="private_dense_32",
    )(x)

    # --------------------------------------------------------
    # Private adapter
    # --------------------------------------------------------

    x = tf.keras.layers.Dense(
        PRIVATE_ADAPTER_DIM,
        activation="relu",
        name="private_adapter",
    )(x)

    # --------------------------------------------------------
    # ONLY federated layer
    # --------------------------------------------------------

    x = tf.keras.layers.Dense(
        INTERFACE_DIM,
        activation="relu",
        name="shared_dense",
    )(x)

    # --------------------------------------------------------
    # Private classifier
    # IMPORTANT: logits
    # --------------------------------------------------------

    outputs = tf.keras.layers.Dense(
        NUM_CLASSES,
        activation=None,
        name="clf",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="pftl_client1_mlp",
    )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE,
        clipnorm=1.0,
    )

    loss_fn = (
        tf.keras.losses
        .SparseCategoricalCrossentropy(
            from_logits=True
        )
    )

    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=[
            tf.keras.metrics
            .SparseCategoricalAccuracy(
                name="accuracy"
            )
        ],
    )

    return model


def build_client2(
    input_features,
):

    # No global session reset.

    inputs = tf.keras.Input(
        shape=(input_features, 1),
        name="input",
    )

    # --------------------------------------------------------
    # Private CNN feature extractor
    # --------------------------------------------------------

    x = tf.keras.layers.Conv1D(
        filters=32,
        kernel_size=3,
        padding="same",
        activation="relu",
        name="private_conv1",
    )(inputs)

    x = tf.keras.layers.BatchNormalization(
        name="private_bn1",
    )(x)

    x = tf.keras.layers.MaxPooling1D(
        pool_size=2,
        name="private_maxpool",
    )(x)

    x = tf.keras.layers.Dropout(
        0.25,
        name="private_dropout",
    )(x)

    x = tf.keras.layers.Conv1D(
        filters=64,
        kernel_size=3,
        padding="same",
        activation="relu",
        name="private_conv2",
    )(x)

    x = tf.keras.layers.BatchNormalization(
        name="private_bn2",
    )(x)

    x = tf.keras.layers.GlobalAveragePooling1D(
        name="private_gap",
    )(x)

    # --------------------------------------------------------
    # Private adapter
    # --------------------------------------------------------

    x = tf.keras.layers.Dense(
        PRIVATE_ADAPTER_DIM,
        activation="relu",
        name="private_adapter",
    )(x)

    # --------------------------------------------------------
    # Federated interface
    #
    # Standalone:
    #     local_interface
    #
    # PFTL:
    #     shared_dense
    #
    # ONLY this layer is exchanged.
    # --------------------------------------------------------

    x = tf.keras.layers.Dense(
        INTERFACE_DIM,
        activation="relu",
        name="shared_dense",
    )(x)

    # --------------------------------------------------------
    # Private classifier
    # --------------------------------------------------------

    outputs = tf.keras.layers.Dense(
        NUM_CLASSES,
        activation=None,
        name="clf",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="pftl_client2_cnn",
    )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE,
        clipnorm=1.0,
    )

    loss_fn = (
        tf.keras.losses
        .SparseCategoricalCrossentropy(
            from_logits=True
        )
    )

    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=[
            tf.keras.metrics
            .SparseCategoricalAccuracy(
                name="accuracy"
            )
        ],
    )

    return model


def build_client3(
    input_features,
):

    # No global session reset.

    inputs = tf.keras.Input(
        shape=(input_features, 1),
        name="input",
    )

    # --------------------------------------------------------
    # Private LSTM feature extractor
    # --------------------------------------------------------

    x = tf.keras.layers.LSTM(
        64,
        return_sequences=False,
        name="private_lstm",
    )(inputs)

    x = tf.keras.layers.BatchNormalization(
        name="private_bn",
    )(x)

    x = tf.keras.layers.Dropout(
        0.25,
        name="private_dropout",
    )(x)

    x = tf.keras.layers.Dense(
        32,
        activation="relu",
        name="private_dense_32",
    )(x)

    # --------------------------------------------------------
    # Private adapter
    # --------------------------------------------------------

    x = tf.keras.layers.Dense(
        PRIVATE_ADAPTER_DIM,
        activation="relu",
        name="private_adapter",
    )(x)

    # --------------------------------------------------------
    # Federated interface
    #
    # Standalone:
    #     local_interface
    #
    # PFTL:
    #     shared_dense
    #
    # ONLY this layer is exchanged.
    # --------------------------------------------------------

    x = tf.keras.layers.Dense(
        INTERFACE_DIM,
        activation="relu",
        name="shared_dense",
    )(x)

    # --------------------------------------------------------
    # Private classifier
    # --------------------------------------------------------

    outputs = tf.keras.layers.Dense(
        NUM_CLASSES,
        activation=None,
        name="clf",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="pftl_client3_lstm",
    )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE,
        clipnorm=1.0,
    )

    loss_fn = (
        tf.keras.losses
        .SparseCategoricalCrossentropy(
            from_logits=True
        )
    )

    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=[
            tf.keras.metrics
            .SparseCategoricalAccuracy(
                name="accuracy"
            )
        ],
    )

    return model


@tf.keras.utils.register_keras_serializable(
    package="PFTL"
)
class FeatureIdentityEmbedding(
    tf.keras.layers.Layer
):

    def __init__(
        self,
        num_features,
        embedding_dim,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.num_features = int(
            num_features
        )

        self.embedding_dim = int(
            embedding_dim
        )

        self.embedding = (
            tf.keras.layers.Embedding(
                input_dim=self.num_features,
                output_dim=self.embedding_dim,
                name="feature_id_embedding_table",
            )
        )

    def call(
        self,
        inputs,
    ):

        feature_ids = tf.range(
            start=0,
            limit=self.num_features,
            delta=1,
        )

        feature_embeddings = (
            self.embedding(
                feature_ids
            )
        )

        feature_embeddings = (
            tf.expand_dims(
                feature_embeddings,
                axis=0,
            )
        )

        return (
            inputs
            + feature_embeddings
        )

    def get_config(
        self,
    ):

        config = (
            super()
            .get_config()
        )

        config.update(
            {
                "num_features":
                    self.num_features,

                "embedding_dim":
                    self.embedding_dim,
            }
        )

        return config


def build_client4(
    input_features,
):

    # No global session reset.

    inputs = tf.keras.Input(
        shape=(
            input_features,
            1,
        ),
        name="input",
    )

    # --------------------------------------------------------
    # Scalar feature -> D_MODEL token representation
    # --------------------------------------------------------

    x = tf.keras.layers.Dense(
        D_MODEL,
        activation=None,
        name="feature_projection",
    )(inputs)

    # --------------------------------------------------------
    # Feature identity embedding
    # --------------------------------------------------------

    x = FeatureIdentityEmbedding(
        num_features=input_features,
        embedding_dim=D_MODEL,
        name="feature_identity_embedding",
    )(x)

    # ========================================================
    # Transformer block
    # ========================================================

    # --------------------------------------------------------
    # Multi-head self-attention
    # --------------------------------------------------------

    attention_output = (
        tf.keras.layers.MultiHeadAttention(
            num_heads=NUM_HEADS,
            key_dim=KEY_DIM,
            dropout=TRANSFORMER_DROPOUT,
            name="private_mha",
        )(
            query=x,
            value=x,
            key=x,
        )
    )

    attention_output = (
        tf.keras.layers.Dropout(
            TRANSFORMER_DROPOUT,
            name="private_attention_dropout",
        )(attention_output)
    )

    # --------------------------------------------------------
    # Residual + normalization
    # --------------------------------------------------------

    x = tf.keras.layers.Add(
        name="private_attention_residual",
    )([
        x,
        attention_output,
    ])

    x = tf.keras.layers.LayerNormalization(
        epsilon=1e-6,
        name="private_attention_norm",
    )(x)

    # --------------------------------------------------------
    # Feed-forward network
    # --------------------------------------------------------

    ffn = tf.keras.layers.Dense(
        FF_DIM,
        activation="relu",
        name="private_ffn_1",
    )(x)

    ffn = tf.keras.layers.Dense(
        D_MODEL,
        activation=None,
        name="private_ffn_2",
    )(ffn)

    ffn = tf.keras.layers.Dropout(
        TRANSFORMER_DROPOUT,
        name="private_ffn_dropout",
    )(ffn)

    # --------------------------------------------------------
    # Residual + normalization
    # --------------------------------------------------------

    x = tf.keras.layers.Add(
        name="private_ffn_residual",
    )([
        x,
        ffn,
    ])

    x = tf.keras.layers.LayerNormalization(
        epsilon=1e-6,
        name="private_ffn_norm",
    )(x)

    # ========================================================
    # Pool feature tokens
    # ========================================================

    x = (
        tf.keras.layers
        .GlobalAveragePooling1D(
            name="private_gap",
        )(x)
    )

    # ========================================================
    # Private dense representation
    # ========================================================

    x = tf.keras.layers.Dense(
        32,
        activation="relu",
        name="private_dense_32",
    )(x)

    x = tf.keras.layers.Dropout(
        0.25,
        name="private_dropout",
    )(x)

    # ========================================================
    # Private adapter
    # ========================================================

    x = tf.keras.layers.Dense(
        PRIVATE_ADAPTER_DIM,
        activation="relu",
        name="private_adapter",
    )(x)

    # ========================================================
    # PFTL shared interface
    #
    # Standalone:
    #     local_interface Dense(8)
    #
    # PFTL:
    #     shared_dense Dense(8)
    #
    # ONLY THIS LAYER IS EXCHANGED.
    # ========================================================

    x = tf.keras.layers.Dense(
        INTERFACE_DIM,
        activation="relu",
        name="shared_dense",
    )(x)

    # ========================================================
    # Private classifier - LOGITS
    # ========================================================

    outputs = tf.keras.layers.Dense(
        NUM_CLASSES,
        activation=None,
        name="clf",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="pftl_client4_transformer",
    )

    optimizer = (
        tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE,
            clipnorm=1.0,
        )
    )

    loss_fn = (
        tf.keras.losses
        .SparseCategoricalCrossentropy(
            from_logits=True
        )
    )

    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=[
            tf.keras.metrics
            .SparseCategoricalAccuracy(
                name="accuracy"
            )
        ],
    )

    return model


def build_client5(
    input_features,
):

    # No global session reset.

    inputs = tf.keras.Input(
        shape=(
            input_features,
        ),
        name="input",
    )

    # --------------------------------------------------------
    # Private feature extractor
    # --------------------------------------------------------

    x = tf.keras.layers.Dense(
        64,
        activation="relu",
        name="private_dense_64",
    )(inputs)

    x = tf.keras.layers.BatchNormalization(
        name="private_bn",
    )(x)

    x = tf.keras.layers.Dropout(
        0.25,
        name="private_dropout",
    )(x)

    x = tf.keras.layers.Dense(
        32,
        activation="relu",
        name="private_dense_32",
    )(x)

    # --------------------------------------------------------
    # Private adapter
    # --------------------------------------------------------

    x = tf.keras.layers.Dense(
        PRIVATE_ADAPTER_DIM,
        activation="relu",
        name="private_adapter",
    )(x)

    # --------------------------------------------------------
    # PFTL shared interface
    #
    # Standalone counterpart:
    #   local_interface Dense(8)
    #
    # PFTL:
    #   shared_dense Dense(8)
    #
    # ONLY THIS LAYER IS EXCHANGED.
    # --------------------------------------------------------

    x = tf.keras.layers.Dense(
        INTERFACE_DIM,
        activation="relu",
        name="shared_dense",
    )(x)

    # --------------------------------------------------------
    # Private classifier
    # --------------------------------------------------------

    outputs = tf.keras.layers.Dense(
        NUM_CLASSES,
        activation=None,
        name="clf",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="pftl_client5_mlp",
    )

    optimizer = (
        tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE,
            clipnorm=1.0,
        )
    )

    loss_fn = (
        tf.keras.losses
        .SparseCategoricalCrossentropy(
            from_logits=True
        )
    )

    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=[
            tf.keras.metrics
            .SparseCategoricalAccuracy(
                name="accuracy"
            )
        ],
    )

    return model

