import os
import tensorflow as tf
from tensorflow.keras import layers,models,optimizers
import fixed_protocol as fp
CLIENT_ID='client8'
CSV_PATH=fp.dataset_path(CLIENT_ID)
CLASS_NAMES=fp.CLASSES
LR = 0.001

PRIVATE_DIM = 8

SHARED_DIM = 8

EMBED_DIM = 32

NUM_HEADS = 4

KEY_DIM = 8

FF_DIM = 64

TRANSFORMER_DROPOUT = 0.1

class FeatureIdentityEmbedding(layers.Layer):
    """
    Trainable feature-identity embeddings.

    Each feature position has its own learned
    embedding, as in the original Client 8.
    """

    def __init__(self, num_features, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_features = int(num_features)
        self.embed_dim = int(embed_dim)

    def build(self, input_shape):
        self.feature_embeddings = self.add_weight(name='feature_embeddings', shape=(1, self.num_features, self.embed_dim), initializer='glorot_uniform', trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        return inputs + self.feature_embeddings

    def get_config(self):
        config = super().get_config()
        config.update({'num_features': self.num_features, 'embed_dim': self.embed_dim})
        return config

def transformer_block(x):
    attention = layers.MultiHeadAttention(num_heads=NUM_HEADS, key_dim=KEY_DIM, dropout=TRANSFORMER_DROPOUT, name='private_multihead_attention')(x, x)
    attention = layers.Dropout(TRANSFORMER_DROPOUT, name='private_attention_dropout')(attention)
    x = layers.Add(name='private_attention_residual')([x, attention])
    x = layers.LayerNormalization(epsilon=1e-06, name='private_attention_norm')(x)
    ff = layers.Dense(FF_DIM, activation='gelu', name='private_transformer_ff1')(x)
    ff = layers.Dropout(TRANSFORMER_DROPOUT, name='private_transformer_ff_dropout')(ff)
    ff = layers.Dense(EMBED_DIM, activation=None, name='private_transformer_ff2')(ff)
    x = layers.Add(name='private_ff_residual')([x, ff])
    return layers.LayerNormalization(epsilon=1e-06, name='private_ff_norm')(x)

def build_transformer(input_shape, num_classes):
    inp = layers.Input(shape=input_shape, name='input')
    x = layers.Dense(EMBED_DIM, activation=None, name='private_feature_projection')(inp)
    x = FeatureIdentityEmbedding(num_features=input_shape[0], embed_dim=EMBED_DIM, name='private_feature_identity')(x)
    x = transformer_block(x)
    x = layers.GlobalAveragePooling1D(name='private_transformer_pool')(x)
    x = layers.Dense(32, activation='relu', name='private_transformer_dense')(x)
    x = layers.Dropout(0.25, name='private_transformer_dropout')(x)
    x = layers.Dense(PRIVATE_DIM, activation='relu', name='private_adapter')(x)
    x = layers.Dense(SHARED_DIM, activation='relu', name='shared_dense')(x)
    out = layers.Dense(num_classes, activation=None, name='y_out')(x)
    model = models.Model(inp, out, name='PFTL_client8_Transformer')
    model.compile(optimizer=optimizers.Adam(learning_rate=LR, clipnorm=1.0), loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy')])
    return model
