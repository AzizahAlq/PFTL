import os
import tensorflow as tf
from tensorflow.keras import layers,models,optimizers
import fixed_protocol as fp
CLIENT_ID='client5'
CSV_PATH=fp.dataset_path(CLIENT_ID)
CLASS_NAMES=fp.CLASSES
LR = float(os.environ.get('LR', '0.001'))

PRIVATE_DIM = 8

SHARED_DIM = 8

def build_mlp(input_shape, num_classes):
    inp = layers.Input(shape=input_shape, name='input')
    x = layers.Dense(64, activation='relu', name='private_mlp_dense1')(inp)
    x = layers.BatchNormalization(name='private_mlp_bn1')(x)
    x = layers.Dropout(0.25, name='private_mlp_dropout1')(x)
    x = layers.Dense(32, activation='relu', name='private_mlp_dense2')(x)
    x = layers.Dense(PRIVATE_DIM, activation='relu', name='private_adapter')(x)
    x = layers.Dense(SHARED_DIM, activation='relu', name='shared_dense')(x)
    out = layers.Dense(num_classes, activation=None, name='y_out')(x)
    model = models.Model(inp, out, name=f'PFTL_{CLIENT_ID}_MLP')
    model.compile(optimizer=optimizers.Adam(learning_rate=LR, clipnorm=1.0), loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy')])
    return model
