import tensorflow as tf
import numpy as np
from tensorflow.keras.layers import Dense, LeakyReLU

def _residual_block(inputs, feature_dim):
    x_0 = tf.keras.layers.BatchNormalization()(inputs)
    x_0 = LeakyReLU(alpha=0.5)(x_0)
    x = Dense(feature_dim)(x_0)
    m = tf.keras.layers.Add()([x, x_0])
    return m


class Schedule:
    """
    The schedule of the training processing.
    """

    def __init__(self, nb_epochs, initial_lr):
        self.epochs = nb_epochs
        self.initial_lr = initial_lr

    def __call__(self, epoch_idx):
        if epoch_idx < self.epochs * 0.5:
            return self.initial_lr * 0.4
        elif epoch_idx < self.epochs * 0.9:
            return self.initial_lr * 0.1
        return self.initial_lr


class CustomModelCheckpoint(tf.keras.callbacks.Callback):
    """
    The schedule of saving model.
    """

    def __init__(self, model, path):
        super().__init__()

        self.model = model
        self.path = path

        self.best_loss = np.inf

    def on_epoch_end(self, epoch, logs=None):
        loss = logs['val_loss']

        if loss < self.best_loss:
            print("\nValidation loss decreased from {} to {}, saving model".format(self.best_loss, loss))
            self.model.save(self.path)
            self.best_loss = loss
