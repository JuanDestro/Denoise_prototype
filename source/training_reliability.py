import numpy as np
from tensorflow import keras
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from tensorflow.keras.layers import Input, Dense, ELU, Concatenate, Dropout, LeakyReLU,add, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import LearningRateScheduler
import numpy as np
from tensorflow import keras
from pathlib import Path
import tensorflow as tf
from pickle import dump
import os
import yaml


with open('params.yaml') as config_f:
    config = yaml.load(config_f, Loader=yaml.FullLoader)

m = config['training']['m']
j = config['training']['j']
EPOCHS = config['training_p']['EPOCHS']
BATCH_SIZE = config['training_p']['BATCH_SIZE']
OUTPUTFOLDER = config['output_folder']
MARKERS = config['training_p']['input_markers']
P_TOTAL = config['training_p']['input_p']
VERSION = config['version']
CHARACTERS = config['training']['input_characters']
MODELS_FOLDER = config['models_folder_p']
CHECKPOINT_FOLDER = config['checkpoint_folder_p']
RESTORE = config['training_p']['restore']

class Schedule:
    """
    The schedule of the training processing.
    """

    def __init__(self, nb_epochs, initial_lr):
        self.epochs = nb_epochs
        self.initial_lr = initial_lr

    def __call__(self, epoch_idx):
        if epoch_idx < self.epochs * 0.1:
            return self.initial_lr * (0.8 ** 1)
        elif epoch_idx < self.epochs * 0.2:
            return self.initial_lr * (0.8 ** 2)
        elif epoch_idx < self.epochs * 0.3:
            return self.initial_lr * (0.8 ** 3)
        elif epoch_idx < self.epochs * 0.4:
            return self.initial_lr * (0.8 ** 4)
        elif epoch_idx < self.epochs * 0.5:
            return self.initial_lr * (0.8 ** 5)
        elif epoch_idx < self.epochs * 0.6:
            return self.initial_lr * (0.8 ** 6)
        return self.initial_lr * (0.8 ** 7)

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

Z = np.load(Path.cwd()/OUTPUTFOLDER/VERSION/MARKERS, allow_pickle=True)['var_name']
P = np.load(Path.cwd()/OUTPUTFOLDER/VERSION/P_TOTAL, allow_pickle=True)['var_name']

Z = np.vstack(Z)
Z = Z[:,:,:-1]
P = np.vstack(P)

print(Z.shape)
print(P.shape)

scaler = MinMaxScaler()
z_norm = scaler.fit_transform(Z.reshape(-1, Z.shape[-1])).reshape(Z.shape)


gama_para = 0.001
gama_choose = True
joints_nums = m
nb_epochs = EPOCHS
lr = 0.00001





def _residual_block(inputs, feature_dim):
    x_0 = tf.keras.layers.BatchNormalization()(inputs)
    x_0 = LeakyReLU(alpha=0.5)(x_0)
    if gama_choose == True:
        x = Dense(feature_dim, kernel_initializer='he_normal',
                  activity_regularizer=tf.keras.regularizers.l2(gama_para))(x_0)
    else:
        x = Dense(feature_dim, kernel_initializer='he_normal')(x_0)
    m = tf.keras.layers.Add()([x, x_0])
    return m

inputs = Input(shape=(60,3))
features = Flatten()(inputs)
if gama_choose == True:
    x = Dense(2048,kernel_initializer='he_normal',activation=LeakyReLU(0.5))(features)
    x = Dense(2048,kernel_initializer='he_normal',activity_regularizer = tf.keras.regularizers.l2(gama_para))(features)
else:
    x = Dense(2048,kernel_initializer='he_normal')(features)
x = _residual_block(x,2048)
x = _residual_block(x,2048)
x = _residual_block(x,2048)
x = _residual_block(x,2048)
x = _residual_block(x,2048)
x_o = LeakyReLU(alpha=0.5)(x)
if gama_choose == True:
    x_o = Dense(joints_nums*3*4,kernel_initializer='he_normal',activity_regularizer = tf.keras.regularizers.l2(gama_para))(x_o)
else:
    x_o = Dense(joints_nums*3*4,kernel_initializer='he_normal')(x_o)
x_o = Dense(joints_nums*3, activation='relu',kernel_initializer='he_normal')(x_o)
x_o = Dense(6, activation='sigmoid',kernel_initializer='he_normal')(x_o)
#x_o = tf.keras.layers.Reshape((joints_nums, 3, 4), input_shape = (joints_nums * 3 * 4,), name = 'x_output')(x_o)

HUBER_DELTA = 200

model = Model(inputs=inputs, outputs= x_o)
opt = tf.keras.optimizers.Adam(lr=lr)

model_path_p = Path.cwd()/MODELS_FOLDER/VERSION/'model_p.h5'

callbacks = [
        LearningRateScheduler(schedule=Schedule(nb_epochs, lr)),
        CustomModelCheckpoint(model, model_path_p)
    ]

if RESTORE:
    model.load_weights(model_path_p)

model.compile(optimizer=opt,
              loss='binary_crossentropy',
              metrics=[keras.metrics.MeanSquaredError()])

model.fit(z_norm, P, epochs=EPOCHS,validation_split=0.01, batch_size=BATCH_SIZE, callbacks=callbacks,shuffle=True)

model.save(Path.cwd()/MODELS_FOLDER/VERSION)
#prediction = model.predict(z_norm)

#np.savez_compressed(Path.cwd()/OUTPUTFOLDER/VERSION/'p_predicted.npz', var_name=prediction)

