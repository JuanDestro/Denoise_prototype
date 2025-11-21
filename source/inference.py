import tensorflow as tf
from pickle import load
import os
from pathlib import Path
import numpy as np
import yaml
import sys
from custom_scaler import StandardScaler
import keras

########################################################################################################################
################ Parameters ###########################################################################################
########################################################################################################################

config = yaml.safe_load(open('pipelines/inference/config.yaml'))
params = yaml.safe_load(open('params.yaml'))

# network parameters
m = params['training']['m']
j = params['training']['j']

# folders
VERSION = params['version']
OUTPUTFOLDER = params['general']['output_folder']
SUBDIRECTORY = sys.argv[4]
MODELS_FOLDER = params['general']['models_folder']
SCALERS_FOLDER = params['general']['scaler_folder']
INFERENCE_DIRECTORY = config['inference']['folder']

# inputs
MARKERS = sys.argv[1]
Z_HAT = sys.argv[2]
CHARACTERS = sys.argv[3]

# outputs
INFERENCED = config['inference']['output']

if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY)
if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / INFERENCE_DIRECTORY):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / INFERENCE_DIRECTORY)

characters = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / CHARACTERS, allow_pickle=True)['var_name']
z_hat_total = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / Z_HAT, allow_pickle=True)['var_name']
markers = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / MARKERS, allow_pickle=True)['var_name']

########################################################################################################################
################## Model Functions #############################################################################################
########################################################################################################################
# Defines the resnet block
def resnet_block(x):
    r = Dense(2048, activation='relu')(x)
    d = Dense(2048, activation='relu', activity_regularizer=keras.regularizers.l2(l2=2.5e-2))(r)
    return add([r, d])

# Defines custom loss that separates y from inverse matrices and calculates the loss
def custom_mse(y_true, y_pred):
    # Separates y from inverse matrices
    y_true = tf.slice(y_true, [0,0], [-1,m*3])
    # Calculates the loss
    return tf.keras.losses.MeanSquaredError()(y_true, y_pred)
#K.mean(K.square(y_true - y_pred), axis=-1)


# Custom metric. Calculates MAE after inverse scalation
def mae_inv_scaled(y_true, y_pred):
    # Separates y from inverse matrices
    y_true, offset_matrix_y, scale_matrix_y = tf.split(y_true, 3, axis=1)
    # Inverse scale y_pred and y_true 
    y_pred = tf.multiply(y_pred, scale_matrix_y)
    #y_pred = tf.add(y_pred, offset_matrix_y)
    y_true = tf.multiply(y_true, scale_matrix_y)
    #y_true = tf.add(y_true, offset_matrix_y)

    # Calculates RMSE
    return (K.mean(K.abs(y_pred - y_true), axis=-1))

# Custom metric. Calculates MSE after inverse scalation
def mse_inv_scaled(y_true, y_pred):
    #print('\nY_PRED __________ \n')
    #print(K.min(y_pred),K.max(y_pred))
    # Separates y from inverse matrices
    y_true, offset_matrix_y, scale_matrix_y = tf.split(y_true, 3, axis=1)
    #print('\nY_TRUE __________ \n')
    #print(K.min(y_true),K.max(y_true))
    # Inverse scale y_pred and y_true 
    y_pred = tf.multiply(y_pred, scale_matrix_y)
    y_pred = tf.add(y_pred, offset_matrix_y)
    y_true = tf.multiply(y_true, scale_matrix_y)
    y_true = tf.add(y_true, offset_matrix_y)

    #print('\nY_PRED __________ \n')
    #print(K.min(y_pred),K.max(y_pred))
    #print('\nY_TRUE __________ \n')
    #print(K.min(y_true),K.max(y_true))
    # Calculates RMSE
    return K.sqrt(K.mean(K.square(y_pred - y_true), axis=-1))

# Loads the model
print('\nLoading model... from: ' + str(Path.cwd()/MODELS_FOLDER/VERSION) + '\n')
model = tf.keras.models.load_model(Path.cwd()/MODELS_FOLDER/VERSION,
                                   custom_objects= {'custom_mse': custom_mse,
                                                    'mae_inv_scaled': mae_inv_scaled,
                                                    'mse_inv_scaled': mse_inv_scaled})

#w = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
y_n = []

########################################################################################################################
############### Preprocessing #########################################################################################
########################################################################################################################
yt = []

# Total number of frames
n_frames = sum([markers[i].shape[0] for i in range(len(markers))])
# Saves transformation matrices to make the inverse transform
offset_matrix_y = np.ones((n_frames,m*3))
scale_matrix_y = np.ones((n_frames,m*3))

for i in range(len(characters)):
    # Gets the character
    character = characters[i]

    # Gets markers and z_hat for the character
    x = markers[i]
    z = z_hat_total[i]

    # Drop last component of position (1)
    x = x[:, :, :-1]
    x_frames = x.shape[0]

    # Initializes scaler for x
    scaler_x = StandardScaler(axis = 1)
    # Fits scaler
    scaler_x.fit(x)

    # Transforms z
    zr = scaler_x.transform(z, use_mean=False)
    # Transforms x (before reshape)
    xr = scaler_x.transform(x)

    # Reshapes x
    xr = xr.reshape(x_frames, m * 3)
    # Squeeze the last dimension
    zr = zr.reshape(x_frames, m * 3)
    # Unify X and Z to the same vector
    xr = np.hstack((xr, zr))

    # Gets the predictions
    predictions = model.predict(xr)
    ## Inverse weight predictions
    #predictions = predictions/np.array(w).repeat(3)
    # Reshape predictions to positions per joint per frame
    y_hat = predictions.reshape(x_frames, m, 3)
    # Inverse scale predictions
    y_hat = scaler_x.inverse_transform(y_hat)

    # Appends last component of position (1)
    ones = np.ones((x_frames,m,1))
    y_hat = np.append(y_hat, ones, axis=2)
    y_hat = y_hat.reshape(x_frames, m, 4)

    # Saves final result
    y_n.append(y_hat)

# Dump final results to file
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / INFERENCE_DIRECTORY / INFERENCED, var_name=y_n)
