import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from tensorflow.keras.layers import Input, Dense, add, Flatten
from tensorflow.keras.models import Model
from tensorflow import keras
from nn_utils import _residual_block, Schedule, CustomModelCheckpoint
from pathlib import Path
import tensorflow as tf
from pickle import dump
import os
import yaml
import sys

# Custom scaler
from custom_scaler import StandardScaler

# Keras backend
K = keras.backend
import keras_tuner as kt


########################################################################################################################
################ Parameters ###########################################################################################
########################################################################################################################

config = yaml.safe_load(open('params.yaml'))

# training parameters
downsampling_factor = config['training']['ds_factor']
m = config['training']['m']
j = config['training']['j']
EPOCHS = config['training']['EPOCHS']
BATCH_SIZE = config['training']['BATCH_SIZE']
RESTORE = config['training']['restore']
LR = config['training']['lr']

# folders
VERSION = config['version']
OUTPUTFOLDER = config['general']['output_folder']
SUBDIRECTORY = 'train'
DATAFOLDER = config['general']['data_folder']
SCALERS_FOLDER = config['general']['scaler_folder']
CHECKPOINT_FOLDER = config['general']['checkpoint_folder']
MODELS_FOLDER = config['general']['models_folder']

CHARACTERS = config['generate_data']['characters']
MARKERS = sys.argv[1]
MARKERS_CLEAN = sys.argv[2]
Z_HAT = sys.argv[3]

x_total = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / MARKERS, allow_pickle=True)['var_name']
y_total = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / MARKERS_CLEAN, allow_pickle=True)['var_name']
z_hat_total = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / Z_HAT, allow_pickle=True)['var_name']
characters = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / CHARACTERS, allow_pickle=True)['var_name']

if not os.path.isdir(Path.cwd() / SCALERS_FOLDER):
    os.mkdir(Path.cwd() / SCALERS_FOLDER)
if not os.path.isdir(Path.cwd() / SCALERS_FOLDER / VERSION):
    os.mkdir(Path.cwd() / SCALERS_FOLDER / VERSION)
if not os.path.isdir(Path.cwd() / MODELS_FOLDER):
    os.mkdir(Path.cwd() / MODELS_FOLDER)
if not os.path.isdir(Path.cwd() / MODELS_FOLDER / VERSION):
    os.mkdir(Path.cwd() / MODELS_FOLDER / VERSION)
if not os.path.isdir(Path.cwd() / CHECKPOINT_FOLDER):
    os.mkdir(Path.cwd() / CHECKPOINT_FOLDER)
if not os.path.isdir(Path.cwd() / CHECKPOINT_FOLDER / VERSION):
    os.mkdir(Path.cwd() / CHECKPOINT_FOLDER / VERSION)

checkpoint_path = Path.cwd() / CHECKPOINT_FOLDER / VERSION / 'cp.ckpt'


########################################################################################################################
############### Preprocessing #########################################################################################
########################################################################################################################
# Training data x,y
x_n = []
y_n = []
# Unscaled y data
y_t = []

# Total number of frames
n_frames = sum([x_total[i].shape[0] for i in range(len(x_total))])
# Saves transformation matrices to make the inverse transform
offset_matrix_y = np.ones((n_frames,m*3))
scale_matrix_y = np.ones((n_frames,m*3))

# Keeps the curent number of frames processed
n_processed_frames = 0 

for i in range(len(x_total)):
    character = characters[i]

    # Gets data
    x = x_total[i]
    y = y_total[i]
    z = z_hat_total[i]

    # Removes '1' at the end of the position vector
    x = x[:, :, :-1]
    y = y[:, :, :-1]
    y_t.append(y.reshape(y.shape[0], m* 3))

    #w = np.array([0.01, 0.1, 0.1, 1, 1, 0.01, 0.01, 0.1, 1, 0.1, 0.01, 0.01, 1, 1, 0.1, 0.01, 0.01, 1, 1, 0.1, 0.1, 1, 1])
    #w = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    #y = y*w.reshape(23,1,1)
    x_frames = x.shape[0]

    # Initializes the scaler
    scaler_x = StandardScaler(axis = 1) #MinMaxScaler()

    # Fit scaler on X and transform X and Y
    scaler_x.fit(x)
    
    current_shape = np.ones(y.shape)
    print(current_shape.shape)
    print(scaler_x.mean_.shape)
    print(offset_matrix_y[n_processed_frames:n_processed_frames+x_frames,:].shape)

    # Update the offset and scale matrices
    offset_matrix_y[n_processed_frames:n_processed_frames+x_frames,:] *= (current_shape*scaler_x.mean_).reshape(x_frames, m* 3)
    scale_matrix_y[n_processed_frames:n_processed_frames+x_frames,:] *= (current_shape*scaler_x.scale_).reshape(x_frames, m* 3)

    # Transform X, Y and Z
    x_n_current = scaler_x.transform(x)
    y_n_current = scaler_x.transform(y)
    z_n = scaler_x.transform(z, use_mean = False) 
    # As z is a distance vector (not a position vector), it scaled without the mean
    # z =  x2-x1 >> z' =  x2'-x1' (offsets cancel out)

    # Reshapes X and Y
    y_n_current = y_n_current.reshape(x_frames, m* 3)
    x_n_current = x_n_current.reshape(x_frames, m* 3)
    z_n_current = z_n.reshape(x_frames, m* 3)
    
    # Concatenates marker positions X and marker configuration Z
    x_n_current = np.hstack((x_n_current, z_n_current))

    # Weights positions
    #y_n_current = y_n_current*np.array(w).repeat(3)

    n_processed_frames += x_frames
    
    # Concatenates the current data
    x_n.append(x_n_current)
    y_n.append(y_n_current)


# Stack all animations into the same dataset
x_n = np.vstack(x_n)
y_n = np.vstack(y_n)
y_t = np.vstack(y_t)

# Creates augmented y_n which includes the offset and scale matrices
y_n_aug = np.hstack([y_n, offset_matrix_y, scale_matrix_y])

# Downsamples data
partition_id = np.random.choice(int(1.0/downsampling_factor),1)[0]
x_n = x_n[partition_id::int(1./downsampling_factor),:]
y_n_aug = y_n_aug[partition_id::int(1./downsampling_factor),:]

#sort_ix = np.random.choice(x_n.shape[0],x_n.shape[0], replace=False)
print(x_n.shape)
print(y_n_aug.shape)
#x_n = x_n[sort_ix]
#y_n_aug = y_n_aug[sort_ix]
print(x_n.shape)
print(y_n_aug.shape)


########################################################################################################################
################## Training ############################################################################################
########################################################################################################################
# Defines the resnet block
def resnet_block(x,nn, reg1, reg2):
    r = Dense(nn, activation='relu', activity_regularizer=keras.regularizers.l2(l2=reg1))(x)
    d = Dense(nn, activation='relu', activity_regularizer=keras.regularizers.l2(l2=reg2))(r)
    return add([r, d])

def resnet_block_sparse(x):
    r = Dense(2048, activation='relu')(x)
    r = Dense(2048, activation='relu')(r)
    d = Dense(m*6, activation='relu', activity_regularizer=keras.regularizers.l2(l2=2.5e-2))(r)
    return add([x, d])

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
    #y_pred = tf.add(y_pred, offset_matrix_y)
    y_true = tf.multiply(y_true, scale_matrix_y)
    #y_true = tf.add(y_true, offset_matrix_y)

    #print('\nY_PRED __________ \n')
    #print(K.min(y_pred),K.max(y_pred))
    #print('\nY_TRUE __________ \n')
    #print(K.min(y_true),K.max(y_true))
    # Calculates RMSE
    return K.sqrt(K.mean(K.square(y_pred - y_true), axis=-1))




def build_model(hp):
    """
    Builds model and sets up hyperparameter space to search.
    
    Parameters
    ----------
    hp : HyperParameter object
        Configures hyperparameters to tune.
        
    Returns
    -------
    model : keras model
        Compiled model with hyperparameters to tune.
    """

    # Defines input shape
    input_raw = Input(shape=(m*3)+(m*3))
    y = input_raw
    
    # Number of layers
    n_layers = 8
    # Number of neurons for each layer
    nn_layers = [hp.Int('units_' + str(i), min_value=2048, max_value=4096, default=4096) for i in range(int(n_layers//2))]
    
    # Gets regularization hyperparameters 
    #l2_reg_1 = hp.Float('l2_reg', min_value=0.0, max_value=5e-3, default=0.0)
    #l2_reg_2 = hp.Float('l1_reg', min_value=0.0, max_value=5e-2, default=2.5e-2)
    # Creates model architecture
    for i in range(n_layers): #hp.Int('n_layers', min_value=6, max_value=10, step=2)):
        # Hyper tune number of units in each layer
        y = resnet_block(y, 
                         nn=nn_layers[int(i//2)],
                         reg1=0, # l2_reg_1,
                         reg2=1e-3) #l2_reg_2)
    y = Dense(m*3)(y)
    model = Model(inputs=input_raw, outputs=y)
    model.summary()

    # Sets learning rate
    hp_learning_rate = hp.Choice("learning_rate", values=[1e-4]) #5e-4, 1e-4, 5e-5, 1e-5])

    # Initializes the optimizer
    optimizer = keras.optimizers.Adam(learning_rate=hp_learning_rate, amsgrad=True)

    # Compiles the model (run eagerly for custom metrics)
    model.compile(loss=custom_mse, #'mean_squared_error', 
                  optimizer=optimizer, 
                  metrics=[mse_inv_scaled,mae_inv_scaled], # [keras.metrics.MeanSquaredError()]
                  run_eagerly=True)

    return model


import wandb
from wandb.keras import WandbCallback

class MyTuner(kt.Tuner):

    def run_trial(self, trial, trainX, trainY, batch_size, epochs, objective):

        # Train-test Partition
        partition_ix = int((1-0.01)*trainX.shape[0])
        x_n_test = trainX[partition_ix:]
        y_n_aug_test = trainY[partition_ix:]
        x_n = trainX[:partition_ix]
        y_n_aug = trainY[:partition_ix]

        # Augmentates data with identity
        n_samples = y_n_aug.shape[0]
        y_n_aug_id = np.zeros((2*n_samples,y_n_aug.shape[1]))
        x_n_aug_id = np.zeros((2*n_samples,m*6))
        y_n_aug_id[:n_samples,:] = y_n_aug
        y_n_aug_id[n_samples:,:] = y_n_aug
        x_n_aug_id[:n_samples,:] = x_n
        x_n_aug_id[n_samples:,m*3:] = x_n[:,m*3:]
        x_n_aug_id[n_samples:,:m*3] = y_n_aug[:,:m*3]

        # Retrieves hyperparameters
        hp = trial.hyperparameters
        # Sets hypertunner objective metric
        objective_name_str = objective.name #'mae_inv_scaled'

        # Create the model with the current trial hyperparameters
        model = build_model(hp)
        
        # Initialize wandb with your project name
        run = wandb.init(project=f'NPCx [m2m] [500]', config=hp.values)

        # Initialize early stopping with patience of 20
        early_stop_cb = keras.callbacks.EarlyStopping(monitor=objective_name_str, patience=10)

        # Saves history 
        history = model.fit(x_n,
                            y_n_aug,
                            validation_data=(x_n_test, y_n_aug_test),
                            epochs=epochs,
                            batch_size=batch_size,
                            callbacks=[WandbCallback(save_model=False),early_stop_cb],
                            shuffle=True)  

        # if val_accurcy used, use the val_metric of last epoch model which is fully trained
        val_metric = history.history[objective_name_str][-1]  ## [-1] will give the last value in the list

        # Send the objective data to the oracle for comparison of hyperparameters
        self.oracle.update_trial(trial.trial_id, {objective_name_str:val_metric})

        # Saves the model
        #model.save(Path.cwd() / MODELS_FOLDER / f'{run.id}_model.h5')
        
        ## ends the run on the Weights & Biases dashboard
        run.finish()

# Objective metric for early stopping
objective = kt.Objective('val_mae_inv_scaled', direction="min")

# instantiate the new Tuner with tuning algorithm and required parameters
oracle = kt.oracles.BayesianOptimizationOracle(objective=objective,
                                               max_trials=20)
tuner = MyTuner(oracle=oracle,
                hypermodel=build_model,
                directory='./results_hypertunning/',
		project_name='Hypertuning_m2m_nneurons_fixed_reg')

# Tune the hyperparameters
tuner.search(x_n, y_n_aug, batch_size=BATCH_SIZE, epochs=EPOCHS+200, objective=objective)
