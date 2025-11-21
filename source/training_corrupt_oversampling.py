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

# Intializes_weight_mask
x_weights = np.array(3*[1.27272727, 1.27272727, 1.27272727, 1.27272727, 1.27272727,
                        1.27272727, 0.63636364, 0.63636364, 0.63636364, 0.63636364,
                        0.63636364, 0.63636364, 0.63636364, 0.63636364, 0.89090909,
                        0.89090909, 0.89090909, 0.89090909, 0.89090909, 0.89090909,
                        1.27272727, 1.27272727, 1.27272727, 1.27272727, 1.27272727,
                        0.89090909, 0.89090909, 0.89090909, 0.89090909, 0.89090909,
                        0.89090909, 1.27272727, 1.27272727, 1.27272727, 1.27272727,
                        1.27272727, 0.63636364, 0.63636364, 0.63636364, 0.63636364,
                        0.63636364, 0.63636364, 1.01818182, 1.01818182, 1.01818182,
                        1.27272727, 1.27272727, 1.27272727, 1.27272727, 1.27272727,
                        1.27272727, 1.01818182, 1.01818182, 1.01818182, 1.27272727,
                        1.27272727, 1.27272727, 1.27272727, 1.27272727, 1.27272727])

# Sets shape for easy operations
x_weights = x_weights[np.newaxis, :]
# Class weight
class_weights = dict(enumerate(x_weights))

# Transforms to tf tensor
x_weights_tensor = tf.convert_to_tensor(x_weights, dtype = tf.float32)


# Creates augmented y_n which includes the offset and scale matrices
y_n_aug = np.hstack([y_n, offset_matrix_y, scale_matrix_y])

# Downsamples data
partition_id = np.random.choice(int(1.0/downsampling_factor),1)[0]
x_n = x_n[partition_id::int(1./downsampling_factor),:]
y_n_aug = y_n_aug[partition_id::int(1./downsampling_factor),:]

# Train-test Partition
partition_ix = int((1-0.01)*x_n.shape[0])
x_n_test = x_n[partition_ix:]
y_n_aug_test = y_n_aug[partition_ix:]
x_n = x_n[:partition_ix]
y_n_aug = y_n_aug[:partition_ix]

#sort_ix = np.random.choice(x_n.shape[0],x_n.shape[0], replace=False)
print(x_n.shape)
print(y_n_aug.shape)
#x_n = x_n[sort_ix]
#y_n_aug = y_n_aug[sort_ix]
print(x_n.shape)
print(y_n_aug.shape)

######## W&B tracking ####################
import wandb
from wandb.keras import WandbCallback
id_run = np.random.choice(10,1)
wandb_id_run = f'[1.0.2]_[MAE]_[scaled]_[4096n]_[8l]_[1e3l2reg]_[res]_[id+corrupt]_{id_run}_DS0.5'
# Initialize wandb with your project name
run = wandb.init(project=f'NPCx [m2m] [500]',
                 id=wandb_id_run,
                 reinit=True,
                 #config=config)
                 config=config,
                 resume=True)
progress_callback = WandbCallback(save_model=False)
##########################################


########################################################################################################################
################## Training #############################################################################################
########################################################################################################################
# Defines the resnet block
def resnet_block(x,nn):
    r = Dense(nn, activation='relu')(x)
    d = Dense(nn, activation='relu', activity_regularizer=keras.regularizers.l2(l2=1e-3))(r)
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

    # Calculates the squared difference
    #diff = tf.square(y_true - y_pred) #tf.subtract(y_true, y_pred)
    
    # Weights differences
    # diff = tf.multiply(diff, x_weights_tensor)

    # Returns the averaged differences
    #return tf.reduce_mean(diff)

def custom_mae(y_true, y_pred):
    # Separates y from inverse matrices
    y_true = tf.slice(y_true, [0,0], [-1,m*3])
    # Calculates the loss
    return tf.keras.losses.MeanAbsoluteError()(y_true, y_pred)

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

# Corruption function. Randomly selects markers to 
def corrupt_function(markers_frame, sigma_o, sigma_s, beta):
    # Samples probabilities of ocludding markers and shifting markers
    alpha_o = np.random.normal(0, sigma_o, (markers_frame.shape[0],markers_frame.shape[1]))
    alpha_s = np.random.normal(0, sigma_s, (markers_frame.shape[0],markers_frame.shape[1]))
    #print(alpha_o, alpha_o.shape)
    # Clips probability of ocludding and shifting markers
    min_alpha_o = np.clip(np.abs(alpha_o), a_max=2 * sigma_o, a_min=None)[:, :, np.newaxis]
    min_alpha_s = np.clip(np.abs(alpha_s), a_max=2 * sigma_s, a_min=None)[:, :, np.newaxis]
    #print(min_alpha_o.shape, min_alpha_o)

    # Samples probabilities of ocludding and shifting markers
    x_o = np.random.binomial(np.ones(min_alpha_o.shape, dtype=np.int),
                             min_alpha_o)#, 
                             #[markers_frame.shape[0], markers_frame.shape[1]])[:, :, np.newaxis]
    x_s = np.random.binomial(np.ones(min_alpha_s.shape, dtype=np.int),
                             min_alpha_s)#, 
                             #[markers_frame.shape[0], markers_frame.shape[1]])[:, :, np.newaxis]
    # Samples shift values
    x_v = np.random.uniform(-beta, beta, size=(markers_frame.shape))
    
    # Corrupt markers
    corrupt_markers = (markers_frame+(x_s*x_v))*(1-x_o)
    
    return corrupt_markers


# Defines input shape
input_raw = Input(shape=(m*3)+(m*3))
#input_dp = Dropout(0.1)(input_raw)
# Creates model architecture
y = input_raw
#y = Dense(2048, activation='relu', activity_regularizer=keras.regularizers.l2(l2=1e-3))(y)
for i in range(8):
    y = resnet_block(y,2048)
#for i in range(4):
#    y = resnet_block(y,4096)
#y = Dense(2048)(y)
#y = Dense(2048)(y)
#y = Dropout(0.5)(y)
y = Dense(m*3)(y)
model = Model(inputs=input_raw, outputs=y)
model.summary()

# Initializes the optimizer
LR=1e-3
print(f'Learning rate: [{LR}]')
optimizer = keras.optimizers.Adam(learning_rate=LR, amsgrad=True)

# Compiles the model (run eagerly for custom metrics)
model.compile(loss=custom_mae,#'mean_squared_error', 
              optimizer=optimizer, 
              metrics=[mse_inv_scaled,mae_inv_scaled], # [keras.metrics.MeanSquaredError()]
              run_eagerly=True)

# Creates custom dataloader function to load data from arrays
def custom_dataloader(x, y, batch_size):
    
    # Creates final dataset
    n_samples = y.shape[0]
    y_total = np.zeros((2*n_samples,y.shape[1]))
    x_total = np.zeros((2*n_samples,m*6))

    # Augmentates data with identity
    # y
    y_total[:n_samples,:] = y                           # First portion 
    y_total[n_samples:2*n_samples,:] = y                # Second portion
    #y_total[2*n_samples:,:] = y                          # Third portion
    
    # x
    x_total[:n_samples,:] = x                           # First portion is X itself
    #x_total[n_samples:2*n_samples,:m*3] = y[:,:m*3]     # Second portion is X identity
    #                                                   # Third portion is corrupted X

    # z
    x_total[:n_samples,m*3:] = x[:,m*3:]                # First portion 
    x_total[n_samples:2*n_samples,m*3:] = x[:,m*3:]     # Second portion 
    #x_total[2*n_samples:,m*3:] = x[:,m*3:]              # Third portion 

    # Cache unscaled X
    scale = y[:,2*m*3:]
    offset = y[:,m*3:2*m*3]
    x_unscaled = y[:,:m*3]*scale+offset
    # Reshapes X
    x_unscaled = x_unscaled.reshape((x.shape[0],m,3))

    # Yields batches
    while True:

        # Applies corruption function to X
        x_corrupted = corrupt_function(x_unscaled, sigma_o=0.02, sigma_s=0.05, beta = 10)        
        # Reshapes X
        x_corrupted = x_corrupted.reshape((x.shape[0],m*3))
        # Scales x_corrupted
        x_corrupted = (x_corrupted-offset)/scale

        # Adds corrupted X to dataset
        x_total[n_samples:,:m*3] = x_corrupted          # Second portion is X identity

        # Shuffles the data
        idx = np.arange(x_total.shape[0])
        np.random.shuffle(idx)

        # Applies shuffling to dataset
        x_total_shfl = x_total[idx]
        y_total_shfl = y_total[idx]

        # Splits the data into batches
        for start_ix in range(0, int(x.shape[0]), batch_size):
            # Calculates end index if it is the last batch
            end_ix = min([start_ix + batch_size, x.shape[0]])
            # Yields batch
            yield x_total_shfl[start_ix:end_ix], y_total_shfl[start_ix:end_ix]

# Initializes data_loader
data_loader = custom_dataloader(x_n,y_n_aug, BATCH_SIZE)

# Trains model
history = model.fit(data_loader, 
                    steps_per_epoch = int((x_n.shape[0]*2/BATCH_SIZE)),
                    validation_data=(x_n_test, y_n_aug_test),
                    epochs=EPOCHS,
                    #batch_size=BATCH_SIZE,
		            #validation_split=0.01,
                    callbacks=[progress_callback])


model.save(Path.cwd() / MODELS_FOLDER / VERSION)
