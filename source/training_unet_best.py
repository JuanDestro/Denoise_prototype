import os
import sys
import yaml
import numpy as np
import tensorflow as tf
from pathlib import Path
from tensorflow import keras
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K
from tensorflow.keras.layers import Input, Dense, add, Flatten, Concatenate
from tensorflow.keras import regularizers

# Radial basis function
from utils.metrics import *
#from utils.rbf import RBFLayer
from utils.rbf_simple import RBFLayer
from utils.data_management import *


#########################################################################################################################
##################################### Parameters ########################################################################
#########################################################################################################################
config = yaml.safe_load(open('params.yaml'))

# folders
VERSION = config['version']
MODELS_FOLDER = config['general']['models_folder']

# training parameters
downsampling_factor = config['training']['ds_factor']
m = config['training']['m']

#########################################################################################################################
##################################### Data Loading ######################################################################
#########################################################################################################################
# Loads preprocessed data
X_train, X_test, y_train, y_test = preprocess_data(yaml_file='params.yaml') 


########################################################################################################################
################## Training #############################################################################################
########################################################################################################################
def residual_block_rbf(x, n_units):
    ''' Defines the resnet block with radial basis function as activations
        Args: 
            - x: input tensor
            - n_units: number of units in the hidden RBF Layer
        Returns:
            - output tensor
    '''
    # Defines the First RBF layer
    r = RBFLayer(units=n_units,
                 weight_regularizer=keras.regularizers.l1_l2(l1=config_nn['l1_reg_rbf']))(x)
    # # Linear layer
    # r = Dense(n_units, 
    #           activation=None,
    #           use_bias=False)(r)
    # # Defines the Second RBF layer
    # d = RBFLayer(units=n_units)(r)

    # Returns the output
    return r#add([d, x])

def residual_block(x,n_units, activation, l2_reg):
    ''' Defines a plain residual block
        Args: 
            - x: input tensor
            - n_units: number of units in the hidden RBF Layer
        Returns:
            - output tensor
    '''
    r = Dense(n_units, activation=activation)(x)
    d = Dense(n_units, activation=activation, activity_regularizer=keras.regularizers.l2(l2=l2_reg))(r)
    return add([r, d])


# The config for the current network
config_nn = {'n_neurons':1024,
             'n_layers':8,
             'n_layers_rbf':0,
             'activation':'relu',
             'l2_reg':1e-3,
             'l1_reg_rbf':0,
             'lr':1e-4,
             'batch_size':512,
             'optm':'Adam',
             'n_epochs':150
            }

# Defines input shape
input_raw = Input(shape=(m*3)+(m*3))
# First layer to unify hidden units
# y = Dense(config_nn['n_neurons']//2,
#           activation=None, #config_nn['activation']
#           use_bias=False)(input_raw)#,
#           #kernel_regularizer=regularizers.l1_l2(l1=config_nn['l1_reg_rbf']))(input_raw)
y = input_raw

# First layer of unet
comp_layer1 = Dense(config_nn['n_neurons'], activation='relu')(input_raw)
comp_layer2 = Dense(config_nn['n_neurons']//2, activation='relu')(comp_layer1)
middle_layer = Dense(config_nn['n_neurons']//4, activation='relu')(comp_layer2)
decomp_layer2 = Dense(config_nn['n_neurons']//2, activation='relu')(middle_layer)
input_decomp2 = Concatenate()([decomp_layer2,comp_layer2])
decomp_layer1 = Dense(config_nn['n_neurons'], activation='relu')(input_decomp2)
input_decomp1 = Concatenate()([decomp_layer1,comp_layer1])

# Final layers
last_layers1 = Dense(512, activation='relu')(input_decomp1)
last_layers1 = Concatenate()([last_layers1,input_raw])
yout = Dense(m*3, activation=None)(input_decomp1)

# Creates the model
model = Model(inputs=input_raw, outputs=yout)
# Prints the summary
model.summary()

# Initializes the optimizer
optimizer = keras.optimizers.Adam(learning_rate=config_nn["lr"], amsgrad=False)

config_tf = tf.compat.v1.ConfigProto()
config_tf.gpu_options.allow_growth = True
sess = tf.compat.v1.Session(config=config_tf)

# Compiles the model (run eagerly for custom metrics)
model.compile(loss=custom_mse,#'mean_squared_error', 
              optimizer=optimizer, 
              metrics=[mse_inv_scaled,mae_inv_scaled], # [keras.metrics.MeanSquaredError()]
              run_eagerly=True)


######## W&B tracking ####################
import wandb
from wandb.keras import WandbCallback
wandb_id_run = f'[2.0.18]_[No_RBF_weights_UNET]_[MSE]_[scaled]'
# Initialize wandb with your project name
run = wandb.init(project=f'NPCx [m2m] [500]',
                 id=wandb_id_run,
                 reinit=True,
                 config=config_nn,
                 resume=True)
progress_callback = WandbCallback(save_model=False)
##########################################



# Initializes data_loader
data_loader = custom_dataloader(X_train,y_train, config_nn['batch_size'])

# Trains model
history = model.fit(data_loader, 
                    steps_per_epoch = int((X_train.shape[0]*2/config_nn['batch_size'])),
                    validation_data=(X_test, y_test),
                    epochs=config_nn['n_epochs'],
                    callbacks=[progress_callback])


model.save(Path.cwd() / MODELS_FOLDER / VERSION )
