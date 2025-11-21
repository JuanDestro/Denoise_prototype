import os
import sys
import yaml
import numpy as np
from pickle import load
from pathlib import Path
from custom_scaler import StandardScaler

# Torch imports
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

####################
##### The model ####
####################
class UNet(nn.Module):
    ''' Creates Pytorch UNet architecture autoencoder for denoise '''

    def __init__(self, config):
        ''' Initializes the class and the model layers
            Args: 
                - config: dictionary with the model parameters
        '''
        # Initialize the superclass
        super(UNet, self).__init__()
        # Saves the parameters
        self.config = config
        # The encoder layers
        self.enc1 = nn.Linear(self.config['input_size'], self.config['enc1_size'])
        self.enc2 = nn.Linear(self.config['enc1_size'], self.config['enc2_size'])
        self.enc3 = nn.Linear(self.config['enc2_size'], self.config['enc3_size'])

        # The decoder layers
        self.dec2 = nn.Linear(self.config['enc3_size'], self.config['enc2_size'])
        self.dec1 = nn.Linear(self.config['enc2_size']*2, self.config['enc1_size'])
        
        # The output layer (2 layers)
        self.out1 = nn.Linear(self.config['enc1_size']*2, self.config['out_size1'])
        # self.out2 = nn.Linear(self.config['out_size1']+self.config['input_size'],
        #                       self.config['out_size2'])

        # The final layer
        self.final1 = nn.Linear(self.config['out_size1']+self.config['input_size'], 
                                self.config['final_size'])
        # self.final2 = nn.Linear(self.config['final_size1'], 
        #                         self.config['final_size2'])
        # self.final = nn.Linear(self.config['final_size2'], 
        #                        self.config['final_size'])
        # Initialize the weights
        self.initialize_weights()

    def initialize_weights(self):
        
        for m in self.modules():
            if isinstance(m, torch.nn.Linear):
                # This bit loads weights from numpy arrays
                # The loaded weights have identical forward passes as in TF!
                # m.weight = torch.nn.Parameter(torch.from_numpy(np.load(str(s) + '_trained.npy')).T)
                # s +=1
                # m.bias = torch.nn.Parameter(torch.from_numpy(np.load(str(s) + '_trained.npy')))
                # s +=1
                # nn.init.kaiming_normal_(self.enc1.weight, mode='fan_in', nonlinearity='relu')
                torch.nn.init.xavier_uniform_(m.weight, gain=np.sqrt(2))
                torch.nn.init.constant_(m.bias, 0)
                # This saves the weight init
                # np.save(str(s) + '_torch.npy', m.weight.detach().numpy())
                # s+=1
                # np.save(str(s) + '_torch.npy', m.bias.detach().numpy())
                # s+=1


    def forward(self, x):
        ''' Forward pass of the model 
            Args:
                - x: input data
            Returns:
                - x*: output data (denoised)'''
        # Encoder
        enc1 = F.relu(self.enc1(x))
        enc2 = F.relu(self.enc2(enc1))
        enc3 = F.relu(self.enc3(enc2))

        # Decoder
        dec2 = F.relu(self.dec2(enc3))
        dec2 = torch.cat((dec2, enc2), dim=1) # Skip connections
        dec1 = F.relu(self.dec1(dec2))
        dec1 = torch.cat((dec1, enc1), dim=1) # Skip connections

        # Output
        out1 = F.relu(self.out1(dec1))
        out1 = torch.cat((out1, x), dim=1)
        #out2 = F.relu(self.out2(out1))

        # Final layer
        #final1 = F.relu(self.final1(out1))
        #final2 = F.relu(self.final2(final1))
        #x_final = self.final(final2)
        x_final = self.final1(out1)

        return x_final


####################
##### Parameters ###
####################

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

#model = tf.keras.models.load_model(Path.cwd()/MODELS_FOLDER/VERSION)
# Initializes the autoencoder config
config_mod = {  'n_epochs': 1500,
            'model_name': '[3.0.0]_[UNet]_[Pytorch]_[lr_sch]_[pipeline]',
            'weights_init': 'Xavier Uniform sqrt(2) gain',
            'bias_init': 'Zeros',
            'batch_size': 512,
            'learning_rate': 1e-4,
            'lr_gamma':1,
            'init_epoch': 0,
            'input_size': m*6,
            'enc1_size':1024,
            'enc2_size':512,
            'enc3_size':256,
            'out_size1':512,
            #'final_size1':512,
            #'final_size2':512,
            'final_size':m*3
}
model = UNet(config_mod)
model_path = Path.cwd() / MODELS_FOLDER / VERSION
model.load_state_dict(torch.load(model_path / 'model.pt'))

w = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])

y_n = []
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
    predictions = model(torch.from_numpy(xr).float()).detach().numpy()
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

np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / INFERENCE_DIRECTORY / INFERENCED, var_name=y_n)
