''' Pytorch implementation for the U-Net architecture applied to denoise '''
# Torch imports
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# Basic imports
import gc
import time
import yaml
import wandb
import pathlib
import numpy as np

# Local imports
from utils.data_management import *

# Sets the device
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
print(f'Using device {device}')


####################
#### Parameters ####
####################
config = yaml.safe_load(open('params.yaml'))

# folders
VERSION = config['version']
MODELS_FOLDER = config['general']['models_folder']

# training parameters
downsampling_factor = config['training']['ds_factor']
m = config['training']['m']

####################
## Simple Metrics ##
####################
def rmse(y_true, y_pred):
    ''' Calculates the root mean squared error using numpy '''
    return np.sqrt(np.mean((y_pred - y_true)**2))

def mae(y_true, y_pred):
    ''' Calculates the mean absolute error using numpy '''
    return np.mean(np.abs(y_pred - y_true))

def std_abserr(y_true, y_pred):
    ''' Calculates the standard deviation of the absolute error '''
    return np.std(np.abs(y_pred - y_true))

def mean_diff_3D_distance(y_true, y_pred):
    ''' Calculates the mean difference between the 3D distance between the
        predicted and the ground truth '''
    # Reshapes 
    y_true = np.reshape(y_true, (y_true.shape[0], -1, 3))
    y_pred = np.reshape(y_pred, (y_pred.shape[0], -1, 3))
    # Calculates the 3D difference distance
    diff = np.linalg.norm(y_true - y_pred, axis=2)
    return np.mean(diff)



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
    
    def batch_predict(self, x, batch_size):
        ''' Batch prediction of the model
            Args:
                - x: input data
                - batch_size: batch size
            Returns:
                - x*: output data (denoised)
        '''
        # Initialize output
        y_pred = np.zeros((x.shape[0], self.config['final_size']))

        # Iterates over the batches
        for i in range(0, x.shape[0], batch_size):
            # Selects the batch
            x_batch = x[i:min(i+batch_size, x.shape[0])]

            # Seds batch to device
            x_batch = torch.from_numpy(x_batch).float().to(device)
            
            # Predicts the batch
            y_pred[i:min(i+batch_size, x.shape[0])] = self.forward(x_batch).cpu().detach().numpy()
        
        return y_pred

    def train(self, verbose=True):
        ''' Trains the model according to the config file 
            Args: 
                -X_train: training data
                -y_train: training labels
                -X_test: test data
                -y_test: test labels
            Returns:
                - model: trained model
                - history: training history
        '''
        ####################
        ### Data Loading ###
        ####################
        # Loads preprocessed data
        X_train, X_test, y_train_all, y_test_all = preprocess_data(yaml_file='params.yaml') 

        # Initializes Wandb
        wandb.init(project='NPCx [m2m] [500]', 
                   name=self.config['model_name'],
                   config=self.config,
                   resume=False)

        # Defines the loss function
        criterion = nn.MSELoss()#size_average=False)
        # Defines the optimizer
        optimizer = optim.Adam(self.parameters(), lr=self.config['learning_rate'], betas=(0.9, 0.999), eps=1e-07, weight_decay=0.0)
        # Learning rate scheduler
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=self.config['lr_gamma'])


        # Defines the training history
        history = { 'loss': [], 
                    'val_loss': [],
                    'mae_inv_scaled': [],
                    'val_mae_inv_scaled': [],
                    'mse_inv_scaled': [],
                    'val_mse_inv_scaled': [],
                    'epoch': []}

        # Current epoch
        current_epoch = self.config['init_epoch']

        # Unpacks Y [first third components]
        y_train, y_train_offset, y_train_scale = np.array_split(y_train_all, 3, axis=1)
        y_test, y_test_offset, y_test_scale = np.array_split(y_test_all, 3, axis=1)

        # Gets the unscaled data
        y_train_unscaled = y_train_offset + y_train_scale * y_train
        y_test_unscaled = y_test_offset + y_test_scale * y_test

        # Initializes dataset loader
        train_dataloader = custom_dataloader(X_train, y_train_all, self.config['batch_size'])
        print(X_train.shape[0], self.config['batch_size'], len(range(0, X_train.shape[0], self.config['batch_size'])))
        # Training loop
        for epoch in range(self.config['n_epochs']):
            # Tracks time
            start_time = time.time()
            # Iterates over batches
            for i in range(0, 2 * X_train.shape[0], self.config['batch_size']):
                optimizer.zero_grad()

                # Gets the batch
                x_batch, y_batch = next(train_dataloader)
                y_batch, _, _ = np.array_split(y_batch, 3, axis=1)

                # Casts to tensors
                x_batch = torch.from_numpy(x_batch).float()
                y_batch = torch.from_numpy(y_batch).float()

                # Sends to device
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)

                # Forward pass
                y_pred = self.forward(x_batch)
                # Computes the loss
                loss = criterion(y_batch, y_pred)

                # Backward pass
                loss.backward()
                optimizer.step()

                del x_batch, y_batch, y_pred, loss, _
                gc.collect()

            # Updates learning rate
            scheduler.step()

            # Updates current epoch
            current_epoch = current_epoch + 1

            # Computes the loss on the train and test set
            y_pred = self.batch_predict(X_train, 20000)
            y_pred_test = self.batch_predict(X_test, 20000)
            # y_pred = self.forward(torch.from_numpy(X_train).float().to(device))
            # y_pred_test = self.forward(torch.from_numpy(X_test).float().to(device))

            # Detaches the tensors
            y_pred = y_pred  # .detach().numpy()
            y_pred_test = y_pred_test  # .detach().numpy()

            # Unscales the predictions
            y_pred_unscaled = y_train_offset + y_train_scale * y_pred
            y_pred_test_unscaled = y_test_offset + y_test_scale * y_pred_test

            # Calculates unscaled metrics
            loss = rmse(y_pred, y_train)
            loss_test = rmse(y_pred_test, y_test)
            mae_inv_scaled = mae(y_pred_unscaled, y_train_unscaled)
            mae_inv_scaled_test = mae(y_pred_test_unscaled, y_test_unscaled)
            mse_inv_scaled = rmse(y_pred_unscaled, y_train_unscaled)
            mse_inv_scaled_test = rmse(y_pred_test_unscaled, y_test_unscaled)
            std_abserr_inv_scaled = std_abserr(y_pred_unscaled, y_train_unscaled)
            std_abserr_inv_scaled_test = std_abserr(y_pred_test_unscaled, y_test_unscaled)
            mean_diff_marker_distance = mean_diff_3D_distance(y_pred_unscaled, y_train_unscaled)
            mean_diff_marker_distance_test = mean_diff_3D_distance(y_pred_test_unscaled, y_test_unscaled)
            
            

            # Updates the training history
            # history['loss'].append(loss.item())
            # history['val_loss'].append(loss_test.item())
            # history['mae_inv_scaled'].append(mae_inv_scaled)
            # history['val_mae_inv_scaled'].append(mae_inv_scaled_test)
            # history['mse_inv_scaled'].append(mse_inv_scaled)
            # history['val_mse_inv_scaled'].append(mse_inv_scaled_test)

            # Appends to wandb
            wandb.log({ 'loss': loss.item(),
                        'time_elapsed': time.time() - start_time,
                        'epoch': current_epoch,
                        'val_loss': loss_test.item(),
                        'mae_inv_scaled': mae_inv_scaled,
                        'val_mae_inv_scaled': mae_inv_scaled_test,
                        'mse_inv_scaled': mse_inv_scaled,
                        'val_mse_inv_scaled': mse_inv_scaled_test,
                        'std_abserr_inv_scaled':std_abserr_inv_scaled,
                        'std_abserr_inv_scaled_test':std_abserr_inv_scaled_test,
                        'mean_diff_marker_distance':mean_diff_marker_distance,
                        'mean_diff_marker_distance_test':mean_diff_marker_distance_test})

            # Verbose
            if verbose:
                # Prints metrics
                print('Time for epoch {}: {:.2f}s'.format(current_epoch, time.time() - start_time))
                print('Epoch: {}/{}'.format(current_epoch, self.config['n_epochs']))
                print('Loss: {:.4f}'.format(loss.item()))
                print('Loss test: {:.4f}'.format(loss_test.item()))
                print('MAE (unscaled): {:.4f}'.format(mae_inv_scaled))
                print('MAE test (unscaled): {:.4f}'.format(mae_inv_scaled_test))
                print('RMSE (unscaled): {:.4f}'.format(mse_inv_scaled))
                print('RMSE test (unscaled): {:.4f}'.format(mse_inv_scaled_test))
                print('STD abserr (unscaled): {:.4f}'.format(std_abserr_inv_scaled))
                print('STD abserr test (unscaled): {:.4f}'.format(std_abserr_inv_scaled_test))
                print('Mean diff marker distance (unscaled): {:.4f}'.format(mean_diff_marker_distance))
                print('Mean diff marker distance test (unscaled): {:.4f}'.format(mean_diff_marker_distance_test))
                print('\n')


# Loads model configurations
config_yaml = yaml.safe_load(open('params.yaml'))

# Number of markers
m = config['training']['m']

# Initializes the autoencoder config
config = {  'n_epochs': 1500,
            'model_name': '[2.0.56]_[UNet]_[Pytorch]_[lr_sch]_[pipeline]',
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

# Initializes the autoencoder
model = UNet(config)
# Sends model to device
model.to(device)

# Trains the autoencoder
model.train(verbose=True)

# Saves the model 
save_folder = Path.cwd() / MODELS_FOLDER / VERSION
if not save_folder.exists():
    save_folder.mkdir(parents=True)
torch.save(model.state_dict(), save_folder / 'model.pt')
