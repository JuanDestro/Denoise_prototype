import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import yaml


# Folders
config = yaml.safe_load(open('params.yaml'))
VERSION = config['version']
OUTPUTFOLDER = config['general']['output_folder']
SUBDIRECTORY = 'train'
DATAFOLDER = config['general']['data_folder']
SCALERS_FOLDER = config['general']['scaler_folder']
CHECKPOINT_FOLDER = config['general']['checkpoint_folder']
MODELS_FOLDER = config['general']['models_folder']

# Loads animations
x_total = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / 'outliers_removed/unclean_markers.npz' , allow_pickle=True)['var_name']
y_total = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / 'local_reference/local_joints.npz' , allow_pickle=True)['var_name']

# Plots marker positions with uniform plotting scale on the 3D plane
def plot(x, y=None):
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    # Unifies scale
    ax.set_box_aspect((np.ptp(x.T[0]), np.ptp(x.T[2]), np.ptp(x.T[1])))
    ax.scatter(x.T[0],x.T[2],x.T[1])
    if y is not None:
        ax.scatter(y.T[0], y.T[2], y.T[1], marker='^')
    plt.show()

# n_frames, n_markers, 3 >> n_markers, 3
# Marker mean and standard deviation (for each marker along all frames)
x_mean_marker = np.mean(x_total[0][:,:,:3], axis = 0)#, keepdims = True)
x_std_marker = np.std(x_total[0][:,:,:3], axis = 0)#, keepdims = True)
x_mean_marker = np.expand_dims(x_mean_marker, axis=0)
x_std_marker = np.expand_dims(x_std_marker, axis=0)


#  x:-10    x:0     x:10
#  x: -1    x:0     x:1
# n_frames, n_markers, 3 >> 3
# Marker mean and standard deviation (for all markers/frames)
x_mean_all = np.mean(x_total[0][:,:,:3], axis = (0,1))#, keepdims = True)
x_std_all = np.std(x_total[0][:,:,:3], axis = (0,1))#, keepdims = True)
x_mean_all = np.expand_dims(x_mean_all, axis=(0,1))
x_std_all = np.expand_dims(x_std_all, axis=(0,1))


# n_frames, n_markers, 3 >> n_frames, 3
# Marker mean ifference (for each frame, along all markers)
x_mean_frame = np.mean(x_total[0][:,:,:3], axis = 1, keepdims = True)
x_std_frame = np.std(x_total[0][:,:,:3], axis = 1, keepdims = True)
x_mean_frame = np.expand_dims(x_mean_frame, axis=1)
x_std_frame = np.expand_dims(x_std_frame, axis=1)

# Creates scaling function
def scale(x, x_mean, x_std):
    return (x - x_mean) / x_std

# Creates un-scaling function
def unscale(x, x_mean, x_std):
    return x * x_std + x_mean

#################
#### Testing ####
#################
# Chooses animation
x = x_total[0][:,:,:3]
y = y_total[0][:,:,:-1,-1]#.reshape((y_total[0].shape[0], y_total[0].shape[1]*y_total[0].shape[2], 3))
# Gets animation in different scaling strategies
x_scaled_mean_marker = scale(x, x_mean_marker, x_std_marker)[0]
y_scaled_mean_marker = scale(y, x_mean_marker, x_std_marker)[0]
x_scaled_mean_all = scale(x, x_mean_all, x_std_all)[0]
y_scaled_mean_all = scale(y, x_mean_all, x_std_all)[0]
x_scaled_mean_frame = scale(x, x_mean_frame, x_std_frame)[0]
y_scaled_mean_frame = scale(y, x_mean_frame, x_std_frame)[0]

