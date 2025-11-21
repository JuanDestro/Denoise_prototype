import sys
from pathlib import Path
import numpy as np
import yaml
import os
from filter_utils import filter_signal
from scipy import signal
import matplotlib.pyplot as plt

params = yaml.safe_load(open('params.yaml'))

# folders
VERSION = params['version']
OUTPUTFOLDER = params['general']['output_folder']
SUBDIRECTORY = sys.argv[1]
FILTERFOLDER = params['filter']['folder']

# inputs
INPUT_MARKERS = sys.argv[2]
OUTLIERS = sys.argv[3]
LABELS = 'processed_data/all_anim/train/data/labels.npz'
# outputs
OUTPUT_MARKERS = params['filter']['output']

# params
WINDOW = params['filter']['window']
WINDOWS_SIZE = params['filter']['window_size']
OVERLAP = params['filter']['overlap']
FS = params['filter']['fs']                # sampling frequency
FC = params['filter']['fc']                # cutting-off frequency


if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / FILTERFOLDER):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / FILTERFOLDER)

y_hat = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / INPUT_MARKERS, allow_pickle=True)['var_name']
outliers = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / OUTLIERS, allow_pickle=True)['var_name']
labels = np.load(Path.cwd() / LABELS,allow_pickle=True)['var_name']
copy =np.copy(y_hat)
# hann window to filter outlier and smoothly apply filter to signal
e = signal.windows.gaussian(128, 10)
for i in range(len(y_hat)):
    current_y = y_hat[i][:, :, :-1].reshape((y_hat[i].shape[0], y_hat[i].shape[1]*(y_hat[i].shape[2]-1)))
    original = np.copy(current_y)
    replaced_markers = np.where(np.sum(outliers[i], axis=0))[0]

    for marker in replaced_markers:
        current_y[:, marker*3 + 0] = filter_signal(current_y[:, marker*3 + 0], FS, FC, WINDOW, WINDOWS_SIZE, OVERLAP, False)
        current_y[:, marker*3 + 1] = filter_signal(current_y[:, marker*3 + 1], FS, FC, WINDOW, WINDOWS_SIZE, OVERLAP, False)
        current_y[:, marker*3 + 2] = filter_signal(current_y[:, marker*3 + 2], FS, FC, WINDOW, WINDOWS_SIZE, OVERLAP, False)

        mask = np.clip(2*signal.convolve(outliers[i][:, marker], e, mode='same')/sum(e), 0, 1)

        current_y[:, marker * 3 + 0] = mask * current_y[:, marker * 3 + 0] + (1 - mask) * original[:, marker * 3 + 0]
        current_y[:, marker * 3 + 1] = mask * current_y[:, marker * 3 + 1] + (1 - mask) * original[:, marker * 3 + 1]
        current_y[:, marker * 3 + 2] = mask * current_y[:, marker * 3 + 2] + (1 - mask) * original[:, marker * 3 + 2]
        '''
        frame = np.arange(start=0, stop=(outliers[i][:, marker].shape[0]), step=1)
        a = plt.figure()
        plt.title(labels[marker])
        plt.plot(frame, mask, frame, outliers[i][:, marker])
        a.show()
        
        test = current_y.reshape((y_hat[i].shape[0], y_hat[i].shape[1], y_hat[i].shape[2]-1))
        frame = np.arange(start=0, stop=(current_y.shape[0] - 2 * WINDOWS_SIZE), step=1)
        plt.figure()
        plt.title(labels[marker])
        plt.plot(frame, y_hat[i][WINDOWS_SIZE:-WINDOWS_SIZE, marker, 0], frame, test[WINDOWS_SIZE:-WINDOWS_SIZE, marker, 0])
        plt.show()
        '''


    current_y = current_y.reshape((y_hat[i].shape[0], y_hat[i].shape[1], y_hat[i].shape[2]-1))
    y_hat[i][WINDOWS_SIZE:-WINDOWS_SIZE, :, :-1] = current_y[WINDOWS_SIZE:-WINDOWS_SIZE, :, :]

np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / FILTERFOLDER / OUTPUT_MARKERS, var_name=y_hat)