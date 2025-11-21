import sys
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter
import yaml
import os

params = yaml.safe_load(open('params.yaml'))

# folders
VERSION = params['version']
OUTPUTFOLDER = params['general']['output_folder']
SUBDIRECTORY = sys.argv[1]
FILTERFOLDER = params['filter']['folder']

# inputs
INPUT_MARKERS = sys.argv[2]

# outputs
OUTPUT_MARKERS = params['filter']['output']

if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / FILTERFOLDER):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / FILTERFOLDER)

y_hat = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / INPUT_MARKERS,allow_pickle=True)['var_name']

x_filtered = []
for marker_group in y_hat:
    x_frames = marker_group.shape[0]
    j = marker_group.shape[1]

    marker_group = marker_group.reshape(x_frames, j*4)
    filtered = savgol_filter(marker_group, 15, 3, axis=0)
    filtered = filtered.reshape(x_frames, j, 4)
    x_filtered.append(filtered)

np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / FILTERFOLDER / OUTPUT_MARKERS, var_name=x_filtered)


'''
time = np.arange(start=0, stop=(y_hat[1].shape[0])/120, step=1/120)
y_hat[1] = y_hat[1][:,:,:-1]
y_hat[1] = y_hat[1].reshape((y_hat[1].shape[0], y_hat[1].shape[1]*y_hat[1].shape[2]))

#for i in range(y_hat[1].shape[1]):
i=29*3
direct = np.mean(y_hat[1][:, i])
var = y_hat[1][:, i] - direct
f, t, Zxx = stft(var, 120, nperseg=window_size, window=window)

a = plt.figure()
plt.pcolormesh(t, f, np.abs(Zxx), vmax=10, shading='gouraud')
plt.ylim([0,10])
plt.title('STFT Magnitude')
plt.ylabel('Frequency [Hz]')
plt.xlabel('Time [sec]')
a.show()

per_Zxx = abs(Zxx)/np.sum(abs(Zxx), axis=0).reshape((1, Zxx.shape[1]))
indexes = np.argmin(np.cumsum(per_Zxx, axis=0) < 0.62, axis=0)
Zxx[f > 1.85] = 0.001


a = plt.figure()
plt.pcolormesh(t, f, np.abs(Zxx), vmax=10, shading='gouraud')
plt.ylim([0,10])
plt.title('STFT Magnitude')
plt.ylabel('Frequency [Hz]')
plt.xlabel('Time [sec]')
a.show()
_, xrec = istft(Zxx, 120, nperseg=window_size, window=window)
xrecdir = xrec + direct

a=plt.figure()
plt.plot(time, y_hat[1][:, i], time, xrecdir[:y_hat[1].shape[0]])
plt.xlabel('Time [sec]')
plt.ylabel('Signal')
a.show()

a=plt.figure()
plt.plot(time, var, time, xrec[:y_hat[1].shape[0]])
plt.xlabel('Time [sec]')
plt.ylabel('Signal')
plt.show()
'''
