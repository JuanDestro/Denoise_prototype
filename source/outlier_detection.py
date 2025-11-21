import numpy as np
import transform as tr
from pathlib import Path
import logging
from tqdm import tqdm
import yaml
import os
import sys
from filter_utils import filter_signal

def outlier_identifier(d_matrix, dmean, dmin, dmax, delta=0.1):
    drange = dmax-dmin
    detected = (d_matrix < (dmin - delta * drange)) | (d_matrix > (dmax + delta * drange))
    dremove = d_matrix * detected
    dc = np.copy(dremove)
    outliers = np.zeros([dremove.shape[0],dremove.shape[1]])
    for i in range(dremove.shape[0]):
        while np.any(dremove[i]):
            dremove_sum = np.sum(dremove[i], axis=0)
            index_max = np.argmax(dremove_sum, axis=0)

            # intermediate stage to untie markers
            max_val = np.max(dremove_sum)
            ocurrances = np.where(dremove_sum == max_val)
            if ocurrances[0].shape[0] > 1:
                error = np.abs(d_matrix[i][:, ocurrances[0]] - dmean[:, ocurrances[0]])
                error = np.sum(error, axis=0) / np.sum(error > 0, axis=0)
                index_max = ocurrances[0][np.argmax(error)]

            dremove[i, :, index_max], dremove[i, index_max, :] = 0, 0
            outliers[i, index_max] = 1
    return outliers


config = yaml.safe_load(open('params.yaml'))

logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)

# Folders
VERSION = config['version']
OUTPUTFOLDER = config['general']['output_folder']
SUBDIRECTORY = sys.argv[1]
DATAFOLDER = config['general']['data_folder']
DS_FOLDER = config['generate_data']['ds_folder']
OUTLIER_FOLDER = config['outlier_detection']['folder']


# Inputs
CHARACTERS = sys.argv[2]
D_REFERENCE_FOLDER = sys.argv[3]
D_DATA_FOLDER = sys.argv[4]
GAPS = sys.argv[5]
WEIGHTS = config['generate_data']['marker_weights']
MGROUPS = config['generate_data']['marker_groups']
RIGIDS = config['generate_data']['rigid_bodies']

# Outputs
OUTLIERS = config['outlier_detection']['outliers']
D_REF = config['outlier_detection']['reference']

if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / OUTLIER_FOLDER):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / OUTLIER_FOLDER)

marker_weights = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / WEIGHTS, allow_pickle=True)['var_name']
markers_groups = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / MGROUPS, allow_pickle=True)['var_name']
rigid_bodies = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / RIGIDS, allow_pickle=True)['var_name']
characters = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / CHARACTERS, allow_pickle=True)['var_name']
gaps = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / GAPS, allow_pickle=True)['var_name']


markers_connections = ((np.dot(rigid_bodies, rigid_bodies.T) +
                        np.dot(marker_weights, marker_weights.T) +
                        markers_groups) != 0).astype(int)
num_connections = np.count_nonzero(markers_connections, axis=0)

outliers = []
d_reference = []
for i in tqdm(range(len(characters))):
    logging.info(f'getting outliers -> {characters[i]}')
    filename = D_REFERENCE_FOLDER + '_' + os.path.basename(characters[i]) + '.npz'
    d_reference_total = np.load(
        Path.cwd() / OUTPUTFOLDER / VERSION / 'train' / DATAFOLDER / DS_FOLDER / D_REFERENCE_FOLDER / filename,
        allow_pickle=True)['var_name'] * markers_connections
    # masking max and min distances with marker connections
    dmin = tr.get_min_d(d_reference_total)
    dmax = tr.get_max_d(d_reference_total)
    dmean = tr.get_mean(d_reference_total)

    derror = np.sum(np.sum(np.abs(dmean - d_reference_total), axis=1), axis=1)
    d_reference.append(d_reference_total[np.argmin(derror)])

    filename = D_DATA_FOLDER+'_'+os.path.basename(characters[i])+'.npz'
    current_d = np.load(
        Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / DS_FOLDER / D_DATA_FOLDER / filename,
        allow_pickle=True)['var_name']
    # masking distance with marker connections
    current_d *= markers_connections

    current_outliers = (outlier_identifier(current_d, d_reference[-1], dmin, dmax) + gaps[i])/2
    for marker in range(current_outliers.shape[1]):
        current_outliers[:, marker] = filter_signal(current_outliers[:, marker], 119.88, 1.875, 'hamming', 128)

    outliers.append(current_outliers > 0.3)

np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / OUTLIER_FOLDER / OUTLIERS, var_name=outliers)
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / OUTLIER_FOLDER / D_REF, var_name=d_reference)
