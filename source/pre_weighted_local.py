import numpy as np
import yaml
from pathlib import Path
from tqdm import tqdm
import os
import sys


def pre_weighted_local_offsets(in_z, in_w):
    pre_weight = np.zeros((in_z.shape[0], in_z.shape[1], 3))
    for n in range(in_z.shape[0]):
        for j in range(in_z.shape[2]):
            pre_weight[n] += np.multiply(in_w[:, j].reshape(in_z.shape[1], 1), in_z[n, :, j, :])
    return pre_weight


config = yaml.safe_load(open('params.yaml'))

# Folders
VERSION = config['version']
OUTPUTFOLDER = config['general']['output_folder']
SUBDIRECTORY = sys.argv[1]
DATAFOLDER = config['general']['data_folder']
Z_FOLDER = sys.argv[2]

#inputs
CHARACTERS = sys.argv[3]
WEIGHTS = config['generate_data']['marker_weights']

#outputs
Z_HAT_TOTAL = config['pre_weighted_local']['z_hat']

characters = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / CHARACTERS, allow_pickle=True)['var_name']
w = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / WEIGHTS, allow_pickle=True)['var_name']

z_hat_total = []

for i in tqdm(range(len(characters))):
    filename = Z_FOLDER+'_'+os.path.basename(characters[i])+'.npz'
    z = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / Z_FOLDER / filename, allow_pickle=True)['var_name']
    z_hat_total.append(pre_weighted_local_offsets(z, w))

np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / Z_HAT_TOTAL, var_name=z_hat_total)
