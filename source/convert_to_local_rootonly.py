import yaml
import numpy as np
import transform as tr
from pathlib import Path
import logging
from tqdm import tqdm
import sys
import os
from scipy.spatial.transform import Rotation as R

config = yaml.safe_load(open('params.yaml'))

logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)

# Folders
VERSION = config['version']
OUTPUTFOLDER = config['general']['output_folder']
SUBDIRECTORY = sys.argv[1]
DATAFOLDER = config['general']['data_folder']
LOCAL_DIRECTORY = config['convert_to_local']['folder']

# Inputs
DATA = sys.argv[2]
F_TOTAL = sys.argv[3]

# Outputs
DATA_LOCAL = sys.argv[4]

if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / LOCAL_DIRECTORY):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / LOCAL_DIRECTORY)

data_total = []


data_total = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATA, allow_pickle=True)['var_name']
    

F_total = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / F_TOTAL,allow_pickle=True)['var_name']

for i in tqdm(range(len(data_total))):
    motion_root_tr = data_total[i][:, -1, :3].reshape((data_total[i].shape[0], 3, 1))
    motion_root_r = R.as_matrix(R.from_euler('XYZ', data_total[i][:, 0].reshape((data_total[i].shape[0], 3))))
    filler = np.tile(np.array([0, 0, 0, 1]), [motion_root_tr.shape[0], 1]).reshape((motion_root_tr.shape[0], 1, 4))
    root_transform = np.concatenate((motion_root_r, motion_root_tr), axis=2)
    root_transform = np.concatenate((root_transform, filler), axis=1).reshape((root_transform.shape[0], 1, 4, 4))

    local_root = tr.transform_to_local(F_total[i], root_transform)

    local_tr = local_root[:, :, :-1, -1]
    local_r = R.as_euler(R.from_matrix(local_root[:, :, :3, :3].reshape((local_root.shape[0], 3, 3))), seq='XYZ')

    data_total[i][:, -1, :] = local_tr.reshape((local_tr.shape[0], 3))
    data_total[i][:, 0] = local_r


logging.info(f'convert to local done')
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / LOCAL_DIRECTORY / DATA_LOCAL, var_name=data_total)

