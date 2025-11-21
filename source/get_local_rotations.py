import numpy as np
import yaml
import os
from scipy.spatial.transform import Rotation as R
from pathlib import Path
from tqdm import tqdm
import logging
import sys

def get_local_rotations(local_joints):
    total_local_trans = []
    for i in tqdm(range(local_joints.shape[0])):
        logging.info(f'get data character -> {i}')
        local_rots = local_joints[i][:, :, :3, :3]\
                .reshape((local_joints[i].shape[0]*local_joints[i].shape[1], 3, 3 ))
        local_rots = R.as_euler(R.from_matrix(local_rots), seq='XYZ')\
                .reshape(local_joints[i].shape[0], local_joints[i].shape[1], 3)
        local_trans = np.concatenate((local_rots, local_joints[i][:, 0, :3, 3].reshape((local_rots.shape[0],1,3))), axis=1)
        total_local_trans.append(local_trans)

    total_local_trans = np.asarray(total_local_trans)

    return total_local_trans

config = yaml.safe_load(open('params.yaml'))

logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)



# Folders
VERSION = config['version']
OUTPUTFOLDER = config['general']['output_folder']
SUBDIRECTORY = sys.argv[1]
DATAFOLDER = config['general']['data_folder']


# Inputs
DATA = sys.argv[2]

# Outputs
DATA_EULER = config['get_motion']['local_joints_rotations']

local_data = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATA, allow_pickle=True)['var_name']

euler_joints = get_local_rotations(local_data)

np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / DATA_EULER, var_name=euler_joints)