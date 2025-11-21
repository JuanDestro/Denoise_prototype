import numpy as np
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R
from pathlib import Path
import yaml
import skeleton_utils as sku
import sys
import os
from loader import Loader

config = yaml.safe_load(open('params.yaml'))

# Folders
VERSION = config['version']
OUTPUTFOLDER = config['general']['output_folder']
SUBDIRECTORY = sys.argv[1]
DATAFOLDER = config['general']['data_folder']
SKEL_FOLDER = config['rebuild_skeleton']['folder']

# Inputs
DATA = sys.argv[2]
SKELT_TPL = sys.argv[3]
T_POSE_BVH = config['database']['t_pose_joints']

# Outputs
SKELETON_DATA = sys.argv[4]

if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / SKEL_FOLDER):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / SKEL_FOLDER)

data_total = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATA, allow_pickle=True)['var_name']
skeleton = np.load(Path.cwd() / OUTPUTFOLDER / '6_set' / 'train' / DATAFOLDER / SKELT_TPL, allow_pickle=True)['var_name']

t_pose = Loader()
t_pose.import_skeleton(T_POSE_BVH, 1)

skeleton_joints = []
for i in tqdm(range(len(data_total))):
    current = np.ones((data_total[i].shape[0], data_total[i].shape[1], 4))
    current[:, :-1, :] = R.as_quat(R.from_euler('XYZ',
                                                data_total[i][:, :-1, :].
                                                reshape((data_total[i].shape[0] * (data_total[i].shape[1]-1), 3))))\
        .reshape(data_total[i].shape[0], data_total[i].shape[1]-1, 4)
    current[:, -1, :-1] = data_total[i][:,-1,:]
    local_skeleton = sku.rebuild_skeleton(current, skeleton[i])
    skeleton_joints.append(sku.move_to_globalspace(local_skeleton, t_pose)[:, :, :, -1])

np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / SKEL_FOLDER / SKELETON_DATA, var_name=skeleton_joints)
