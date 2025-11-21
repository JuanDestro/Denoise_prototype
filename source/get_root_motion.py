import numpy as np
import yaml
from loader import Loader
from pathlib import Path
import logging
from tqdm import tqdm
import sys
import rigid_body_fitting as rbf

config = yaml.safe_load(open('params.yaml'))

logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)

# Folders
VERSION = config['version']
OUTPUTFOLDER = config['general']['output_folder']
SUBDIRECTORY = sys.argv[1]
DATAFOLDER = config['general']['data_folder']

# inputs
TPOSE_C3D = config['database']['t_pose_markers']
TPOSE_BVH = config['database']['t_pose_joints']
RIGID_BODY = sys.argv[2]
MARKERS = sys.argv[3]
ROOTMOTION_SRC = sys.argv[4]

# outputs
F_TOTAL = config['get_root_motion']['F']


# T-pose in BVH
t_poses_skel = Loader()
t_poses_skel.import_skeleton(TPOSE_BVH, 1)
joints_T = t_poses_skel.skeleton_transformations

# T-pose in C3D
t_pose = Loader()
t_pose.import_cloud(TPOSE_C3D, [0.1, 0.1, 0.1])
markers_T = t_pose.markers

markers = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / MARKERS, allow_pickle=True)['var_name']
rigid_body = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / ROOTMOTION_SRC / DATAFOLDER / RIGID_BODY, allow_pickle=True)['var_name']
ones = np.ones((6, 1))
rigid_body = np.hstack((rigid_body, ones))


F_total = []
for i in tqdm(range(len(markers))):
    F = np.zeros((markers[i].shape[0], 4, 4))
    for frame in range(markers[i].shape[0]):
        F[frame] = rbf.rigid_body_fitting(rigid_body, markers[i][frame, 36:42, :])
    F_total.append(F)

np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / F_TOTAL, var_name=F_total)
