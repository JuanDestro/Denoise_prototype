import numpy as np
from loader import Loader
from tqdm import tqdm
import logging
import yaml
import os
from pathlib import Path
import sys

if len(sys.argv) < 2:
    raise Exception('Error', 'Need to specify mode folder')

config = yaml.safe_load(open('params.yaml'))

VERSION = config['version']
OUTPUTFOLDER = config['general']['output_folder']
PIPELINE = sys.argv[1]
DATAFOLDER = config['general']['data_folder']

TPOSE_C3D = config['database']['t_pose_markers']
TPOSE_BVH = config['database']['t_pose_joints']

CHECKOUTPUT = config['check']['output_folder']
LOGFILE = config['check']['logs']
TESTSFILE = config['check']['tests']

BVH_DIR = Path.cwd()/config['database']['joints']
C3D_CLEAN_DIR = Path.cwd()/config['database']['clean_markers']
C3D_UNCLEAN_DIR = Path.cwd()/config['database']['unclean_markers']

# make needed directories
if not os.path.isdir(Path.cwd() / OUTPUTFOLDER):
    os.mkdir(Path.cwd() / OUTPUTFOLDER)
if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION):
    os.mkdir(Path.cwd()/OUTPUTFOLDER/VERSION)
if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / PIPELINE):
    os.mkdir(Path.cwd()/OUTPUTFOLDER/VERSION/PIPELINE)
if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / PIPELINE / DATAFOLDER):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / PIPELINE / DATAFOLDER)
if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / PIPELINE / DATAFOLDER / CHECKOUTPUT):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / PIPELINE / DATAFOLDER / CHECKOUTPUT)

logging.basicConfig(filename=Path.cwd()/OUTPUTFOLDER/VERSION/PIPELINE/DATAFOLDER/CHECKOUTPUT/LOGFILE,
                    filemode='w', format='%(asctime)s - %(message)s', level=logging.INFO)


def make_list_files(folder, fmt):
    return [os.path.join(folder,f) for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)) and f.endswith(fmt)]


CLEAN_BVH_LIST = make_list_files(BVH_DIR, '.bvh')
CLEAN_C3D_LIST = make_list_files(C3D_CLEAN_DIR, '.c3d')
UNCLEAN_C3D_LIST = make_list_files(C3D_UNCLEAN_DIR, '.c3d')

CLEAN_BVH_LIST.sort()
CLEAN_C3D_LIST.sort()
UNCLEAN_C3D_LIST.sort()

def check_sameframes_bvh_c3d(joints_trans, markers, name):

    passed_test = True
    if joints_trans.shape[0] != markers.shape[0]:
        logging.info(f'Warning: The number frames in {name} and bvh are different')
        passed_test = False
    return passed_test


def check_sameframes_c3d_clean_unclean(markers_clean, markers_unclean):

    passed_test = True
    if markers_clean.shape[0] != markers_unclean.shape[0]:
        logging.info(f'Warning: The number frames in markers clean and unclean are different')
        passed_test = False
    return passed_test


def check_labels(names_t, names_n, marker_set):

    passed_test = True
    if len(names_t) == len(names_n):
        bad_names = np.where(names_t != names_n)[0]
        if bad_names.shape[0] > 0:
            logging.info(f'Warning: The label in {marker_set} {str(names_t[bad_names])} do not match with {str(names_n[bad_names])}')
            passed_test = False
    else:
        logging.info(f'Warning: The number labels in {marker_set} do not match with T-Pose')
        passed_test = False

    return passed_test


def file_checker(clean_bvh_file, clean_c3d_file, unclean_c3d_file, names_joints_t, names_t):
    # n C3D clean
    n_poses = Loader()
    n_poses.import_cloud(clean_c3d_file, [0.1, 0.1, 0.1])
    markers_clean = n_poses.markers
    names_n = n_poses.labels
    # n BVH clean
    n_poses.import_skeleton(clean_bvh_file, 1)
    joints_trans = n_poses.skeleton_transformations
    names_joints_n = list(n_poses.motion.skel.index_joint.keys())
    # n C3D unclean
    n_poses_unclean = Loader()
    n_poses_unclean.import_cloud(unclean_c3d_file, [0.1, 0.1, 0.1])
    markers_unclean = n_poses_unclean.markers
    names_unclean = n_poses_unclean.labels

    # Running all tests
    tests = [check_sameframes_bvh_c3d(joints_trans, markers_clean, 'clean markers')]
    tests.append(check_sameframes_bvh_c3d(joints_trans, markers_unclean, 'unclean markers'))
    tests.append(check_sameframes_c3d_clean_unclean(markers_clean, markers_unclean))
    tests.append(check_labels(names_t, names_n, 'clean markers'))
    tests.append(check_labels(names_t, names_unclean, 'unclean markers'))
    tests.append(check_labels(names_joints_t, names_joints_n, 'joints'))

    return tests.count(False) <= 0

t_pose = Loader()
t_pose.import_cloud(TPOSE_C3D, [0.1, 0.1, 0.1])
names_t = t_pose.labels
filename = 'labels.npz'
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / PIPELINE / DATAFOLDER / filename,
                    var_name=np.array(names_t))

t_poses_skel = Loader()
t_poses_skel.import_skeleton(TPOSE_BVH, 1)
names_joints_t = list(t_poses_skel.motion.skel.index_joint.keys())
filename = 'labels_joints.npz'
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / PIPELINE / DATAFOLDER / filename,
                var_name=np.array(names_joints_t))

tests = []
for i in tqdm(range(len(CLEAN_BVH_LIST))):
    tests.append(file_checker(CLEAN_BVH_LIST[i], CLEAN_C3D_LIST[i],UNCLEAN_C3D_LIST[i], names_joints_t, names_t))
    logging.info(f'Checked -> {CLEAN_BVH_LIST[i]}')

np.savez_compressed(Path.cwd()/OUTPUTFOLDER/VERSION/PIPELINE/DATAFOLDER/CHECKOUTPUT/TESTSFILE, var_name=np.array(tests))

if tests.count(False) > 0:
    raise Exception('error', 'bad data base')




