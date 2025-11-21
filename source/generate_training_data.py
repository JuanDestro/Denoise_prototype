import os
import sys

import yaml
from pathlib import Path
import logging
import data_wrapper as dw
import numpy as np


config = yaml.safe_load(open('params.yaml'))
logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)

if len(sys.argv) < 6:
    raise Exception('Error', 'generate_training_data.py needs 3 arguments')


def make_list_files(folder, fmt):
    return [os.path.join(folder,f) for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)) and f.endswith(fmt)]


def get_character_list(file_list):
    character_list = [os.path.basename(file)[0:3] for file in file_list]
    character_list = list(set(character_list))
    character_list.sort()
    return character_list


# Folders
VERSION = config['version']
OUTPUTFOLDER = config['general']['output_folder']
SUBDIRECTORY = sys.argv[1]
DATAFOLDER = config['general']['data_folder']
DS_FOLDER = config['generate_data']['ds_folder']
Z_FOLDER = config['generate_data']['z_folder']
D_DATA_FOLDER = config['generate_data']['d_data_folder']
D_REFERENCE_FOLDER = config['generate_data']['d_reference_folder']

# Inputs
C3D_CLEAN_DIR = Path.cwd()/sys.argv[2]
C3D_UNCLEAN_DIR = Path.cwd()/sys.argv[3]
BVH_DIR = Path.cwd()/sys.argv[4]
CSV_DIR = Path.cwd()/sys.argv[5]
RIGIDS_FILE = config['database']['marker_groups']

# Outputs
JOINTS_TOTAL = config['generate_data']['joints']
LOCAL_JOINTS_TOTAL = config['generate_data']['local_joints']
CHARACTERS = config['generate_data']['characters']
MARKERS_CLEAN_TOTAL = config['generate_data']['clean_markers']
MARKERS_UNCLEAN_TOTAL = config['generate_data']['unclean_markers']
GAPS_CLEAN_TOTAL = config['generate_data']['clean_gaps']
GAPS_UNCLEAN_TOTAL = config['generate_data']['unclean_gaps']
TOPOLOGY = config['generate_data']['topology']
OFFSETS_TOTAL = config['generate_data']['offsets']
WEIGHTS = config['generate_data']['marker_weights']
MGROUPS = config['generate_data']['marker_groups']
RIGIDS = config['generate_data']['rigid_bodies']

BVH_LIST = make_list_files(BVH_DIR, '.bvh')
CSV_LIST = make_list_files(CSV_DIR, '.csv')

C3D_CLEAN_LIST = make_list_files(C3D_CLEAN_DIR, '.c3d')
C3D_UNCLEAN_LIST = make_list_files(C3D_UNCLEAN_DIR, '.c3d')

BVH_LIST.sort()
CSV_LIST.sort()
C3D_CLEAN_LIST.sort()
C3D_UNCLEAN_LIST.sort()

# set up folders
if not os.path.isdir(Path.cwd() / OUTPUTFOLDER):
    os.mkdir(Path.cwd() / OUTPUTFOLDER)
if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION)
if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY)
if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER)
if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / Z_FOLDER):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / Z_FOLDER)
if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / DS_FOLDER):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / DS_FOLDER)
if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / DS_FOLDER / D_DATA_FOLDER):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / DS_FOLDER / D_DATA_FOLDER)
if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / DS_FOLDER / D_REFERENCE_FOLDER):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / DS_FOLDER / D_REFERENCE_FOLDER)


characters = get_character_list(C3D_CLEAN_LIST)
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / CHARACTERS, var_name=characters)

topology = dw.get_topology(BVH_LIST[0])
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / TOPOLOGY,
                    var_name=topology)

markers, ds, gaps = dw.get_markers(C3D_CLEAN_LIST, characters)
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / MARKERS_CLEAN_TOTAL,
                    var_name=markers)
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / GAPS_CLEAN_TOTAL,
                    var_name=gaps)
num_markers = markers[0].shape[1]
for i in range(len(ds)):
    filename = D_REFERENCE_FOLDER + '_' + characters[i] + '.npz'
    np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / DS_FOLDER /
                        D_REFERENCE_FOLDER / filename, var_name=ds[i])
markers, ds, gaps = None, None, None


markers, ds, gaps = dw.get_markers(C3D_UNCLEAN_LIST, characters)
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / MARKERS_UNCLEAN_TOTAL,
                    var_name=markers)
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / GAPS_UNCLEAN_TOTAL,
                    var_name=gaps)
for i in range(len(ds)):
    filename = D_DATA_FOLDER + '_' + characters[i] + '.npz'
    np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / DS_FOLDER /
                        D_DATA_FOLDER / filename, var_name=ds[i])
markers, ds, gaps = None, None, None


global_joints, local_joints, joints_offsets = dw.get_joints(BVH_LIST, characters)
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / JOINTS_TOTAL,
                    var_name=global_joints)
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / LOCAL_JOINTS_TOTAL,
                    var_name=local_joints)
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / OFFSETS_TOTAL,
                    var_name=joints_offsets)


global_joints, local_joints, joints_offsets = None, None, None


z = dw.get_markers_configuration(CSV_LIST, C3D_CLEAN_LIST, characters)
for i in range(len(z)):
    filename = Z_FOLDER + '_' + characters[i] + '.npz'
    np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / Z_FOLDER /
                        filename, var_name=z[i])
z = None

w = dw.get_marker_weights()
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / WEIGHTS, var_name=w)

marker_groups = dw.get_rigid_body_groups(Path.cwd() / RIGIDS_FILE, num_markers)
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / MGROUPS, var_name=marker_groups)

rigids = dw.get_rigid_bodies(num_markers)
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / RIGIDS, var_name=rigids)