import os
import sys
import numpy as np
import yaml
from pathlib import Path
import logging
import data_wrapper as dw


config = yaml.safe_load(open('params.yaml'))
logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)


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

# Inputs
C3D_UNCLEAN_DIR = Path.cwd()/sys.argv[2]
CSV_DIR = Path.cwd()/sys.argv[3]
GAPS_DIR = Path.cwd()/sys.argv[4]
RIGIDS_FILE = config['database']['marker_groups']

# Outputs
CHARACTERS = config['generate_data']['characters']
MARKERS_UNCLEAN_TOTAL = config['generate_data']['unclean_markers']
GAPS = config['generate_data']['gaps']
WEIGHTS = config['generate_data']['marker_weights']
MGROUPS = config['generate_data']['marker_groups']
RIGIDS = config['generate_data']['rigid_bodies']

CSV_LIST = make_list_files(CSV_DIR, '.csv')
C3D_UNCLEAN_LIST = make_list_files(C3D_UNCLEAN_DIR, '.c3d')
GAPS_LIST = make_list_files(GAPS_DIR, '.csv')

CSV_LIST.sort()
C3D_UNCLEAN_LIST.sort()
GAPS_LIST.sort()

# set up folders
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

characters = get_character_list(C3D_UNCLEAN_LIST)
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / CHARACTERS, var_name=characters)

markers, ds = dw.get_markers(C3D_UNCLEAN_LIST, characters)
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / MARKERS_UNCLEAN_TOTAL,
                    var_name=markers)
num_markers = markers[0].shape[1]
for i in range(len(ds)):
    filename = D_DATA_FOLDER + '_' + characters[i] + '.npz'
    np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / DS_FOLDER /
                        D_DATA_FOLDER / filename, var_name=ds[i])
markers, ds = None, None


z = dw.get_markers_configuration(CSV_LIST, C3D_UNCLEAN_LIST, characters)
for i in range(len(z)):
    filename = Z_FOLDER + '_' + characters[i] + '.npz'
    np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / Z_FOLDER /
                        filename, var_name=z[i])

w = dw.get_marker_weights()
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / WEIGHTS, var_name=w)

gaps = dw.get_marker_gaps(GAPS_LIST, characters)
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / GAPS, var_name=gaps)

marker_groups = dw.get_rigid_body_groups(Path.cwd() / RIGIDS_FILE, num_markers)
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / MGROUPS, var_name=marker_groups)

rigids = dw.get_rigid_bodies(num_markers)
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / RIGIDS, var_name=rigids)