import numpy as np
import transform as tr
from pathlib import Path
import logging
from tqdm import tqdm
import yaml
import os
import sys
from numba import jit


def outlier_identifier(d_matrix, dmin, dmax, delta):
    drange = dmax - dmin
    detected = (d_matrix < (dmin - delta * drange)) | (d_matrix > (dmax + delta * drange))
    return d_matrix * detected

def apply_outlier_identifier(dremove, markers_unclean):
    markers_unclean_temp = np.copy(markers_unclean)
    while np.any(dremove):
        dremove_sum = np.sum(dremove, axis=0)
        index_max = np.argmax(dremove_sum, axis=0)
        markers_unclean_temp[index_max] = [0, 0, 0, 1]
        dremove[:, index_max] = 0
        dremove[index_max, :] = 0
    return markers_unclean_temp, dremove


def outlier_removal_paper(markers_unclean, dmin, dmax, dunclean, delta=1):
    drange = dmax-dmin
    dremove = np.zeros((dunclean.shape[0], dunclean.shape[1], dunclean.shape[2]))
    markers_unclean_temp = np.copy(markers_unclean)
    dremove = outlier_identifier(dunclean, dmin, dmax, delta)

    for n in range(dremove.shape[0]):
        markers_unclean_temp[n], dremove[n] = apply_outlier_identifier(dremove[n], markers_unclean_temp[n])

    return markers_unclean_temp

config = yaml.safe_load(open('params.yaml'))

logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)

# Folders
VERSION = config['version']
OUTPUTFOLDER = config['general']['output_folder']
SUBDIRECTORY = sys.argv[1]
DATAFOLDER = config['general']['data_folder']
DS_FOLDER = config['generate_data']['ds_folder']
OUTLIER_FOLDER = config['outlier_removal']['folder']


# Inputs
CHARACTERS = sys.argv[2]
MARKERS_TOTAL = sys.argv[3]
D_REFERENCE_FOLDER = sys.argv[4]
D_DATA_FOLDER = sys.argv[5]
D_REFERENCE_SRC = sys.argv[6]

# Outputs
MARKERS_TOTAL_OUTLIER = config['outlier_removal']['markers']

if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / OUTLIER_FOLDER):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / OUTLIER_FOLDER)

characters = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / CHARACTERS, allow_pickle=True)['var_name']
markers_total = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / MARKERS_TOTAL, allow_pickle=True)['var_name']

markers_total_outlier = []
for i in tqdm(range(len(markers_total))):

    logging.info(f'getting outliers -> {characters[i]}')
    filename = D_REFERENCE_FOLDER + '_' + os.path.basename(characters[i]) + '.npz'
    d_reference_total = np.load(
        Path.cwd() / OUTPUTFOLDER / VERSION / D_REFERENCE_SRC / DATAFOLDER / DS_FOLDER / D_REFERENCE_FOLDER / filename,
        allow_pickle=True)['var_name']
    dmin = tr.get_min_d(d_reference_total)
    dmax = tr.get_max_d(d_reference_total)

    filename = D_DATA_FOLDER+'_'+os.path.basename(characters[i])+'.npz'
    d_total = np.load(
        Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / DS_FOLDER / D_DATA_FOLDER / filename,
        allow_pickle=True)['var_name']
    markers_total_outlier.append(outlier_removal_paper(markers_total[i], dmin, dmax, d_total))


np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / OUTLIER_FOLDER / MARKERS_TOTAL_OUTLIER, var_name=markers_total_outlier)


