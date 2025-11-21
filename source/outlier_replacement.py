import numpy as np
from pathlib import Path
import logging
from tqdm import tqdm
import yaml
import os
import sys

# script to replace outliers with markers, commonly the result of the nn inference would be used for replacement
config = yaml.safe_load(open('params.yaml'))

logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)

# Folders
VERSION = config['version']
OUTPUTFOLDER = config['general']['output_folder']
SUBDIRECTORY = sys.argv[1]
DATAFOLDER = config['general']['data_folder']
REPLACEMENT_FOLDER = config['outlier_replacement']['folder']


# Inputs
CHARACTERS = sys.argv[2]
MARKERS_TOTAL = sys.argv[3]
OUTLIERS = sys.argv[4]
TARGET = sys.argv[5]

# Outputs
REPLACED_MARKERS= config['outlier_replacement']['markers']

if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / REPLACEMENT_FOLDER):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / REPLACEMENT_FOLDER)


characters = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / CHARACTERS, allow_pickle=True)['var_name']
markers = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / MARKERS_TOTAL, allow_pickle=True)['var_name']
outliers = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / OUTLIERS, allow_pickle=True)['var_name']
targets = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / TARGET, allow_pickle=True)['var_name']

for i in tqdm(range(len(characters))):
    logging.info(f'replacing outliers -> {characters[i]}')
    current_outliers = outliers[i]
    for frame in range(current_outliers.shape[0]):
        outlier_markers = np.where(current_outliers[frame])[0]
        if outlier_markers.shape[0] > 0:
            markers[i][frame, outlier_markers] = targets[i][frame, outlier_markers]

np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / REPLACEMENT_FOLDER / REPLACED_MARKERS, var_name=markers)





