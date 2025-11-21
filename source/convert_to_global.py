import yaml
import numpy as np
import transform as tr
from pathlib import Path
import logging
from tqdm import tqdm
import sys
import os

config = yaml.safe_load(open('params.yaml'))

logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)

# Folders
VERSION = config['version']
OUTPUTFOLDER = config['general']['output_folder']
SUBDIRECTORY = sys.argv[1]
DATAFOLDER = config['general']['data_folder']
GLOBAL_DIRECTORY = config['convert_to_global']['folder']

# Inputs
DATA = sys.argv[2]
F_TOTAL = sys.argv[3]

# Outputs
DATA_GLOBAL = sys.argv[4]

if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / GLOBAL_DIRECTORY):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / GLOBAL_DIRECTORY)

data_total = []

data_total = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATA, allow_pickle=True)['var_name']
F_total = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / F_TOTAL, allow_pickle=True)['var_name']

data_global = []

for i in tqdm(range(len(data_total))):
    data_global.append(tr.transform_from_local(F_total[i], data_total[i]))
logging.info(f'convert to global done')

np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / GLOBAL_DIRECTORY / DATA_GLOBAL, var_name=data_global)