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

data_local = []

for i in tqdm(range(len(data_total))):
    data_local.append(tr.transform_to_local(F_total[i], data_total[i]))
logging.info(f'convert to local done')
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / LOCAL_DIRECTORY / DATA_LOCAL, var_name=data_local)

