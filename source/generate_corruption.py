import numpy as np
import os
import logging
from pathlib import Path
import yaml
from tqdm import tqdm
import sys

config = yaml.safe_load(open('params.yaml'))

def corrupt_function(markers_frame, sigma_o, sigma_s, beta):
    sigma_o_normal = sigma_o
    sigma_s_normal = sigma_s
    alpha_o = np.random.normal(0, sigma_o_normal, 1)
    alpha_s = np.random.normal(0, sigma_s_normal, 1)
    min_alpha_o = min(abs(alpha_o), 2 * sigma_o_normal)
    min_alpha_s = min(abs(alpha_s), 2 * sigma_s_normal)
    x_o = np.random.binomial(1, min_alpha_o, [markers_frame.shape[0], markers_frame.shape[1]])[:, :, np.newaxis]
    x_s = np.random.binomial(1, min_alpha_s, [markers_frame.shape[0], markers_frame.shape[1]])[:, :, np.newaxis]
    x_v = np.random.uniform(-beta, beta, size=(markers_frame.shape[0], markers_frame.shape[1], 3))
    corrupt_markers = (markers_frame+(x_s*x_v))*(1-x_o)
    return corrupt_markers

logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)

markers = np.load('C:/PythonScripts/ProjectDenoise/denoise/processed_data/6_set/train/data/clean_markers.npz', allow_pickle=True)['var_name']

# Folders
VERSION = config['version']
OUTPUTFOLDER = config['general']['output_folder']
SUBDIRECTORY = sys.argv[1]
DATAFOLDER = config['general']['data_folder']
LOCAL_DIRECTORY = config['convert_to_local']['folder']

# Inputs
DATA = sys.argv[2]


for i in range(markers.shape[0]):
    markers[i][:, :, 0:3] = corrupt_function(markers[i][:, :, 0:3], 0.1, 0.1, 10)



np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / 'another_markers.npz', var_name=markers)
print (markers.shape[0])