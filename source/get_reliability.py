import numpy as np
from pathlib import Path
import os
import logging
from tqdm import tqdm
import yaml
import sys

with open('params.yaml') as config_f:
    config = yaml.load(config_f, Loader=yaml.FullLoader)

logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)

OUTPUTFOLDER = config['output_folder']
VERSION = config['version']
MARKERS_CLEAN_TOTAL = config['local_reference_new']['input_markers_clean']
MARKERS_UNCLEAN_TOTAL = config['local_reference_new']['input_markers_unclean']
CHARACTERS = config['local_reference_new']['input_characters']
P_TOTAL = config['local_reference_new']['output_P']

characters = np.load(Path.cwd()/OUTPUTFOLDER/VERSION/CHARACTERS, allow_pickle=True)['var_name']
markers_clean = np.load(Path.cwd()/OUTPUTFOLDER/VERSION/MARKERS_CLEAN_TOTAL, allow_pickle=True)['var_name']
markers_reference_clean =[]
for marker_clean in markers_clean:
    markers_reference_clean.append(marker_clean[:,36:42,:])

markers_unclean = np.load(Path.cwd()/OUTPUTFOLDER/VERSION/MARKERS_UNCLEAN_TOTAL, allow_pickle=True)['var_name']
markers_reference_unclean =[]
for marker_unclean in markers_unclean:
    markers_reference_unclean.append(marker_unclean[:, 36:42, :])

def get_p(markers_clean, markers_unclean):
    p =np.zeros((markers_clean.shape[0],markers_clean.shape[1]))
    for n in range(markers_clean.shape[0]):
        for m in range(markers_clean.shape[1]):
            di =10*(np.linalg.norm(markers_unclean[n,m]-markers_clean[n,m]))
            if(di<=50):
                p[n, m] = 1
            elif(50 < di and di < 300):
                p[n, m] = 1.2-0.004*di
            elif(di>=300):
                p[n, m] = 0
    return p

p_total =[]
for i in tqdm(range(len(characters))):
    p_total.append(get_p(markers_reference_clean[i],markers_reference_unclean[i]))
for n in p_total:
    p_mean = np.mean(n, axis=1)
    b = p_mean<0.8
    print(p_mean[b])


np.savez_compressed(Path.cwd()/OUTPUTFOLDER/VERSION/P_TOTAL, var_name=p_total)
