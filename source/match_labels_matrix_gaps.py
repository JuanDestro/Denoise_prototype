import os
import sys
from loader import Loader
import yaml
from pathlib import Path
import data_wrapper as dw
import numpy as np
from loader import Loader
from tqdm import tqdm
import logging

logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)

def make_list_files(folder, fmt):
    return [os.path.join(folder,f) for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)) and f.endswith(fmt)]

def insert_labels_markers_reorder(labels, markers, gaps):
    markers_total = []
    for i in range(len(markers)):
        logging.info(f'insert data -> {[i]}')
        markers_temp = []
        for n in range(markers[i].shape[0]):
            labels_markers = np.concatenate((np.vstack(labels[i]),markers[i][n],np.vstack(gaps[i][n])), axis=1)
            markers_temp.append(labels_markers[labels_markers[:, 0].argsort()])
        markers_temp = np.array(markers_temp)
        markers_total.append(markers_temp)
    markers_total = np.array(markers_total)
    return markers_total


TYPE_DATA = 'Unclean_Complicated'


PREPROCESSED_FOLDER="database_sawmill/Preprocessed_data_Complicated"

START = 0
END = 11

C3D_DIR = Path.cwd()/'database_sawmill'/str(TYPE_DATA)
C3D_LIST = make_list_files(C3D_DIR, '.c3d')
C3D_LIST.sort()
LIST_ANIMATIONS = C3D_LIST[START:END]
markers = np.load(str(Path.cwd() / PREPROCESSED_FOLDER / str('markers_'+str(TYPE_DATA)+'.npz')), allow_pickle=True)['var_name']
markers = markers[START:END]
gaps = np.load(str(Path.cwd() / PREPROCESSED_FOLDER / str('gaps_'+str(TYPE_DATA)+'.npz')), allow_pickle=True)['var_name']
gaps = gaps[START:END]
labels = np.load(str(Path.cwd() / PREPROCESSED_FOLDER / str('labels_'+str(TYPE_DATA)+'.npz')), allow_pickle=True)['var_name']
labels =labels[START:END]

markers_all_info = insert_labels_markers_reorder(labels,markers,gaps)
for i in range(markers_all_info.shape[0]):
    logging.info(f'saving animation -> {[i]}')
    np.savez_compressed(Path.cwd() / PREPROCESSED_FOLDER / str(TYPE_DATA+'_markers_all_info') / str(os.path.basename(LIST_ANIMATIONS[i][0:-4])+'.npz'), var_name=markers_all_info[i])