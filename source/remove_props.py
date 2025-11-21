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

def remove_props(markers_with_labels, layout, characters_used):
    for i in range(markers_with_labels.shape[0]):
        logging.info(f'remove prop from animation -> {[i]}')
        for n in range(markers_with_labels[i].shape[0]):
            for m in range(markers_with_labels[i].shape[1]):
                #characters_used[i].append('Rob')
                #characters_used[i].append('Rob_PM')
                #characters_used[i].append('Rob_PM_2')

                if not (markers_with_labels[i][n,m,0][markers_with_labels[i][n,m,0].rfind('_')+1:len(markers_with_labels[i][n,m,0])] in layout
                        and markers_with_labels[i][n,m,0][0:np.char.rfind(markers_with_labels[i][n,m,0], '_')] in characters_used[i]):
                    markers_with_labels[i][n, m, 0] = 'Remove'
        markers_with_labels_temp = markers_with_labels[i][markers_with_labels[i][:, :, 0] != 'Remove']
        markers_with_labels[i] = np.reshape(markers_with_labels_temp, ((markers_with_labels[i].shape[0], int(markers_with_labels_temp.shape[0] / markers_with_labels[i].shape[0]), markers_with_labels[i].shape[2])))
    return markers_with_labels

START = 0
END = 11

TYPE_DATA = 'Unclean_Complicated'
NPZ_DIR = Path.cwd()/'database_sawmill'/'Preprocessed_data_Complicated'/str(TYPE_DATA+'_markers_all_info')
NPZ_LIST = make_list_files(NPZ_DIR, '.npz')
NPZ_LIST.sort()
NPZ_LIST = NPZ_LIST[START:END]
PREPROCESSED_FOLDER = "database_sawmill/Preprocessed_data_Complicated"
LAYOUT = ['BackLeft', 'BackRight', 'BackTop', 'Chest', 'HeadFront', 'HeadSide', 'HeadTop', 'LAnkleOut', 'LElbowOut', 'LHandOut', 'LHeel', 'LKneeOut', 'LShin', 'LShoulderBack', 'LShoulderTop', 'LThigh', 'LToeIn', 'LToeOut', 'LToeTip', 'LUArmHigh', 'LWristIn', 'LWristOut', 'RAnkleOut', 'RElbowOut', 'RHandOut', 'RHeel', 'RKneeOut', 'RShin', 'RShoulderBack', 'RShoulderTop', 'RThigh', 'RToeIn', 'RToeOut', 'RToeTip', 'RUArmHigh', 'RWristIn', 'RWristOut', 'WaistLBack', 'WaistLFront', 'WaistRBack', 'WaistRFront']

markers_all_info_total = []
for npz in range(len(NPZ_LIST)):
    markers_all_info = np.load(NPZ_LIST[npz], allow_pickle=True)['var_name']
    markers_all_info_total.append(markers_all_info)

markers_all_info_total = np.asarray(markers_all_info_total)
CHARACTER_USED = np.load(str(Path.cwd() / PREPROCESSED_FOLDER / str('character_used_Unclean_Complicated.npz')), allow_pickle=True)['var_name']
CHARACTER_USED = CHARACTER_USED[START:END]
C3D_DIR = Path.cwd()/'database_sawmill'/str(TYPE_DATA)
C3D_LIST = make_list_files(C3D_DIR, '.c3d')
C3D_LIST.sort()
LIST_ANIMATIONS = C3D_LIST[START:END]


markers_without_props = remove_props(markers_all_info_total, LAYOUT, CHARACTER_USED)


for i in range(markers_without_props.shape[0]):
    logging.info(f'saving animation -> {[i]}')
    np.savez_compressed(Path.cwd() / PREPROCESSED_FOLDER / str(TYPE_DATA+'_markers_without_props') / str(os.path.basename(LIST_ANIMATIONS[i][0:-4])+'.npz'), var_name=markers_without_props[i])