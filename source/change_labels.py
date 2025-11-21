import numpy as np
import yaml
from pathlib import Path
from tqdm import tqdm
import os
import sys
from loader import Loader
import logging
import data_wrapper as dw

def make_list_files(folder, fmt):
    return [os.path.join(folder,f) for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)) and f.endswith(fmt)]

def get_character_list(file_list):
    character_list = [os.path.basename(file)[0:-4] for file in file_list]
    character_list.sort()
    return character_list

C3D_DIR = Path.cwd()/"database_gearbox/C3D"
C3D_LIST = make_list_files(C3D_DIR, '.c3d')
C3D_LIST.sort()

characters_import = get_character_list(C3D_LIST)
markers, rates, gaps, labels = dw.get_markers(C3D_LIST, characters_import, organize_by_animation=True)

labels_models = ['HeadTop', 'HeadFront',
              'HeadSide', 'BackTop',
              'BackLeft', 'BackRight',
              'Chest', 'LShoulderTop',
              'LShoulderBack', 'LUArmHigh', 'LElbowOut',
              'LWristIn', 'LWristOut',
               'LHandOut',
              'RShoulderTop', 'RShoulderBack','RUArmHigh',
              'RElbowOut', 'RWristIn',
              'RWristOut',
              'RHandOut', 'WaistLFront',
              'WaistLBack', 'WaistRFront',
              'WaistRBack','LThigh', 'LKneeOut',
              'LShin',
              'LAnkleOut', 'LHeel',
              'LToeOut', 'LToeIn',
              'LToeTip','RThigh', 'RKneeOut',
              'RShin',
              'RAnkleOut', 'RHeel',
              'RToeOut', 'RToeIn',
              'RToeTip']
labels_to_find=['TMJ:ARIEL', 'TMJ:RFHD', 'TMJ:RBHD', 'TMJ:C7', 'TMJ:LT10', 'TMJ:RT10', 'TMJ:STRN', 'TMJ:LTSH', 'TMJ:LBSH', 'TMJ:LUPA', 'TMJ:LELB', 'TMJ:LIWR', 'TMJ:LOWR', 'TMJ:LOHAND', 'TMJ:RTSH', 'TMJ:RBSH', 'TMJ:RUPA', 'TMJ:RELB', 'TMJ:RIWR', 'TMJ:ROWR', 'TMJ:ROHAND', 'TMJ:LFWT', 'TMJ:LBWT', 'TMJ:RFWT', 'TMJ:RBWT', 'TMJ:LTHI', 'TMJ:LKNE', 'TMJ:LSHN', 'TMJ:LANK', 'TMJ:LHEL', 'TMJ:LMT5', 'TMJ:LMT1', 'TMJ:LTOE', 'TMJ:RTHI', 'TMJ:RKNE', 'TMJ:RSHN', 'TMJ:RANK', 'TMJ:RHEL', 'TMJ:RMT5', 'TMJ:RMT1', 'TMJ:RTOE']
for l in range(len(labels)):
    for lf in range(len(labels_to_find)):
        labels[l][labels[l].index(labels_to_find[lf])]='TMJ:'+labels_models[lf]



count=0
for m in range(len(C3D_LIST)):
    count = count+markers[m].shape[0]
'''
for l in range(len(labels)):
    labels[l] = list(map(lambda x: x.replace('RThighFront', 'RThigh'), labels[l]))
    labels[l] = list(map(lambda x: x.replace('LThighFront', 'LThigh'), labels[l]))
    labels[l]=np.asarray(labels[l])'''
labels = np.asarray(labels)
for i in range(len(C3D_LIST)):
    export_markers = Loader()
    export_markers.export_cloud(markers[i],C3D_LIST[i], [1, 1, 1], 120, np.asarray(labels[i]))