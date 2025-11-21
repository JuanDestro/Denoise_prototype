import numpy as np
import yaml
from pathlib import Path
from tqdm import tqdm
import os
import sys
from loader import Loader
import logging
import data_wrapper as dw
import pandas as pd
import difflib

def make_list_files(folder, fmt):
    return [os.path.join(folder,f) for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)) and f.endswith(fmt)]

def get_character_list(file_list):
    character_list = [os.path.basename(file)[0:-4] for file in file_list]
    character_list.sort()
    return character_list

def get_name_character_by_animation(labels):
    characters_total = []
    for l in range(len(labels)):
        characters = []
        character = ''
        for m in range(len(labels[l])):
            if character != labels[l][m][0:labels[l][m].find(":")]:
                character = labels[l][m][0:labels[l][m].find(":")]

                characters.append(character)
        characters_total.append(characters)
    return characters_total

def get_markers_configuration(file_list, character_list, labels_markers, labels_joint):


    z = [[] for i in range(len(character_list))]
    characters_used = [False for i in range(len(character_list))]
    current_z = np.zeros((1,len(labels_markers),(len(labels_joint)),3))
    for i in tqdm(range(len(file_list))):
        current_file = file_list[i].replace('_', '').lower()
        file_character = 'ActorA'#get_character_file(current_file)
        if file_character in character_list:
            logging.info(f'get_data -> {file_list[i]}')
            file_character = 'ActorA'#os.path.basename(file_list[i])[0:3]
            raw_csv = pd.read_csv(file_list)
            raw_csv=raw_csv.reindex(columns=["Constraints","x","z","y"])
            raw_csv["x"] *= -1

            for c in range(len(raw_csv)):
                name_constraint =raw_csv.loc[c,"Constraints"]
                split= name_constraint.split("___")
                name_marker=split[0]
                name_joint=split[1]
                current_z[:,labels_markers.index(name_marker),labels_joint.get(name_joint)]=np.array(raw_csv.iloc[c,1:])

            z[character_list.index(file_character)] = current_z
            characters_used[character_list.index(file_character)] = True

    if False in characters_used:
        logging.info(f'Error, actor {character_list[characters_used.index(False)]} not present in configurations')
        return []

    return z


def lbs(joints, weights, marker_configurations):
    x_lbs = np.zeros((joints.shape[0], marker_configurations.shape[0], 4))
    for n in range(joints.shape[0]):
        x_lbs_frame = []
        for m in range(marker_configurations.shape[0]):
            mult_y_z = []
            for j in range(joints.shape[1]):
                z_current = np.hstack((marker_configurations[m, j], [1]))
                mult_y_z.append(weights[m, j]*np.dot(joints[n, j], z_current))
            mult_y_z = np.vstack(mult_y_z)
            x_lbs_frame.append(np.sum(mult_y_z, axis=0))
        x_lbs_frame = np.vstack(x_lbs_frame)
        x_lbs[n] = x_lbs_frame
    return x_lbs



config = yaml.safe_load(open('params.yaml'))

# Folders
VERSION = config['version']
OUTPUTFOLDER = config['general']['output_folder']
#SUBDIRECTORY = sys.argv[1]
DATAFOLDER = config['general']['data_folder']
LBS_FOLDER = config['linear_blend_skinning']['folder']

# inputs
Z_FOLDER = config['generate_data']['z_folder']
WEIGHTS = config['generate_data']['marker_weights']
#JOINTS = sys.argv[2]
#CHARACTERS = sys.argv[3]
labels = ['JianhuiLi_ROM_20221011_8003_01:HeadTop', 'JianhuiLi_ROM_20221011_8003_01:HeadFront', 'JianhuiLi_ROM_20221011_8003_01:HeadSide', 'JianhuiLi_ROM_20221011_8003_01:BackTop', 'JianhuiLi_ROM_20221011_8003_01:BackLeft', 'JianhuiLi_ROM_20221011_8003_01:BackRight', 'JianhuiLi_ROM_20221011_8003_01:Chest', 'JianhuiLi_ROM_20221011_8003_01:LShoulderTop', 'JianhuiLi_ROM_20221011_8003_01:LShoulderBack', 'JianhuiLi_ROM_20221011_8003_01:LElbowOut', 'JianhuiLi_ROM_20221011_8003_01:LWristIn', 'JianhuiLi_ROM_20221011_8003_01:LWristOut', 'JianhuiLi_ROM_20221011_8003_01:LUArmHigh', 'JianhuiLi_ROM_20221011_8003_01:LHandOut', 'JianhuiLi_ROM_20221011_8003_01:RShoulderTop', 'JianhuiLi_ROM_20221011_8003_01:RShoulderBack', 'JianhuiLi_ROM_20221011_8003_01:RElbowOut', 'JianhuiLi_ROM_20221011_8003_01:RWristIn', 'JianhuiLi_ROM_20221011_8003_01:RWristOut', 'JianhuiLi_ROM_20221011_8003_01:RUArmHigh', 'JianhuiLi_ROM_20221011_8003_01:RHandOut', 'JianhuiLi_ROM_20221011_8003_01:WaistLFront', 'JianhuiLi_ROM_20221011_8003_01:WaistLBack', 'JianhuiLi_ROM_20221011_8003_01:WaistRFront', 'JianhuiLi_ROM_20221011_8003_01:WaistRBack', 'JianhuiLi_ROM_20221011_8003_01:LKneeOut', 'JianhuiLi_ROM_20221011_8003_01:LThighFront', 'JianhuiLi_ROM_20221011_8003_01:LShin', 'JianhuiLi_ROM_20221011_8003_01:LAnkleOut', 'JianhuiLi_ROM_20221011_8003_01:LHeel', 'JianhuiLi_ROM_20221011_8003_01:LToeOut', 'JianhuiLi_ROM_20221011_8003_01:LToeIn', 'JianhuiLi_ROM_20221011_8003_01:LToeTip', 'JianhuiLi_ROM_20221011_8003_01:RKneeOut', 'JianhuiLi_ROM_20221011_8003_01:RThighFront', 'JianhuiLi_ROM_20221011_8003_01:RShin', 'JianhuiLi_ROM_20221011_8003_01:RAnkleOut', 'JianhuiLi_ROM_20221011_8003_01:RHeel', 'JianhuiLi_ROM_20221011_8003_01:RToeOut', 'JianhuiLi_ROM_20221011_8003_01:RToeIn', 'JianhuiLi_ROM_20221011_8003_01:RToeTip']
labels = labels.sort()
labels=np.asarray(labels)
LBS = config['linear_blend_skinning']['markers']

'''if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / LBS_FOLDER):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / LBS_FOLDER)

characters = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / 'train' / DATAFOLDER / CHARACTERS, allow_pickle=True)['var_name']
w = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / 'train' / DATAFOLDER / WEIGHTS, allow_pickle=True)['var_name']
joints_data = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / JOINTS, allow_pickle=True)['var_name']'''
BVH_DIR = Path.cwd()/'database_ubisoft/TrackerX/qtm_bvh_reexported'
BVH_LIST = make_list_files(BVH_DIR, '.bvh')
BVH_LIST.sort()
BVH_LIST = BVH_LIST[91:101]
characters_import = get_character_list(BVH_LIST)
CSV_DIR=Path.cwd()/'database_ubisoft/TrackerX/CSV'
FILE_LIST= make_list_files(CSV_DIR, '.csv')
#markers_file_list=['F:/Python_projects/denoise/denoise/database_CMU/111_22.c3d']
character_list=['ActorA']

w = np.genfromtxt('F:/Python_projects/denoise/denoise/database_ubisoft/TrackerX/Weights.csv', delimiter=',')
w[0,0]=0
global_joints, local_joints, joints_offsets,labels_joints = dw.get_joints(BVH_LIST, characters_import, organize_by_animation=True)
'''for a in range(len(global_joints)):
    global_joints[a] = global_joints[a][:,2:67]'''
#z=get_markers_configuration(FILE_LIST, global_joints[0].shape[0], character_list)
joints_data = global_joints#np.load('F:/Python_projects/denoise/denoise/database_ubisoft/Retarget/3PointContactCrawls_003.npz', allow_pickle=True)['var_name']
x = []
labels = ['ARIEL', 'LFHD', 'LBHD', 'RFHD', 'RBHD', 'C7', 'T10', 'CLAV', 'STRN', 'LFSH', 'LBSH', 'LUPA', 'LELB',
          'LIEL', 'LFRM', 'LIWR', 'LOWR', 'LIHAND', 'LOHAND', 'RFSH', 'RBSH', 'RUPA', 'RELB', 'RIEL', 'RFRM',
          'RIWR', 'ROWR', 'RIHAND', 'ROHAND', 'LFWT', 'LMWT', 'LBWT', 'RFWT', 'RMWT', 'RBWT', 'LTHI', 'LKNE',
          'LKNI', 'LSHN', 'LANK', 'LHEL', 'LMT5', 'LMT1', 'LTOE', 'RTHI', 'RKNE', 'RKNI', 'RSHN', 'RANK',
          'RHEL', 'RMT5', 'RMT1', 'RTOE','LTHM3','LIDX3','LPNK3','RTHM3','RIDX3','RPNK3']
labels.sort()
z = get_markers_configuration(FILE_LIST[0], character_list, labels, labels_joints[0])
for i in tqdm(range(len(BVH_LIST))):
    #filename = Z_FOLDER + '_' + os.path.basename(characters[i]) + '.npz'
    #z = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / Z_FOLDER / filename, allow_pickle=True)['var_name']
    #z[i] = np.load('F:/Python_projects/denoise/denoise/database_CMU/offsets_CMU.npz', allow_pickle=True)['var_name']


    magnitud=np.sum(w, axis=1)
    w=w/magnitud[:,np.newaxis]

    x= lbs(joints_data[i], w, z[0][0])
    filename_animation = os.path.basename(BVH_LIST[i])[0:-4] + '.c3d'
    '''labels = ['HeadTop', 'HeadFront',
     'HeadSide', 'BackTop',
     'BackLeft', 'BackRight',
     'Chest', 'LShoulderTop',
     'LShoulderBack', 'LElbowOut',
     'LWristIn', 'LWristOut',
     'LUArmHigh', 'LHandOut',
     'RShoulderTop', 'RShoulderBack',
     'RElbowOut', 'RWristIn',
     'RWristOut', 'RUArmHigh',
     'RHandOut', 'WaistLFront',
     'WaistLBack', 'WaistRFront',
     'WaistRBack', 'LKneeOut',
     'LThighFront', 'LShin',
     'LAnkleOut', 'LHeel',
     'LToeOut', 'LToeIn',
     'LToeTip', 'RKneeOut',
     'RThighFront', 'RShin',
     'RAnkleOut', 'RHeel',
     'RToeOut', 'RToeIn',
     'RToeTip']'''

    labels.sort()
    labels = np.asarray(labels)
    export_markers = Loader()
    export_markers.export_cloud(x, str(Path.cwd() / 'database_ubisoft' / 'TrackerX'/'C3D_qualisys'/filename_animation),
                                [1, 1, 1], 120, labels)

print("fin")
