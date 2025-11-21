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
import pandas as pd

logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)

def make_list_files(folder, fmt):
    return [os.path.join(folder,f) for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)) and f.endswith(fmt)]

def split_animations_by_character_and_export(characters_used, list_animations, labels_markers_clean,labels_markers_unclean, number_markers, rates, layout):
    export_markers = Loader()
    for i in range(len(list_animations)):
        logging.info(f'named -> {list_animations[i]}')
        if(labels_markers_clean[i][0].shape[0]!=0):
            clean_scale = 1
            unclean_scale = 1
            for parts in range(labels_markers_clean[i].shape[0]):
                #characters_used[i].append('Rob')
                #characters_used[i].append('Rob_PM')
                #characters_used[i].append('Rob_PM_2')
                for character in characters_used[i]:
                    #character = labels_markers_clean[i][parts][0, 0, 0][0:np.char.rfind(labels_markers_clean[i][parts][0, 0, 0], '_')]
                    filter = ~np.char.find(labels_markers_clean[i][parts], character).astype(bool)
                    if np.any(filter):

                        animation_complete_clean = np.copy(labels_markers_clean[i][parts])
                        animation_complete_clean[:, :, 0] = filter[:, :, 0]
                        animation_filtered_clean = animation_complete_clean[animation_complete_clean[:,:,0]=='True']
                        animation_filtered_clean = np.reshape(animation_filtered_clean, ((int(animation_filtered_clean.shape[0]/number_markers),number_markers,animation_filtered_clean.shape[1])))
                        '''end_frame = find_first_gap(animation_filtered_clean[:,:,5].astype(float).astype(int).astype(bool))
                        if end_frame==0:
                            print('skipped')
                            break;'''

                        animation_complete_unclean = np.copy(labels_markers_unclean[i][parts])
                        animation_complete_unclean[:, :, 0] = filter[:, :, 0]
                        animation_filtered_unclean = animation_complete_unclean[animation_complete_unclean[:, :, 0] == 'True']
                        animation_filtered_unclean = np.reshape(animation_filtered_unclean, ((
                        int(animation_filtered_unclean.shape[0] / number_markers), number_markers,
                        animation_filtered_unclean.shape[1])))

                        animation_filtered_clean = animation_filtered_clean[:,:,1:5].astype(float)
                        gaps_filtered_unclean = animation_filtered_unclean[:, :, 5].astype(float)
                        gaps_filtered_unclean= gaps_filtered_unclean.T
                        gaps_filtered_unclean = np.hstack((gaps_filtered_unclean, np.tile(gaps_filtered_unclean[:, [-1]], 1)))
                        animation_filtered_unclean = animation_filtered_unclean[:, :, 1:5].astype(float)

                        character = character.replace('_', '')
                        filename_clean = character+'_'+os.path.basename(list_animations[i])[0:-4]+'_'+str(parts)+'_'+'Clean'+'.c3d'
                        filename_unclean = character+'_'+os.path.basename(list_animations[i])[0:-4]+'_'+str(parts)+'_'+'Unclean'+'.c3d'
                        filename_gaps_unclean = character + '_' + os.path.basename(list_animations[i])[
                                                             0:-4]+'_'+str(parts) + '_' + 'Gaps' + '.csv'
                        positionHeadTop_clean = animation_filtered_clean[:,6]
                        positionBackTop_clean = animation_filtered_clean[:,2]
                        positionHeadTop_unclean = animation_filtered_unclean[:,6]
                        positionHeadTop_unclean = positionHeadTop_unclean[~np.isnan(positionHeadTop_unclean)]
                        positionHeadTop_unclean = np.reshape(positionHeadTop_unclean, (int(positionHeadTop_unclean.shape[0]/4),4))
                        positionBackTop_unclean = animation_filtered_unclean[:,2]
                        positionBackTop_unclean = positionBackTop_unclean[~np.isnan(positionBackTop_unclean)]
                        positionBackTop_unclean = np.reshape(positionBackTop_unclean,
                                                             (int(positionBackTop_unclean.shape[0] / 4), 4))

                        dist_ref_clean = np.linalg.norm(np.mean(positionHeadTop_clean)-np.mean(positionBackTop_clean))
                        dist_ref_unclean = np.linalg.norm(np.mean(positionHeadTop_unclean)-np.mean(positionBackTop_unclean))
                        if(dist_ref_clean > 2):
                            clean_scale= 0.001
                            print(str('this clean animation changed its scale-->' + LIST_ANIMATIONS[i]))
                        if (dist_ref_unclean > 2):
                            unclean_scale = 0.001
                            print(str('this unclean animation changed its scale-->' + LIST_ANIMATIONS[i]))
                        layout = np.array(layout)
                        export_markers.export_cloud(animation_filtered_clean, str(Path.cwd() / EXPORT_FOLDER /'Clean'/ filename_clean), [1000*clean_scale, 1000*clean_scale, 1000*clean_scale],
                                                rates[i][0], layout)
                        export_markers.export_cloud(animation_filtered_unclean,
                                                    str(Path.cwd() / EXPORT_FOLDER / 'Unclean' / filename_unclean), [1000*unclean_scale, 1000*unclean_scale, 1000*unclean_scale],
                                                    rates[i][0], layout)
                        np.savetxt( str(Path.cwd() / EXPORT_FOLDER / 'Gaps' / filename_gaps_unclean), gaps_filtered_unclean, delimiter=',')
                        logging.info(f'finished -> {[i]}')
        else:
            logging.info(f'skipping -> {list_animations[i]}')

PREPROCESSED_FOLDER = "database_sawmill/Preprocessed_data_Complicated"
EXPORT_FOLDER="database_sawmill/Reexport"
LAYOUT = ['BackLeft', 'BackRight', 'BackTop', 'Chest', 'HeadFront', 'HeadSide', 'HeadTop', 'LAnkleOut', 'LElbowOut', 'LHandOut', 'LHeel', 'LKneeOut', 'LShin', 'LShoulderBack', 'LShoulderTop', 'LThigh', 'LToeIn', 'LToeOut', 'LToeTip', 'LUArmHigh', 'LWristIn', 'LWristOut', 'RAnkleOut', 'RElbowOut', 'RHandOut', 'RHeel', 'RKneeOut', 'RShin', 'RShoulderBack', 'RShoulderTop', 'RThigh', 'RToeIn', 'RToeOut', 'RToeTip', 'RUArmHigh', 'RWristIn', 'RWristOut', 'WaistLBack', 'WaistLFront', 'WaistRBack', 'WaistRFront']
START = 0
END = 11
CLEAN_NPZ_DIR = Path.cwd()/'database_sawmill'/'Preprocessed_data_Complicated'/'Clean_Complicated_markers_cut'
CLEAN_NPZ_LIST = make_list_files(CLEAN_NPZ_DIR, '.npz')
CLEAN_NPZ_LIST.sort()
CLEAN_NPZ_LIST = CLEAN_NPZ_LIST[START:END]
UNCLEAN_NPZ_DIR = Path.cwd()/'database_sawmill'/'Preprocessed_data_Complicated'/'Unclean_Complicated_markers_cut'
UNCLEAN_NPZ_LIST = make_list_files(UNCLEAN_NPZ_DIR, '.npz')
UNCLEAN_NPZ_LIST.sort()
UNCLEAN_NPZ_LIST= UNCLEAN_NPZ_LIST[START:END]
TYPE_DATA = 'Clean_Complicated'
#C3D_DIR = Path.cwd()/'database_sawmill'/str(TYPE_DATA)
C3D_DIR = Path.cwd()/'database_sawmill'/'Preprocessed_data_Complicated'/'Clean_Complicated_markers_cut'
LIST_ANIMATIONS = make_list_files(C3D_DIR, '.npz')
LIST_ANIMATIONS.sort()
LIST_ANIMATIONS = LIST_ANIMATIONS[START:END]


clean_markers_total = []
unclean_markers_total = []
for npz in range(len(CLEAN_NPZ_LIST)):
    clean_markers = np.load(CLEAN_NPZ_LIST[npz], allow_pickle=True)['var_name']
    unclean_markers = np.load(UNCLEAN_NPZ_LIST[npz], allow_pickle=True)['var_name']
    clean_markers_total.append(clean_markers)
    unclean_markers_total.append(unclean_markers)

CHARACTER_USED = np.load(str(Path.cwd() / PREPROCESSED_FOLDER / str('character_used_Clean_Complicated.npz')), allow_pickle=True)['var_name']
RATES = np.load(str(Path.cwd() / PREPROCESSED_FOLDER / str('rates_Clean_Complicated.npz')), allow_pickle=True)['var_name']


split_animations_by_character_and_export(CHARACTER_USED, LIST_ANIMATIONS, clean_markers_total,unclean_markers_total, len(LAYOUT), RATES, LAYOUT)