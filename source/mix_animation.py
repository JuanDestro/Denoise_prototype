import os
import sys
from loader import Loader
from pathlib import Path
import data_wrapper as dw
import numpy as np
from loader import Loader
from tqdm import tqdm
import logging
import random

logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)

def make_list_files(folder, fmt):
    return [os.path.join(folder,f) for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)) and f.endswith(fmt)]

def get_character_list(file_list):
    character_list = [os.path.basename(file)[0:-4] for file in file_list]
    character_list.sort()
    return character_list

def get_labels(file_list):
    file_loader = Loader()
    labels_total = []
    for i in tqdm(range(len(file_list))):
        logging.info(f'get_data -> {file_list[i]}')
        file_loader.import_cloud(file_list[i], [0.1, 0.1, 0.1])
        labels_total.append(file_loader.labels)
    return labels_total

def insert_labels_markers_reorder(labels, markers, gaps, list_characters):
    markers_total = []
    for i in range(len(markers)):
        logging.info(f'insert data -> {[i]}')
        markers_temp = []
        for n in range(markers[i].shape[0]):
            labels_markers = np.concatenate((np.vstack(labels[i]), markers[i][n]), axis=1)
            markers_temp.append(np.concatenate((labels_markers[labels_markers[:, 0].argsort()], np.vstack(gaps[i][n])), axis=1))

        markers_temp = np.array(markers_temp)
        markers_total.append(markers_temp)
    markers_total = np.array(markers_total)
    return markers_total

def select_gaps_random(gaps, min_markers_with_gaps, num_window):
    markers_random_total = []
    for x in range(num_window):
        markers_random = []
        markers_with_gaps = np.any(gaps[0].astype(bool), axis=0).reshape((gaps[0].shape[1],1))
        num_markers_with_gaps = np.count_nonzero(markers_with_gaps == True)
        copy_test = np.any(gaps[0].astype(bool), axis=0).reshape((gaps[0].shape[1],1))
        num_markers_change = num_markers_with_gaps-min_markers_with_gaps
        while (num_markers_change>len(markers_random)):
            index = random.randint(0, (gaps[0].shape[1]-1))
            if ((not index in markers_random) and markers_with_gaps[index]):
                markers_random.append(index)
                markers_with_gaps[index] = False
        markers_random.sort()
        markers_random_total.append(markers_random)

    return markers_random_total

def animation_mixer(markers_index_clean,markers_index_unclean, clean_animation, unclean_animation, gaps):
    for a in range(clean_animation.shape[0]):
        gaps[a] = gaps[a].T
        #step = round(clean_animation[a].shape[0]/len(markers_rand))+1
        start_frame = 0
        #next_frame = step
        #for x in range(len(markers_rand)):
    #if(clean_animation.shape[0]==unclean_animation.shape[0] and )
        if((unclean_animation[a].shape[0]>clean_animation[a].shape[0])):
            for i in range(len(markers_index_clean[a])):
                unclean_animation[a][(unclean_animation[a].shape[0]-clean_animation[a].shape[0]):unclean_animation[a].shape[0],markers_index_unclean[a][i],:] = clean_animation[a][:,markers_index_clean[a][i],:]
                gaps[a][markers_index_unclean[a][i],:] = 0
                #start_frame = next_frame
                #next_frame = next_frame+step
        elif((unclean_animation[a].shape[0]<clean_animation[a].shape[0])):
            for i in range(len(markers_index_clean[a])):
                unclean_animation[a][:,markers_index_unclean[a][i],:] = clean_animation[a][(clean_animation[a].shape[0]-unclean_animation[a].shape[0]):clean_animation[a].shape[0],markers_index_clean[a][i],:]
                gaps[a][markers_index_unclean[a][i],:] = 0
        else:
            for i in range(len(markers_index_clean[a])):
                unclean_animation[a][:,markers_index_unclean[a][i],:] = clean_animation[a][:,markers_index_clean[a][i],:]
                gaps[a][markers_index_unclean[a][i],:] = 0


    return unclean_animation, gaps

def export_mix(animation, gaps, list_animations, marker_set, rates, max_markers):
    export_markers = Loader()
    for i in range(len(list_animations)):
        filename_animation = os.path.basename(list_animations[i])[0:-4] + '_' + 'Mixed_byframe_' +str(max_markers)+ '.c3d'
        filename_gaps_mix = os.path.basename(list_animations[i])[0:-4] + '_Gaps.csv'

        list_label = np.array(marker_set[i])
        export_markers.export_cloud(animation[i].astype(float),
                                    str(Path.cwd() / EXPORT_FOLDER / 'Mixed' / 'Unclean'/str(os.path.basename(list_animations[i]))), [1, 1, 1],
                                    rates[i][0], list_label)
        np.savetxt(str(Path.cwd() / EXPORT_FOLDER / 'Mixed' /'Gaps'/ filename_gaps_mix), gaps[i],
                   delimiter=',')
        logging.info(f'finished -> {[i]}')


C3D_CLEAN_DIR = Path.cwd()/"database_gearbox/Training_data_53_markers_3rdBatch/Clean"
C3D_UNCLEAN_DIR = Path.cwd()/"database_gearbox/Training_data_53_markers_3rdBatch/Unclean"
#GAPS_DIR = Path.cwd()/"database_sawmill/Reexport_ready/Gaps"
CHARACTER_USED = ['Rob', 'Rob_PM_7']

C3D_CLEAN_LIST = make_list_files(C3D_CLEAN_DIR, '.c3d')
C3D_UNCLEAN_LIST = make_list_files(C3D_UNCLEAN_DIR, '.c3d')
#GAPS_LIST = make_list_files(GAPS_DIR, '.csv')
EXPORT_FOLDER = "database_gearbox/Training_data_53_markers_3rdBatch"
C3D_CLEAN_LIST.sort()
C3D_UNCLEAN_LIST.sort()
#GAPS_LIST.sort()
MIN_MARKERS_WITH_GAPS = 30
NUM_WINDOWS = 2672
START=0
END=316

layout_2K = [ 'Chest', 'Head_Offset', 'Head_Top', 'L_Ankle', 'L_B_Shoulder', 'L_B_Waist', 'L_Bicep', 'L_BigToe', 'L_Ear', 'L_Elbow', 'L_F_Shoulder', 'L_F_Waist', 'L_Forearm', 'L_Heel', 'L_Hip', 'L_InElbow', 'L_InKnee', 'L_InWrist', 'L_LowBack', 'L_MidBack', 'L_OutKnee', 'L_OutWrist', 'L_Pinky', 'L_PinkyToe', 'L_Sacrum', 'L_Shin', 'L_Thigh', 'L_Thumb', 'L_ToeTip', 'L_Tricep', 'L_UpBack', 'R_Ankle', 'R_B_Shoulder', 'R_B_Waist', 'R_Bicep', 'R_BigToe', 'R_Ear', 'R_Elbow', 'R_F_Shoulder', 'R_F_Waist', 'R_Forearm', 'R_Heel', 'R_Hip', 'R_InElbow', 'R_InKnee', 'R_InWrist', 'R_LowBack', 'R_MidBack', 'R_OutKnee', 'R_OutWrist', 'R_Pinky', 'R_PinkyToe', 'R_Sacrum', 'R_Shin', 'R_Thigh', 'R_Thumb', 'R_ToeTip', 'R_Tricep', 'R_UpBack', 'Sternum']
layout_madmarker_50_marker_4 = [ '4', 'BackLeft', 'BackRight', 'BackTop', 'ChestLow', 'ChestTop', 'HeadFront', 'HeadLeft', 'HeadRight', 'HeadTop', 'LAnkleOut', 'LElbowOut', 'LFArm', 'LHandIn', 'LHandOut', 'LHeel', 'LKneeOut', 'LShin', 'LShoulderBack', 'LShoulderTop', 'LThighFront', 'LThighSide', 'LToeIn', 'LToeOut', 'LToeTip', 'LUArmHigh', 'LWristIn', 'LWristOut', 'RAnkleOut', 'RElbowOut', 'RFArm', 'RHandIn', 'RHandOut', 'RHeel', 'RKneeOut', 'RShin', 'RShoulderBack', 'RShoulderTop', 'RThighFront', 'RThighSide', 'RToeIn', 'RToeOut', 'RToeTip', 'RUArmHigh', 'RWristIn', 'RWristOut', 'WaistLBack', 'WaistLFront', 'WaistRBack', 'WaistRFront'
]
LAYOUT = ['BackLeft', 'BackRight', 'BackTop', 'Chest', 'HeadFront', 'HeadSide', 'HeadTop', 'LAnkleOut', 'LElbowOut', 'LHandOut', 'LHeel', 'LKneeOut', 'LShin', 'LShoulderBack', 'LShoulderTop', 'LThigh', 'LToeIn', 'LToeOut', 'LToeTip', 'LUArmHigh', 'LWristIn', 'LWristOut', 'RAnkleOut', 'RElbowOut', 'RHandOut', 'RHeel', 'RKneeOut', 'RShin', 'RShoulderBack', 'RShoulderTop', 'RThigh', 'RToeIn', 'RToeOut', 'RToeTip', 'RUArmHigh', 'RWristIn', 'RWristOut', 'WaistLBack', 'WaistLFront', 'WaistRBack', 'WaistRFront']


#clean_labels = get_labels(C3D_CLEAN_LIST)
#unclean_labels = get_labels(C3D_UNCLEAN_LIST)

characters_import = get_character_list(C3D_UNCLEAN_LIST[START:END])

#gaps = dw.get_marker_gaps(GAPS_LIST[START:END], characters_import)

clean_markers, rates_clean, clean_gaps, clean_labels = dw.get_markers(C3D_CLEAN_LIST[START:END], characters_import, organize_by_animation=True)
unclean_markers, rates_unclean, unclean_gaps, unclean_labels = dw.get_markers(C3D_UNCLEAN_LIST[START:END], characters_import, organize_by_animation=True)


#markers_random_selected = select_gaps_random(gaps, MIN_MARKERS_WITH_GAPS, NUM_WINDOWS)
markers_selected_clean = []

for i in range(len(clean_labels)):
    markers_selected_clean_current = []
    markers_selected_clean_current=[[cl for cl, s in enumerate(clean_labels[i]) if 'LFWT' in s][0],
    [cl for cl, s in enumerate(clean_labels[i]) if 'LMWT' in s][0],
    [cl for cl, s in enumerate(clean_labels[i]) if 'LBWT' in s][0],
    [cl for cl, s in enumerate(clean_labels[i]) if 'RFWT' in s][0],
    [cl for cl, s in enumerate(clean_labels[i]) if 'RMWT' in s][0],
    [cl for cl, s in enumerate(clean_labels[i]) if 'RBWT' in s][0]]
    markers_selected_clean.append(markers_selected_clean_current)

markers_selected_unclean = []

for i in range(len(unclean_labels)):
    markers_selected_unclean_current = []
    markers_selected_unclean_current=[[cl for cl, s in enumerate(unclean_labels[i]) if 'LFWT' in s][0],
    [cl for cl, s in enumerate(unclean_labels[i]) if 'LMWT' in s][0],
    [cl for cl, s in enumerate(unclean_labels[i]) if 'LBWT' in s][0],
    [cl for cl, s in enumerate(unclean_labels[i]) if 'RFWT' in s][0],
    [cl for cl, s in enumerate(unclean_labels[i]) if 'RMWT' in s][0],
    [cl for cl, s in enumerate(unclean_labels[i]) if 'RBWT' in s][0]]
    markers_selected_unclean.append(markers_selected_unclean_current)

#new_clean_markers = insert_labels_markers_reorder(clean_labels, clean_markers, clean_gaps, CHARACTER_USED)
#new_unclean_markers = insert_labels_markers_reorder(unclean_labels, unclean_markers, unclean_gaps, CHARACTER_USED)

#markers_selected = [0,46,47,48,49]
clean_markers=np.asarray(clean_markers)
unclean_markers=np.asarray(unclean_markers)
animation_mix, gaps_mix = animation_mixer(markers_selected_clean,markers_selected_unclean, clean_markers, unclean_markers, unclean_gaps)
export_mix(animation_mix, gaps_mix, C3D_CLEAN_LIST[START:END], unclean_labels, rates_unclean, MIN_MARKERS_WITH_GAPS)

print('.')