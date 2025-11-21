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


def get_character_list(file_list):
    character_list = [os.path.basename(file)[0:-4] for file in file_list]
    character_list.sort()
    return character_list

def get_labels(file_list):
    file_loader = Loader()
    labels_total = []
    for i in tqdm(range(len(file_list))):
        logging.info(f'get_labels -> {file_list[i]}')
        file_loader.import_cloud(file_list[i], [0.1, 0.1, 0.1])
        labels_total.append(file_loader.labels)
    return labels_total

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

def export_animation_by_character(characters_total, markers):
    for i in range(characters_total.shape[0]):
        markers[i] = 1

def homogenize_name_character(markers_with_labels,list_character):
    for character in list_character:
        for m in range(markers_with_labels.shape[0]):
            if character in markers_with_labels[m,0]:
                markers_with_labels[m, 0] = character+':'+markers_with_labels[m,0][markers_with_labels[m,0].find(':')+1:len(markers_with_labels[m,0])]
    return markers_with_labels

def insert_labels_markers_reorder(labels, markers, gaps):
    markers_total = []
    for i in range(len(markers)):
        logging.info(f'insert data -> {[i]}')
        markers_temp = []
        for n in range(markers[i].shape[0]):
            labels_markers = np.concatenate((np.vstack(labels[i]),markers[i][n],np.vstack(gaps[i][n])), axis=1)
            #labels_markers = homogenize_name_character(labels_markers, list_characters)
            #markers_temp.append(labels_markers)
            markers_temp.append(labels_markers[labels_markers[:, 0].argsort()])
        markers_temp = np.array(markers_temp)
        markers_total.append(markers_temp)
    markers_total = np.array(markers_total)
    return markers_total

def get_marker_set(labels_example, number_markers):
    marker_set = []
    for i in range(number_markers):
        marker_set.append(labels_example[i][(labels_example[i].find(':')+1):len(labels_example[i])])
    marker_set.sort()
    return marker_set

def get_marker_set(filter, only_labels):
    marker_set = []
    for i in range(filter.shape[0]):
        if filter[i] == True:
            marker_set.append(only_labels[i][only_labels[i].find(':')+1:len(only_labels[i])])
    return marker_set



def transform_set_50_to_41(markers_with_labels, makerset_41):
    labels = []
    for i in range(markers_with_labels.shape[0]):
        for n in range(markers_with_labels[i].shape[0]):
            for m in range(markers_with_labels[i].shape[1]):
                if not markers_with_labels[i][n,m,0][markers_with_labels[i][n,m,0].find(':')+1:len(markers_with_labels[i][n,m,0])] in makerset_41:
                    markers_with_labels[i][n, m, 0] = 'Remove'
        markers_with_labels[i] = markers_with_labels[i][markers_with_labels[i][:, :, 0] != 'Remove']
        markers_with_labels[i] = np.reshape(markers_with_labels[i], (
        (int(markers_with_labels[i].shape[0] / 41), 41, markers_with_labels[i].shape[1])))
        labels.append(markers_with_labels[i][0,:,0])
    labels = np.asarray(labels)
    return markers_with_labels, labels

def remove_props(markers_with_labels, layout, characters_used):
    #labels = []
    for i in range(markers_with_labels.shape[0]):
        logging.info(f'remove prop from animation -> {[i]}')
        for n in range(markers_with_labels[i].shape[0]):
            for m in range(markers_with_labels[i].shape[1]):
                if not (markers_with_labels[i][n,m,0][markers_with_labels[i][n,m,0].rfind('_')+1:len(markers_with_labels[i][n,m,0])] in layout
                        and markers_with_labels[i][n,m,0][0:np.char.rfind(markers_with_labels[i][n,m,0], '_')] in characters_used[i]):
                    markers_with_labels[i][n, m, 0] = 'Remove'
        markers_with_labels[i] = markers_with_labels[i][markers_with_labels[i][:, :, 0] != 'Remove']
        markers_with_labels[i] = np.reshape(markers_with_labels[i], ((int(markers_with_labels[i].shape[0] / len(layout)), len(layout), markers_with_labels[i].shape[1])))
        #labels.append(markers_with_labels[i][0,:,0])
   # labels = np.asarray(labels)
    return markers_with_labels#, labels

def split_animations_by_character_and_export(characters_used, list_animations, labels_markers_clean,labels_markers_unclean, number_markers, rates, markerset__41):
    export_markers = Loader()
    for i in range(len(list_animations)):
        logging.info(f'named -> {list_animations[i]}')
        for parts in range(labels_markers_clean[i].shape[0]):
            for character in characters_used[i]:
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


                    filename_clean = character+'_'+os.path.basename(list_animations[i])[0:-4]+'_'+str(parts)+'_'+'Clean'+'.c3d'
                    filename_unclean = character+'_'+os.path.basename(list_animations[i])[0:-4]+'_'+str(parts)+'_'+'Unclean'+'.c3d'
                    filename_gaps_unclean = character + '_' + os.path.basename(list_animations[i])[
                                                         0:-4]+'_'+str(parts) + '_' + 'Gaps' + '.csv'

                    markerset__41 = np.array(markerset__41)
                    export_markers.export_cloud(animation_filtered_clean, str(Path.cwd() / EXPORT_FOLDER /'Clean'/ filename_clean), [1000, 1000, 1000],
                                            rates[i][0], markerset__41)
                    export_markers.export_cloud(animation_filtered_unclean,
                                                str(Path.cwd() / EXPORT_FOLDER / 'Unclean' / filename_unclean), [1000, 1000, 1000],
                                                rates[i][0], markerset__41)
                    np.savetxt( str(Path.cwd() / EXPORT_FOLDER / 'Gaps' / filename_gaps_unclean), gaps_filtered_unclean, delimiter=',')
                    logging.info(f'finished -> {[i]}')


def just_export_markers(list_animations, labels_and_markers, layout, rates):
    export_markers = Loader()
    layout = np.array(layout)
    for i in range(len(list_animations)):
        logging.info(f'export animation -> {[i]}')
        animation_complete = np.copy(labels_and_markers[i])
        #animation = animation_complete[:, :, 1:5].astype(float)
        gaps = (animation_complete[:, :, 5].astype(float)).T
        '''if 'Braye' in os.path.basename(list_animations[i])[0:-4]:
            character = 'Braye'
        else:
            character = 'Melanie'''
        filename_gaps = os.path.basename(list_animations[i])[
                                                  0:-4] + '_' + 'Gaps' + '.csv'
        #filename_animation = os.path.basename(list_animations[i])[0:-4] +'.c3d'
        '''export_markers.export_cloud(animation,
                                    str(Path.cwd() / EXPORT_FOLDER / 'Unclean' / filename_animation), [1, 1, 1],
                                    rates[i][0], layout)'''
        np.savetxt(str(Path.cwd() / EXPORT_FOLDER / 'Gaps' / filename_gaps), gaps,
                   delimiter=',')
        logging.info(f'finished -> {[i]}')

def change_marker(labels):
    for i in range(len(labels)):
        if ('Zachary' in labels[i][-5] or 'Zachary' in labels[i][20]):
            labels[i][labels[i].index('Zachary:WaistCBack')] = 'Zachary:4'
        if ('bryan50' in labels[i][-5] or 'bryan50' in labels[i][20]):
            labels[i][labels[i].index('bryan50:WaistCBack')] = 'bryan50:4'

    return labels

def homogenizer_labels_markers(labels):
    for i in range(len(labels)):
        for m in range(len(labels[i])):
            labels[i][m] = labels[i][m].replace(':', '_')
    return labels

def find_first_gap(gaps_from_animation):
    for frame in range(gaps_from_animation.shape[0]):
        if np.any(gaps_from_animation[frame]):
            final_frame = frame
            break;
        if frame == (gaps_from_animation.shape[0]-1):
            final_frame = frame

    return final_frame

def find_ranges_gap(gaps_from_animation):
    ranges_clean=[]
    for frame in range(gaps_from_animation.shape[0]):
        if np.any(gaps_from_animation[frame]):
            final_frame = frame
            break;
        if frame == (gaps_from_animation.shape[0]-1):
            final_frame = frame

    return final_frame

def cut_animations(clean_markers, unclean_markers):
    total_animations_clean = []
    total_animations_unclean = []
    for i in range(clean_markers.shape[0]):
        animations_parts_clean = []
        animations_parts_unclean = []
        frame_gap = 0
        index_gaps = np.where(clean_markers[i][frame_gap:,:,5].astype(float).astype(int).astype(bool)==True)[0]
        ranges_gaps = []
        for index in range(index_gaps.shape[0]):
            if (index == 0):
                ranges_gaps.append(index_gaps[index])
            if ((index_gaps[index]-index_gaps[index-1])>1):
                ranges_gaps.append(index_gaps[index-1])
                ranges_gaps.append(index_gaps[index])
            if (index == (index_gaps.shape[0]-1)):
                ranges_gaps.append(index_gaps[index])
        for index_gap in range(len(ranges_gaps)):
            if (index_gap == 0):
                animations_parts_clean.append(clean_markers[i][0:ranges_gaps[index_gap]])
                animations_parts_unclean.append(unclean_markers[i][0:ranges_gaps[index_gap]])
            elif (index_gap == len(ranges_gaps)-1):
                animations_parts_clean.append(clean_markers[i][(ranges_gaps[index_gap]):clean_markers[i].shape[0]])
                animations_parts_unclean.append(unclean_markers[i][(ranges_gaps[index_gap]):clean_markers[i].shape[0]])
            else:
                if(index_gap%2 != 0):
                    animations_parts_clean.append(clean_markers[i][(ranges_gaps[index_gap]+1):(ranges_gaps[index_gap+1])])
                    animations_parts_unclean.append(unclean_markers[i][(ranges_gaps[index_gap] + 1):(ranges_gaps[index_gap + 1])])

        if (len(animations_parts_clean)==0):
            animations_parts_clean.append(clean_markers[i])
            animations_parts_unclean.append(unclean_markers[i])
            animations_parts_clean = np.asarray(animations_parts_clean)
            animations_parts_unclean = np.asarray(animations_parts_unclean)
            total_animations_clean.append(animations_parts_clean)
            total_animations_unclean.append(animations_parts_unclean)
        else:
            animations_parts_clean = np.asarray(animations_parts_clean)
            animations_parts_unclean = np.asarray(animations_parts_unclean)
            total_animations_clean.append(animations_parts_clean)
            total_animations_unclean.append(animations_parts_unclean)

    total_animations_clean = np.asarray(total_animations_clean)
    total_animations_unclean = np.asarray(total_animations_unclean)
    return total_animations_clean, total_animations_unclean

C3D_CLEAN_DIR = Path.cwd()/"database_sawmill/Clean"
C3D_UNCLEAN_DIR = Path.cwd()/"database_sawmill/Unclean"


C3D_CLEAN_LIST = make_list_files(C3D_CLEAN_DIR, '.c3d')
C3D_UNCLEAN_LIST = make_list_files(C3D_UNCLEAN_DIR, '.c3d')
EXPORT_FOLDER="database_sawmill/Reexport"
C3D_CLEAN_LIST.sort()
C3D_UNCLEAN_LIST.sort()
#C3D_CLEAN_LIST = C3D_CLEAN_LIST[23:25]
#C3D_UNCLEAN_LIST = C3D_UNCLEAN_LIST[23:25]
NUMBER_MARKERS = 41

clean_labels = get_labels(C3D_CLEAN_LIST)
clean_labels = homogenizer_labels_markers(clean_labels)
unclean_labels = get_labels(C3D_UNCLEAN_LIST)
unclean_labels = homogenizer_labels_markers(unclean_labels)
#clean_labels = change_marker(clean_labels)
#unclean_labels = change_marker(unclean_labels)
#labels_example = clean_labels[0]
#marker_set = get_marker_set(labels_example, NUMBER_MARKERS)
#get_name_character_by_animation(clean_labels)

markerset_50_to_41 = ['BackLeft', 'BackRight', 'BackTop', 'ChestTop', 'HeadFront', 'HeadRight', 'HeadTop', 'LAnkleOut', 'LElbowOut', 'LHandOut', 'LHeel', 'LKneeOut', 'LShin', 'LShoulderBack', 'LShoulderTop', 'LThighFront', 'LToeIn', 'LToeOut', 'LToeTip', 'LUArmHigh', 'LWristIn', 'LWristOut', 'RAnkleOut', 'RElbowOut', 'RHandOut', 'RHeel', 'RKneeOut', 'RShin', 'RShoulderBack', 'RShoulderTop', 'RThighFront', 'RToeIn', 'RToeOut', 'RToeTip', 'RUArmHigh', 'RWristIn', 'RWristOut', 'WaistLBack', 'WaistLFront', 'WaistRBack', 'WaistRFront']
layout_psyop = ['ARIEL', 'C7', 'CLAV', 'FLKNE', 'FRKNE', 'LANK', 'LANKIn', 'LBHD', 'LBSH', 'LBWT', 'LELB', 'LFHD', 'LFRM', 'LFSH', 'LFWT', 'LHEL', 'LIDX3', 'LIEL', 'LIHAND', 'LIWR', 'LKNE', 'LKNI', 'LMSH', 'LMT1', 'LMT5', 'LMWT', 'LOHAND', 'LOWR', 'LPNK3', 'LRCLAV', 'LSELB', 'LSHN', 'LTHI', 'LTOE', 'LUPA', 'RANK', 'RANKIn', 'RBHD', 'RBSH', 'RBWT', 'RELB', 'RFHD', 'RFRM', 'RFSH', 'RFWT', 'RHEL', 'RIDX3', 'RIEL', 'RIHAND', 'RIWR', 'RKNE', 'RKNI', 'RMSH', 'RMT1', 'RMT5', 'RMWT', 'ROHAND', 'ROWR', 'RPNK3', 'RRCLAV', 'RSELB', 'RSHN', 'RTHI', 'RTOE', 'RUPA', 'STRN', 'T10']
layout_2K = [ 'Chest', 'Head_Offset', 'Head_Top', 'L_Ankle', 'L_B_Shoulder', 'L_B_Waist', 'L_Bicep', 'L_BigToe', 'L_Ear', 'L_Elbow', 'L_F_Shoulder', 'L_F_Waist', 'L_Forearm', 'L_Heel', 'L_Hip', 'L_InElbow', 'L_InKnee', 'L_InWrist', 'L_LowBack', 'L_MidBack', 'L_OutKnee', 'L_OutWrist', 'L_Pinky', 'L_PinkyToe', 'L_Sacrum', 'L_Shin', 'L_Thigh', 'L_Thumb', 'L_ToeTip', 'L_Tricep', 'L_UpBack', 'R_Ankle', 'R_B_Shoulder', 'R_B_Waist', 'R_Bicep', 'R_BigToe', 'R_Ear', 'R_Elbow', 'R_F_Shoulder', 'R_F_Waist', 'R_Forearm', 'R_Heel', 'R_Hip', 'R_InElbow', 'R_InKnee', 'R_InWrist', 'R_LowBack', 'R_MidBack', 'R_OutKnee', 'R_OutWrist', 'R_Pinky', 'R_PinkyToe', 'R_Sacrum', 'R_Shin', 'R_Thigh', 'R_Thumb', 'R_ToeTip', 'R_Tricep', 'R_UpBack', 'Sternum']
layout_madmarker_50 = [ 'BackLeft', 'BackRight', 'BackTop', 'ChestLow', 'ChestTop', 'HeadFront', 'HeadLeft', 'HeadRight', 'HeadTop', 'LAnkleOut', 'LElbowOut', 'LFArm', 'LHandIn', 'LHandOut', 'LHeel', 'LKneeOut', 'LShin', 'LShoulderBack', 'LShoulderTop', 'LThighFront', 'LThighSide', 'LToeIn', 'LToeOut', 'LToeTip', 'LUArmHigh', 'LWristIn', 'LWristOut', 'RAnkleOut', 'RElbowOut', 'RFArm', 'RHandIn', 'RHandOut', 'RHeel', 'RKneeOut', 'RShin', 'RShoulderBack', 'RShoulderTop', 'RThighFront', 'RThighSide', 'RToeIn', 'RToeOut', 'RToeTip', 'RUArmHigh', 'RWristIn', 'RWristOut', 'WaistCBack', 'WaistLBack', 'WaistLFront', 'WaistRBack', 'WaistRFront'
]
layout_madmarker_50_marker_4 = [ '4', 'BackLeft', 'BackRight', 'BackTop', 'ChestLow', 'ChestTop', 'HeadFront', 'HeadLeft', 'HeadRight', 'HeadTop', 'LAnkleOut', 'LElbowOut', 'LFArm', 'LHandIn', 'LHandOut', 'LHeel', 'LKneeOut', 'LShin', 'LShoulderBack', 'LShoulderTop', 'LThighFront', 'LThighSide', 'LToeIn', 'LToeOut', 'LToeTip', 'LUArmHigh', 'LWristIn', 'LWristOut', 'RAnkleOut', 'RElbowOut', 'RFArm', 'RHandIn', 'RHandOut', 'RHeel', 'RKneeOut', 'RShin', 'RShoulderBack', 'RShoulderTop', 'RThighFront', 'RThighSide', 'RToeIn', 'RToeOut', 'RToeTip', 'RUArmHigh', 'RWristIn', 'RWristOut', 'WaistLBack', 'WaistLFront', 'WaistRBack', 'WaistRFront'
]
markerset__41 = ['BackLeft', 'BackRight', 'BackTop', 'Chest', 'HeadFront', 'HeadSide', 'HeadTop', 'LAnkleOut', 'LElbowOut', 'LHandOut', 'LHeel', 'LKneeOut', 'LShin', 'LShoulderBack', 'LShoulderTop', 'LThigh', 'LToeIn', 'LToeOut', 'LToeTip', 'LUArmHigh', 'LWristIn', 'LWristOut', 'RAnkleOut', 'RElbowOut', 'RHandOut', 'RHeel', 'RKneeOut', 'RShin', 'RShoulderBack', 'RShoulderTop', 'RThigh', 'RToeIn', 'RToeOut', 'RToeTip', 'RUArmHigh', 'RWristIn', 'RWristOut', 'WaistLBack', 'WaistLFront', 'WaistRBack', 'WaistRFront']

characters_import = get_character_list(C3D_UNCLEAN_LIST)

clean_markers, rates_clean, clean_gaps, clean_character_used = dw.get_markers(C3D_CLEAN_LIST, characters_import, organize_by_animation=True)


unclean_markers, rates_unclean, unclean_gaps, unclean_character_used = dw.get_markers(C3D_UNCLEAN_LIST, characters_import,organize_by_animation=True)
#ds = None

new_clean_markers = insert_labels_markers_reorder(clean_labels, clean_markers, clean_gaps)
new_unclean_markers = insert_labels_markers_reorder(unclean_labels, unclean_markers, unclean_gaps)
new_clean_markers = remove_props(new_clean_markers, markerset__41, clean_character_used)
new_unclean_markers= remove_props(new_unclean_markers, markerset__41, unclean_character_used)
new_clean_markers, new_unclean_markers = cut_animations(new_clean_markers, new_unclean_markers)
#just_export_markers(C3D_UNCLEAN_LIST, new_unclean_markers,layout_2K, rates_unclean)
#new_clean_markers, clean_labels = transform_set_50_to_41(new_clean_markers, markerset_50_to_41)
#new_unclean_markers, unclean_labels = transform_set_50_to_41(new_unclean_markers, markerset_50_to_41)
#marker_set = get_marker_set(labels_example, NUMBER_MARKERS)
split_animations_by_character_and_export(clean_character_used, C3D_CLEAN_LIST, new_clean_markers,new_unclean_markers, NUMBER_MARKERS, rates_clean, markerset__41)



'''gaps = np.load("processed_data/6_set/train/data/clean_gaps.npz", allow_pickle=True)['var_name']
clean_markers = np.load("processed_data/6_set/train/data/clean_markers.npz", allow_pickle=True)['var_name']

segment_markers_total = []
for i in range(gaps.shape[0]):
    last_frame_used = 0
    frame_prev = 0
    segment_markers = []
    for n in range(gaps[i].shape[0]):
        if np.any(gaps[i][n].astype(bool)) and ~np.any(gaps[i][n-1].astype(bool)):
            segment_markers.append(clean_markers[i][last_frame_used:n, :, :])
            last_frame_used = n
    if(len(segment_markers)>0):
        segment_markers = np.vstack(segment_markers)
        segment_markers_total.append(segment_markers)

clean_markers = clean_markers[~np.isnan(clean_markers)]
clean_markers = clean_markers.reshape((int(clean_markers.shape[0]/(num_markers*4)), num_markers,4))

np.savez_compressed("processed_data/6_set/train/data/unclean_markers_cut.npz",
                    var_name=clean_markers)
'''