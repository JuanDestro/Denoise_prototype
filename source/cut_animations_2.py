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

def cut_animations(clean_markers, unclean_markers):
    total_animations_clean = []
    total_animations_unclean = []
    for i in range(clean_markers.shape[0]):
        logging.info(f'cutting animation -> {[i]}')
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
        ranges_gaps = []
        bFirst = True
        while(len(ranges_gaps)!=0):
            if (ranges_gaps[0] == 0 and ranges_gaps[1] == (clean_markers[i].shape[0] - 1)):
                print(str('you must remove this animation-->' + LIST_ANIMATIONS[i]))
            if(ranges_gaps[0]==0):
                segment_clean = clean_markers[i][(ranges_gaps[1]+20):ranges_gaps[2]]
                segment_unclean = unclean_markers[i][(ranges_gaps[1]+20):ranges_gaps[2]]
                ranges_gaps.remove(ranges_gaps[0])
                ranges_gaps.remove(ranges_gaps[0])
                ranges_gaps.remove(ranges_gaps[0])
                bFirst = False
            elif(bFirst and ranges_gaps[0]!=0):
                segment_clean = clean_markers[i][0:ranges_gaps[0]]
                segment_unclean = unclean_markers[i][0:ranges_gaps[0]]
                ranges_gaps.remove(ranges_gaps[0])
                bFirst = False
            else:
                if(len(ranges_gaps) == 1):
                    if (ranges_gaps[0] != (clean_markers[i].shape[0] - 1)):
                        segment_clean = clean_markers[i][(ranges_gaps[0] + 20):(clean_markers[i].shape[0])]
                        segment_unclean = unclean_markers[i][(ranges_gaps[0] + 20):(clean_markers[i].shape[0])]

                    ranges_gaps.remove(ranges_gaps[0])
                    bFirst = True

                else:
                    segment_clean = clean_markers[i][(ranges_gaps[0] + 20):ranges_gaps[1]]
                    segment_unclean = unclean_markers[i][(ranges_gaps[0] + 20):ranges_gaps[1]]
                    ranges_gaps.remove(ranges_gaps[0])
                    ranges_gaps.remove(ranges_gaps[0])
                    bFirst = False

            if(len(segment_clean) >32):
                animations_parts_clean.append(segment_clean)
                animations_parts_unclean.append(segment_unclean)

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

    #total_animations_clean = np.asarray(total_animations_clean)
    #total_animations_unclean = np.asarray(total_animations_unclean)
    return total_animations_clean, total_animations_unclean

PREPROCESSED_FOLDER = "database_sawmill/Preprocessed_data_Complicated"
START = 0
END = 11
CLEAN_NPZ_DIR = Path.cwd()/'database_sawmill'/'Preprocessed_data_Complicated'/'Clean_Complicated_markers_without_props'
CLEAN_NPZ_LIST = make_list_files(CLEAN_NPZ_DIR, '.npz')
CLEAN_NPZ_LIST.sort()
CLEAN_NPZ_LIST =CLEAN_NPZ_LIST[START:END]
UNCLEAN_NPZ_DIR = Path.cwd()/'database_sawmill'/'Preprocessed_data_Complicated'/'Unclean_Complicated_markers_without_props'
UNCLEAN_NPZ_LIST = make_list_files(UNCLEAN_NPZ_DIR, '.npz')
UNCLEAN_NPZ_LIST.sort()
UNCLEAN_NPZ_LIST = UNCLEAN_NPZ_LIST[START:END]
#C3D_DIR = Path.cwd()/'database_sawmill'/str(TYPE_DATA)
C3D_DIR = Path.cwd()/'database_sawmill'/'Preprocessed_data_Complicated'/'Clean_Complicated_markers_without_props'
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

clean_markers_total = np.asarray(clean_markers_total)

unclean_markers_total = np.asarray(unclean_markers_total)
clean_markers_cut, unclean_markers_cut = cut_animations(clean_markers_total, unclean_markers_total)


for i in range(len(LIST_ANIMATIONS)):
    logging.info(f'saving animation -> {[i]}')
    np.savez_compressed(Path.cwd() / PREPROCESSED_FOLDER / 'Clean_Complicated_markers_cut' / str(os.path.basename(LIST_ANIMATIONS[i])[0:-4]+'.npz'), var_name=clean_markers_cut[i])
    np.savez_compressed(
        Path.cwd() / PREPROCESSED_FOLDER / 'Unclean_Complicated_markers_cut' / str(os.path.basename(LIST_ANIMATIONS[i])[0:-4] + '.npz'),
        var_name=unclean_markers_cut[i])

