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

def get_character_list(file_list):
    character_list = [os.path.basename(file)[0:-4] for file in file_list]
    character_list.sort()
    return character_list

def make_list_files(folder, fmt):
    return [os.path.join(folder,f) for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)) and f.endswith(fmt)]

def get_num_frames(markers):
    num_frames = []
    for i in range(len(markers)):
        num_frames.append(markers[i].shape[0])
    return num_frames

def correct_gaps_frames(num_frames, gaps_list):
    if len(num_frames) == len(gaps_list):
        for i in range(len(gaps_list)):
            gaps = np.genfromtxt(gaps_list[i], delimiter=',')
            diff_frames = num_frames[i]-gaps.shape[1]
            if diff_frames < 0:
                print(gaps_list[i])
                print(diff_frames)
                diff_frames = 0
            new_gaps = np.hstack((gaps, np.tile(gaps[:, [-1]], diff_frames)))

            np.savetxt(str(Path.cwd() / 'Reexports' / 'Gaps' / os.path.basename(gaps_list[i])), new_gaps,
                       delimiter=',')

def insert_labels(list_gaps, layout):
    for i in len(list_gaps):
        gaps = np.genfromtxt(list_gaps[list]).astype(int)
        gaps_labels = np.hstack((layout,gaps))
    return gaps_labels


C3D_CLEAN_DIR = Path.cwd()/"dataset_2k/Unclean"
C3D_CLEAN_LIST = make_list_files(C3D_CLEAN_DIR, '.c3d')

CSV_GAPS_DIR = Path.cwd()/"dataset_2k/Gaps_new_animationns"
CSV_GAPS_List = make_list_files(CSV_GAPS_DIR, '.csv')

characters_import = get_character_list(C3D_CLEAN_LIST)
clean_markers, rates_clean, clean_gaps = dw.get_markers(C3D_CLEAN_LIST, characters_import,organize_by_animation=True)
frames = get_num_frames(clean_markers)
correct_gaps_frames(frames, CSV_GAPS_List)