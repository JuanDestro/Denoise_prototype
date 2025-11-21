import numpy as np
import yaml
from pathlib import Path
from tqdm import tqdm
import os
import sys
from loader import Loader
import logging
import data_wrapper as dw
import difflib

def make_list_files(folder, fmt):
    return [os.path.join(folder,f) for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)) and f.endswith(fmt)]

def make_list_characters(list_files):
    return [os.path.basename(lf) for lf in list_files if os.path.isfile(os.path.join(lf))]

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

def remove_markers_selected(MARKERS, LABELS, NAMES_TO_REMOVE):
    for i in range(len(MARKERS)):
        index_to_remove=[]
        for m in range(len(LABELS[i])):
            for name in NAMES_TO_REMOVE:
                if name in labels[i][m]:
                    index_to_remove.append(m)
        MARKERS[i] = np.delete(MARKERS[i], index_to_remove, axis=1)
        LABELS[i] = np.asarray(LABELS[i])
        LABELS[i] = np.delete(LABELS[i], index_to_remove, axis=0)
    return MARKERS, LABELS


VERSION= '090822'
TYPE_DATA='tracked'
#C3D_DIR = Path.cwd() / 'database_gearbox' / 'Old_data' / 'Ozone'/VERSION/TYPE_DATA/'C3D'/'Concatenated'
C3D_DIR = 'F:/Python_projects/denoise/denoise/database_gearbox/Generalized Models/Markerset 59/Unclean'
C3D_LIST = make_list_files(C3D_DIR, '.c3d')
C3D_LIST.sort()
C3D_LIST=C3D_LIST[250:350]
names_import = get_character_list(C3D_LIST)


markers, rates, gaps,labels = dw.get_markers(C3D_LIST, names_import, organize_by_animation=True)

names_to_remove = ['LTHM3', 'LIDX3', 'LPNK3','RTHM3', 'RIDX3', 'RPNK3', 'LTHM6', 'LIDX6','LMID6','LRNG6', 'LPNK6','RTHM6','RIDX6','RMID6','RRNG6', 'RPNK6']
#names_to_remove = [18, 19, 20, 30, 31, 32]

markers, labels = remove_markers_selected(markers, labels, names_to_remove)

for i in tqdm(range(len(C3D_LIST))):
    filename_animation=os.path.basename(C3D_LIST[i])
    if not os.path.isdir(Path.cwd() / 'database_gearbox' / 'Generalized Models' / 'Markerset 59'/'Unclean'/'Removed'):
        os.mkdir(Path.cwd() / 'database_gearbox' / 'Generalized Models' / 'Markerset 59'/'Unclean'/'Removed')
    export_markers = Loader()
    export_markers.export_cloud(markers[i],str(Path.cwd() / 'database_gearbox' / 'Generalized Models' / 'Markerset 59'/'Unclean'/'Removed'/filename_animation),
                                [10, 10, 10], 120, labels[i])