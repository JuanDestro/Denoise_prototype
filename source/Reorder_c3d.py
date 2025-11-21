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

def just_export_markers(list_animations, labels_and_markers, rates):
    export_markers = Loader()

    for i in range(len(list_animations)):
        logging.info(f'export animation -> {[i]}')
        animation_complete = np.copy(labels_and_markers[i])
        labels_used = animation_complete[0, :, 0].astype(str)
        animation = animation_complete[:, :, 1:5].astype(float)
        filename_animation=os.path.basename(list_animations[i])
        export_markers.export_cloud(animation,
                                    str(Path.cwd() / 'database_cig' / 'Blade_clean_v2' /'C3D_Reorder'/ filename_animation), [1, 1, 1],
                                    rates[i][0], labels_used)
        logging.info(f'finished -> {[i]}')

C3D_DIR = Path.cwd() / 'database_cig'/'Blade_clean_v2' #/ 'January 11' /'Unclean'
C3D_LIST = make_list_files(C3D_DIR, '.c3d')
C3D_LIST.sort()
C3D_LIST =C3D_LIST[:]
names_import = get_character_list(C3D_LIST)

markers, rates, gaps,labels, characters = dw.get_markers(C3D_LIST, names_import, organize_by_animation=True)

labels_markers=insert_labels_markers_reorder(labels, markers, gaps)
just_export_markers(C3D_LIST, labels_markers, rates)
