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

def get_labels(file_list):
    file_loader = Loader()
    labels_total = []
    for i in tqdm(range(len(file_list))):
        logging.info(f'get_labels -> {file_list[i]}')
        file_loader.import_cloud(file_list[i], [0.1, 0.1, 0.1])
        labels_total.append(file_loader.labels)
    return labels_total

def homogenizer_labels_markers(labels):
    for i in range(len(labels)):
        for m in range(len(labels[i])):
            labels[i][m] = labels[i][m].replace(':', '_')
            labels[i][m] = labels[i][m].replace('Johnny_Harness_PM_LShoulderBac', 'Johnny_Harness_PM_LShoulderBack')
            labels[i][m] = labels[i][m].replace('Johnny_Harness_PM_RShoulderBac', 'Johnny_Harness_PM_RShoulderBack')
    return labels


TYPE_DATA = 'CMU'
C3D_DIR = Path.cwd()/'database_CMU'/str(TYPE_DATA)
C3D_DIR = 'C:/Users/juanf/Downloads/c3d'
C3D_LIST = make_list_files(C3D_DIR, '.c3d')
C3D_LIST.sort()
EXPORT_FOLDER="database_sawmill/Preprocessed_data_Complicated"

#np.savez_compressed(Path.cwd() / EXPORT_FOLDER / str('list_animations.npz'), var_name=C3D_LIST)
characters_import = get_character_list(C3D_LIST)

markers, rates, gaps,labels, character_used = dw.get_markers(C3D_LIST, characters_import, organize_by_animation=True)
count_frames=0
count_character = 0
character_used_only = []
for i in range(len(markers)):
    count_frames =count_frames+markers[i].shape[0]
    if not character_used[i] in character_used_only:
        character_used_only.append(character_used[i])

count_character= len(character_used_only)
labels = homogenizer_labels_markers(labels)

np.savez_compressed(Path.cwd() / EXPORT_FOLDER / str('markers_'+str(TYPE_DATA)+'.npz'), var_name=markers)
np.savez_compressed(Path.cwd() / EXPORT_FOLDER / str('rates_'+str(TYPE_DATA)+'.npz'), var_name=rates)
np.savez_compressed(Path.cwd() / EXPORT_FOLDER / str('gaps_'+str(TYPE_DATA)+'.npz'), var_name=gaps)
np.savez_compressed(Path.cwd() / EXPORT_FOLDER / str('character_used_'+str(TYPE_DATA)+'.npz'), var_name=character_used)
np.savez_compressed(Path.cwd() / EXPORT_FOLDER / str('labels_'+str(TYPE_DATA)+'.npz'), var_name=labels)