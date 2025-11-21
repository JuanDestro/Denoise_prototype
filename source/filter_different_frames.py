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





C3D_CLEAN_DIR = 'F:/Python_projects/denoise/denoise/database_gearbox/Training_data_53_markers_2ndBatch/Unclean'
C3D_CLEAN_LIST = make_list_files(C3D_CLEAN_DIR, '.c3d')
C3D_CLEAN_LIST.sort()



C3D_UNCLEAN_DIR = 'F:/Python_projects/denoise/denoise/database_gearbox/Training_data_53_markers_2ndBatch/Unclean'
C3D_UNCLEAN_LIST = make_list_files(C3D_UNCLEAN_DIR, '.c3d')
C3D_UNCLEAN_LIST.sort()

names_import = get_character_list(C3D_CLEAN_LIST)


markers, rates, gaps,labels = dw.get_markers(C3D_CLEAN_LIST, names_import, organize_by_animation=True)

