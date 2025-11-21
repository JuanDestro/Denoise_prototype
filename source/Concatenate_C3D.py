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

C3D_DIR = Path.cwd() / 'database_cig'/'temp' #/ 'January 11' /'Unclean'
C3D_LIST = make_list_files(C3D_DIR, '.c3d')
C3D_LIST.sort()
C3D_LIST =C3D_LIST[:]
names_import = get_character_list(C3D_LIST)
'''
for i in range(len(C3D_LIST)):
    name_old=C3D_LIST[i]
    name_new=name_old[:-13]+'.c3d'
    os.rename(name_old, name_new)
'''
markers, rates, gaps,labels, characters = dw.get_markers(C3D_LIST, names_import, organize_by_animation=True)
names_import_without_character=names_import
for ch in characters:
    names_import_without_character=list(map(lambda x: x.replace('_'+ch[0], ''), names_import_without_character))

names_animation=list(dict.fromkeys(names_import_without_character))
markers_groups=[]
labels_groups=[]
for a in names_animation:
    indexes = [n for n, x in enumerate(names_import_without_character) if x == a]
    markers_temp=markers[indexes[0]]
    labels_temp = labels[indexes[0]]
    if len(indexes)>1:
        for index in range(1,len(indexes)):
            labels_temp.extend(labels[indexes[index]])
            if markers_temp.shape[0]< markers[indexes[index]].shape[0]:
                markers_temp=np.concatenate([markers_temp, markers[indexes[index]][0:markers_temp.shape[0]]], axis=1)
            else:
                markers_temp = np.concatenate([markers_temp[0:markers[indexes[index]].shape[0]], markers[indexes[index]]], axis=1)
    markers_groups.append(markers_temp)
    labels_groups.append(labels_temp)


for i in tqdm(range(len(names_animation))):

    filename_animation = names_animation[i]+'.c3d'
    export_markers = Loader()
    labels_used = np.asarray(labels_groups[i])
    export_markers.export_cloud(markers_groups[i],str(Path.cwd() / 'database_gearbox' / 'January 11' /'Clean'/'Concatenated'/filename_animation),
                                [10, 10, 10], 120, labels_used)