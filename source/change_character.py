import numpy as np
import yaml
from pathlib import Path
from tqdm import tqdm
import os
import sys
from loader import Loader
import logging
import data_wrapper as dw

def make_list_files(folder, fmt):
    return [os.path.join(folder,f) for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)) and f.endswith(fmt)]

def get_character_list(file_list):
    character_list = [os.path.basename(file)[0:-4] for file in file_list]
    character_list.sort()
    return character_list

C3D_DIR = Path.cwd()/"database_gearbox/Output"
C3D_LIST = make_list_files(C3D_DIR, '.c3d')
C3D_LIST.sort()
selected = open(Path.cwd()/"database_gearbox/Output/selected.txt", 'r').read().split(',  \n')
selected.sort()
NEW_C3D_LIST=[]
for s in range(len(C3D_LIST)):
    if os.path.basename(C3D_LIST[s]) in selected:
        NEW_C3D_LIST.append(C3D_LIST[s])
#selected_csv = selected_csv.reshape((1, selected_csv.shape[0], 1, selected_csv.shape[1]))
characters_import = get_character_list(NEW_C3D_LIST)
markers, rates, gaps, labels = dw.get_markers(NEW_C3D_LIST, characters_import, organize_by_animation=True)
count_53=0
count_59=0
count_63=0
count_53_frames=0
count_59_frames=0
count_63_frames=0
for i in range(len(markers)):
    if markers[i].shape[1]==53:
        count_53=count_53+1
        count_53_frames=count_53_frames+markers[i].shape[0]
    elif markers[i].shape[1] == 59:
        count_59 = count_59 + 1
        count_59_frames = count_59_frames + markers[i].shape[0]
    elif markers[i].shape[1] == 63:
        count_63 = count_63 + 1
        count_63_frames = count_63_frames + markers[i].shape[0]
character_must_be=['JianhuiLi_ROM_20221011_8003_01','MartinCote_ROM_20221011_8001_01','PierreMarcBergeron_ROM_20221011_8004_01','TristanDesjardins_ROM_20221011_8002_01']
'''
for h in range(len(labels)):
    labels[h] = list(map(lambda x: x.replace('RThigh', 'RThighFront'), labels[h]))
    labels[h] = list(map(lambda x: x.replace('LThigh', 'LThighFront'), labels[h]))
for l in range(len(labels)):
    for la in range(len(labels[l])):
        for ch in range(len(character_must_be)):
            if(labels[l][la][1:4]==character_must_be[ch][1:4]):
                labels[l][la] = labels[l][la].replace(labels[l][la][0:labels[l][la].find(':')], character_must_be[ch])'''
for l in range(len(labels)):
    character=os.path.basename(NEW_C3D_LIST[l])[20:-20]
    character=character[:3]+'_'+character[3:]
    for m in range(len(labels[l])):
        labels[l][m]=character+':'+labels[l][m]


for i in tqdm(range(len(NEW_C3D_LIST))):

    filename_animation = os.path.basename(NEW_C3D_LIST[i])[-19:]
    labels[i]=np.asarray(labels[i])
    export_markers = Loader()
    export_markers.export_cloud(markers[i], str(Path.cwd() / 'database_gearbox' / 'Output' / 'Reexport'/filename_animation),
                                [10, 10, 10], 180, labels[i])

