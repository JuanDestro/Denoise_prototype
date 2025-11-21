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
import shutil

def make_list_files(folder, fmt):
    return [os.path.join(folder,f) for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)) and f.endswith(fmt)]

def get_character_list(file_list):
    character_list = [os.path.basename(file)[0:-4] for file in file_list]
    character_list.sort()
    return character_list
TYPE_DIR='Clean/Concatenated'
C3D_DIR = 'F:/Python_projects/denoise/denoise/database_gearbox/Conteo/'+TYPE_DIR

C3D_LIST = make_list_files(C3D_DIR, '.c3d')
C3D_LIST.sort()
#C3D_LIST=C3D_LIST[0:10]
names_import = get_character_list(C3D_LIST)
markers, rates, gaps,labels = dw.get_markers(C3D_LIST, names_import, organize_by_animation=True)
names_59 = ['LTHM3', 'LIDX3', 'LPNK3','RTHM3', 'RIDX3', 'RPNK3']
names_63 = ['LTHM6', 'LIDX6','LMID6','LRNG6', 'LPNK6','RTHM6','RIDX6','RMID6','RRNG6', 'RPNK6']
for i in range(len(markers)):      
    #name_to_evaluate_59=characters[i][0]+":"+names_59[0]
    #name_to_evaluate_63 = characters[i][0]+":" + names_63[0]
    if (markers[i].shape[1]%59 ==0):
        shutil.copy(C3D_LIST[i],
                    'F:/Python_projects/denoise/denoise/database_gearbox/Generalized Models/Markerset 59/Clean')
    elif (markers[i].shape[1]%63 ==0):
        shutil.copy(C3D_LIST[i],
                    'F:/Python_projects/denoise/denoise/database_gearbox/Generalized Models/Markerset 63/Clean')
    else:
        shutil.copy(C3D_LIST[i],
                    'F:/Python_projects/denoise/denoise/database_gearbox/Generalized Models/Markerset 53/Clean')