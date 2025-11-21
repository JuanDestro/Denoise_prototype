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

def change_name(file_list):
    for i in range(len(file_list)):
        file_name = os.path.basename(file_list[i])
        if(file_name[0:5]=='Rob_2'):
            file_name=file_name.replace(file_name[0:5], 'Rob02')
            new_file_name =os.path.join(os.path.dirname(file_list[i]),file_name)
            os.rename(file_list[i], new_file_name)
        elif (file_name[0:8] == 'Rob_PM_2'):
            file_name=file_name.replace(file_name[0:8], 'RobPM2')
            new_file_name = os.path.join(os.path.dirname(file_list[i]), file_name)
            os.rename(file_list[i], new_file_name)
        elif (file_name[0:8] == 'Rob_PM_3'):
            file_name=file_name.replace(file_name[0:8], 'RobPM3')
            new_file_name = os.path.join(os.path.dirname(file_list[i]), file_name)
            os.rename(file_list[i], new_file_name)




C3D_CLEAN_DIR = Path.cwd()/'database_sawmill'/'Reexport'/'Clean'
C3D_CLEAN_LIST = make_list_files(C3D_CLEAN_DIR, '.c3d')
C3D_CLEAN_LIST.sort()

C3D_UNCLEAN_DIR = Path.cwd()/'database_sawmill'/'Reexport'/'Unclean'
C3D_UNCLEAN_LIST = make_list_files(C3D_UNCLEAN_DIR, '.c3d')
C3D_UNCLEAN_LIST.sort()
C3D_GAPS_DIR = Path.cwd()/'database_sawmill'/'Reexport'/'Gaps'
C3D_GAPS_LIST = make_list_files(C3D_GAPS_DIR, '.csv')
C3D_GAPS_LIST.sort()

change_name(C3D_CLEAN_LIST)
change_name(C3D_UNCLEAN_LIST)
change_name(C3D_GAPS_LIST)



