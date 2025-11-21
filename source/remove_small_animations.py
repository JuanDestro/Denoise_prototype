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

def remove_small_animations(gaps_animatinos, c3d_list):
    for i in range(gaps_animatinos.shape[0]):
        if (gaps_animatinos[i][0].shape[0]<32):
            os.remove(str(Path.cwd()/'database_sawmill'/'Reexport'/'Clean'/str(os.path.basename(c3d_list[i][0:-8]+'Clean.c3d'))))
            os.remove(str(Path.cwd() / 'database_sawmill' / 'Reexport' / 'Unclean' / str(os.path.basename(c3d_list[i][0:-8]+'Unclean.c3d'))))
            os.remove(str(Path.cwd() / 'database_sawmill' / 'Reexport' / 'Gaps' /c3d_list[i]))


GAPS_DIR = Path.cwd()/'database_sawmill'/'Reexport'/'Gaps'
GAPS_LIST = make_list_files(GAPS_DIR, '.csv')
GAPS_LIST.sort()

characters_import = get_character_list(GAPS_LIST)

gaps = dw.get_marker_gaps(GAPS_LIST,characters_import)

remove_small_animations(gaps, GAPS_LIST)