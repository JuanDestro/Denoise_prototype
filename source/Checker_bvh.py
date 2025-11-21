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


def check_num_joints(joints_animations, num_joints):
    file_loader = Loader()
    for i in range(len(joints_animations)):
        logging.info(f'checking this animation -> {joints_animations[i]}')
        file_loader.import_skeleton(joints_animations[i], 1)
        animation = file_loader.skeleton_transformations
        if (animation.shape[1] != num_joints):
            print('Wrong num Joints '+str(animation.shape[1]))



BVH_CLEAN_DIR = Path.cwd()/'database_sawmill'/'Reexport'/'T-Pose'
BVH_CLEAN_LIST = make_list_files(BVH_CLEAN_DIR, '.bvh')
NUM_JOINTS = 21

characters_import = get_character_list(BVH_CLEAN_LIST)

check_num_joints(BVH_CLEAN_LIST, NUM_JOINTS)


print('')
