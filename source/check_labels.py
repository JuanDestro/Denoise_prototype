import os
import sys
import yaml
from pathlib import Path
import data_wrapper as dw
import numpy as np
from loader import Loader
from tqdm import tqdm
import logging


def get_name_character_by_animation(labels):
    characters_total = []
    for l in range(labels.shape[0]):
        characters = []
        character = ''
        for m in range(len(labels[l])):
            if character != labels[l][m][0:labels[l][m].find(":")]:
                character = labels[l][m][0:labels[l][m].find(":")]
                characters.append(character)
        characters_total.append(characters)
    return characters_total

def split_animation_by_character(characters_total, markers):
    for i in range(characters_total.shape[0]):
        markers[i]



clean_gaps = np.load(Path.cwd() / "database_bryan/clean_gaps.npz", allow_pickle=True)['var_name']
unclean_gaps = np.load(Path.cwd() / "database_bryan/unclean_gaps.npz", allow_pickle=True)['var_name']

clean_labels = np.load(Path.cwd() / "database_bryan/clean_labels.npz", allow_pickle=True)['var_name']
unclean_labels = np.load(Path.cwd() / "database_bryan/unclean_labels.npz", allow_pickle=True)['var_name']

get_name_character_by_animation(clean_labels)

clean_labels.sort()
unclean_labels.sort()