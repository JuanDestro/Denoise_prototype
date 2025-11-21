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

def change_labels(LABELS):
    for i in range(len(LABELS)):
        LABELS[i][LABELS[i].index('RFRM')] = 'BACKRIGHT'
        LABELS[i][LABELS[i].index('LFRM')] = 'BACKLEFT'
        LABELS[i][LABELS[i].index('T10')] = 'L10'
        LABELS[i][LABELS[i].index('STRN')] = 'RTOETIP'
        LABELS[i][LABELS[i].index('LFHD')] = 'LTOETIP'
    return LABELS

def change_labels_SFU(LABELS):
    for i in range(len(LABELS)):
        LABELS[i][LABELS[i].index('RMWT')] = 'BACKRIGHT'
        LABELS[i][LABELS[i].index('LMWT')] = 'BACKLEFT'
    return LABELS

def convert_markerset(markers, file_list, LABELS):
    for i in tqdm(range(len(file_list))):
        logging.info(f'converting_markers -> {file_list[i]}')
        for n in range(markers[i].shape[0]):
            # Convert Head
            markers[i][n][LABELS[i].index('RBHD')] = markers[i][n][LABELS[i].index('RBHD')] + ((markers[i][n][LABELS[i].index('RBHD')] - markers[i][n][LABELS[i].index('LBHD')]) * 0.25)
            markers[i][n][LABELS[i].index('RBHD')] = markers[i][n][LABELS[i].index('RBHD')] + ((markers[i][n][LABELS[i].index('RBHD')] - markers[i][n][LABELS[i].index('C7')]) * 0.5)
            markers[i][n][LABELS[i].index('RFHD')] = markers[i][n][LABELS[i].index('RFHD')] + ((markers[i][n][LABELS[i].index('LTOETIP')] - markers[i][n][LABELS[i].index('RFHD')]) * 0.5)
            #Convert Feet
            markers[i][n][LABELS[i].index('RTOETIP')]=(markers[i][n][LABELS[i].index('RMT5')]+markers[i][n][LABELS[i].index('RTOE')])/2
            markers[i][n][LABELS[i].index('RTOETIP')] = markers[i][n][LABELS[i].index('RTOETIP')]+((markers[i][n][LABELS[i].index('RTOETIP')]-markers[i][n][LABELS[i].index('RHEE')])*0.25)
            markers[i][n][LABELS[i].index('LTOETIP')] = (markers[i][n][LABELS[i].index('LMT5')] + markers[i][n][
                LABELS[i].index('LTOE')]) / 2
            markers[i][n][LABELS[i].index('LTOETIP')] = markers[i][n][LABELS[i].index('LTOETIP')] + (
                        (markers[i][n][LABELS[i].index('LTOETIP')] - markers[i][n][LABELS[i].index('LHEE')]) * 0.25)

            #Convert RightLeg
            markers[i][n][LABELS[i].index('RTHI')] = markers[i][n][LABELS[i].index('RTHI')] + (
                    (markers[i][n][LABELS[i].index('RKNE')] - markers[i][n][LABELS[i].index('RTHI')]) * 0.5)
            #Convert Back

            markers[i][n][LABELS[i].index('BACKRIGHT')] = markers[i][n][LABELS[i].index('L10')]+((markers[i][n][LABELS[i].index('RBWT')]-markers[i][n][LABELS[i].index('L10')])*0.45)
            markers[i][n][LABELS[i].index('BACKLEFT')] = markers[i][n][LABELS[i].index('L10')]+((markers[i][n][LABELS[i].index('LBWT')]-markers[i][n][LABELS[i].index('L10')])*0.45)
            BackRefRight = np.copy(markers[i][n][LABELS[i].index('BACKRIGHT')])
            BackRefLeft = np.copy(markers[i][n][LABELS[i].index('BACKLEFT')])
            markers[i][n][LABELS[i].index('BACKRIGHT')] = BackRefRight+((BackRefRight-BackRefLeft)*1)
            markers[i][n][LABELS[i].index('BACKLEFT')] = BackRefLeft + ((BackRefLeft - BackRefRight) * 0.5)
            #Convert Waist
            WBackRefRight = np.copy(markers[i][n][LABELS[i].index('RBWT')])
            WBackRefLeft = np.copy(markers[i][n][LABELS[i].index('LBWT')])
            markers[i][n][LABELS[i].index('RBWT')] = WBackRefRight + ((WBackRefRight - WBackRefLeft) * 0.6)
            markers[i][n][LABELS[i].index('LBWT')] = WBackRefLeft + ((WBackRefLeft - WBackRefRight) * 0.3)
            #Convert BackShoulder
            markers[i][n][LABELS[i].index('L10')] = markers[i][n][LABELS[i].index('L10')]+((markers[i][n][LABELS[i].index('C7')]-markers[i][n][LABELS[i].index('L10')])*(0.30))
            markers[i][n][LABELS[i].index('L10')] = markers[i][n][LABELS[i].index('L10')] + ((markers[i][n][LABELS[i].index('L10')] - markers[i][n][LABELS[i].index('RBAC')]) * 0.9)
            '''SBackRefRight = np.copy(markers[i][n][LABELS[i].index('RBAC')])
            SBackRefLeft = np.copy(markers[i][n][LABELS[i].index('L10')])
            markers[i][n][LABELS[i].index('RBAC')] = SBackRefRight + ((SBackRefRight - SBackRefLeft) * 0.350)
            markers[i][n][LABELS[i].index('L10')] = SBackRefLeft + ((SBackRefLeft - SBackRefRight) * 0.175)'''


def convert_markerset_SFU(markers, file_list, LABELS):
    for i in tqdm(range(len(file_list))):
        logging.info(f'converting_markers -> {file_list[i]}')
        for n in range(markers[i].shape[0]):
            # Convert Head
            markers[i][n][LABELS[i].index('LFHD')] = markers[i][n][LABELS[i].index('LFHD')] + (
                        (markers[i][n][LABELS[i].index('RFHD')] - markers[i][n][LABELS[i].index('LFHD')]) * 0.5)
            markers[i][n][LABELS[i].index('RBHD')] = markers[i][n][LABELS[i].index('RBHD')] + (
                        (markers[i][n][LABELS[i].index('RFHD')] - markers[i][n][LABELS[i].index('RBHD')]) * 0.5)
            # Convert Back
            #markers[i][n][LABELS[i].index('BACKRIGHT')] = markers[i][n][LABELS[i].index('RBWT')]
            #markers[i][n][LABELS[i].index('BACKLEFT')] = markers[i][n][LABELS[i].index('LBWT')]
            markers[i][n][LABELS[i].index('BACKRIGHT')] = markers[i][n][LABELS[i].index('T10')] + (
                        (markers[i][n][LABELS[i].index('RBWT')] - markers[i][n][LABELS[i].index('T10')]) * 0.1)
            markers[i][n][LABELS[i].index('BACKLEFT')] = markers[i][n][LABELS[i].index('T10')] + (
                        (markers[i][n][LABELS[i].index('LBWT')] - markers[i][n][LABELS[i].index('T10')]) * 0.1)
            BackRefRight = np.copy(markers[i][n][LABELS[i].index('BACKRIGHT')])
            BackRefLeft = np.copy(markers[i][n][LABELS[i].index('BACKLEFT')])
            markers[i][n][LABELS[i].index('BACKRIGHT')] = BackRefRight + ((BackRefRight - BackRefLeft) * 4)
            markers[i][n][LABELS[i].index('BACKLEFT')] = BackRefLeft + ((BackRefLeft - BackRefRight) * 2)
            # Convert Shoulder
            markers[i][n][LABELS[i].index('LFSH')] = markers[i][n][LABELS[i].index('LFSH')] + (
                        (markers[i][n][LABELS[i].index('LBSH')] - markers[i][n][LABELS[i].index('LFSH')]) * 0.5)
            markers[i][n][LABELS[i].index('RFSH')] = markers[i][n][LABELS[i].index('RFSH')] + (
                        (markers[i][n][LABELS[i].index('RBSH')] - markers[i][n][LABELS[i].index('RFSH')]) * 0.5)

            markers[i][n][LABELS[i].index('LBSH')] = markers[i][n][LABELS[i].index('LBSH')] + (
                    (markers[i][n][LABELS[i].index('T10')] - markers[i][n][LABELS[i].index('LBSH')]) * 0.3)
            markers[i][n][LABELS[i].index('RBSH')] = markers[i][n][LABELS[i].index('RBSH')] + (
                    (markers[i][n][LABELS[i].index('T10')] - markers[i][n][LABELS[i].index('RBSH')]) * 0.3)

def remove_markers(markers, labels):
    markers[0] = np.delete(markers[0][:], [labels[0].index('RFHD'),
                              labels[0].index('LBHD'),
                              labels[0].index('RIEL'),
                              labels[0].index('LIEL'),
                              labels[0].index('ROHAND'),
                              labels[0].index('LOHAND'),
                              labels[0].index('RWRE'),
                              labels[0].index('LWRE'),
                              labels[0].index('STRN'),
                              labels[0].index('T10'),
                              labels[0].index('RKNI'),
                              labels[0].index('LKNI'),], axis=1)

    labels[0].remove('RFHD')
    labels[0].remove('LBHD')
    labels[0].remove('RIEL')
    labels[0].remove('LIEL')
    labels[0].remove('ROHAND')
    labels[0].remove('LOHAND')
    labels[0].remove('RWRE')
    labels[0].remove('LWRE')
    labels[0].remove('STRN')
    labels[0].remove('T10')
    labels[0].remove('RKNI')
    labels[0].remove('LKNI')

    return labels, markers


TYPE_DATA = 'Clean'
C3D_DIR = Path.cwd()/'database_SFU'/str(TYPE_DATA)
C3D_LIST = make_list_files(C3D_DIR, '.c3d')
C3D_LIST.sort()
characters_import = get_character_list(C3D_LIST)

markers, rates, gaps,labels = dw.get_markers(C3D_LIST, characters_import, organize_by_animation=True)

for l in range(len(labels[0])):
    labels[0][l]=labels[0][l].replace('Subject0005:','')
labels = change_labels_SFU(labels)
convert_markerset_SFU(markers, C3D_LIST, labels)
labels, markers= remove_markers(markers,labels)
labels[0]= np.asarray(labels[0])
markers=np.asarray(markers)
export_markers = Loader()
export_markers.export_cloud(markers[0], 'F:/Python_projects/denoise/denoise/database_SFU/Clean_converted/0005_2FeetJump001_converted.c3d', [1, 1, 1], 120, labels[0])