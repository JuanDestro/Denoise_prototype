import numpy as np
import transform as tr
import os
from scipy.spatial.transform import Rotation as R
from loader import Loader
from tqdm import tqdm
import logging
import pandas as pd




def get_markers(file_list, character_list, organize_by_animation=False):

    file_loader = Loader()
    markers = [[] for i in range(len(character_list))]
    gaps = [[] for i in range(len(character_list))]
    character_used = []
    #d = [[] for i in range(len(character_list))]
    frame_list = []
    labels = []
    for i in tqdm(range(len(file_list))):
        logging.info(f'get_data -> {file_list[i]}')
        file_character = os.path.basename(file_list[i])[0:3]
        file_loader.import_cloud(file_list[i], [0.1, 0.1, 0.1])

        if organize_by_animation:
            markers[i].append(file_loader.markers)
            gaps[i].append(file_loader.gaps)
            frame_list.append(file_loader.rate)
            character_used.append(file_loader.actors)
            labels.append(file_loader.labels)
        else:
            markers[character_list.index(file_character)].append(file_loader.markers)
            gaps[character_list.index(file_character)].append(file_loader.gaps)

    logging.info('getting distances')
    for i in tqdm(range(len(markers))):
        logging.info(f'character -> {character_list[i]}')
        markers[i] = np.vstack(markers[i])
        gaps[i] = np.vstack(gaps[i])
        #d[i] = tr.get_d(markers[i])
    return markers, frame_list, gaps, labels,character_used


def get_joints(file_list, character_list, organize_by_animation=False):
    file_loader = Loader()

    global_joints = [[] for i in range(len(character_list))]
    local_joints = [[] for i in range(len(character_list))]
    joints_offsets = [[] for i in range(len(character_list))]
    labels_joints = []
    for i in tqdm(range(len(file_list))):
        logging.info(f'get_data -> {file_list[i]}')
        file_character = os.path.basename(file_list[i])[0:3]
        file_loader.import_skeleton(file_list[i], 1)
        if organize_by_animation:
            global_joints[i].append(file_loader.skeleton_transformations)
            local_joints[i].append(file_loader.local_transformations)
            joints_offsets[i].append(file_loader.offsets)
            labels_joints.append(file_loader.label_joints)
        else:
            global_joints[character_list.index(file_character)].append(file_loader.skeleton_transformations)
            local_joints[character_list.index(file_character)].append(file_loader.local_transformations)
            joints_offsets[character_list.index(file_character)].append(file_loader.offsets)

    for i in range(len(character_list)):
        global_joints[i] = np.vstack(global_joints[i])
        local_joints[i] = np.vstack(local_joints[i])
        joints_offsets[i] = np.vstack(joints_offsets[i])

    return global_joints, local_joints, joints_offsets,labels_joints


def get_topology(file):
    file_loader = Loader()
    file_loader.import_skeleton(file, 1)
    return file_loader.topology


def get_markers_configuration(file_list, markers_file_list, character_list):
    file_loader = Loader()

    z = [[] for i in range(len(character_list))]

    for i in tqdm(range(len(file_list))):
        logging.info(f'get_data -> {file_list[i]}')
        file_character = os.path.basename(file_list[i])[0:3]
        raw_csv = np.genfromtxt(file_list[i], delimiter=',')
        raw_csv = raw_csv.reshape((1, raw_csv.shape[0], 1, raw_csv.shape[1]))
        #raw_csv[:, :, :, [1, 2]] = raw_csv[:, :, :, [2, 1]]
        #raw_csv[:, :, :, 0] *= -1

        file_loader.import_cloud(markers_file_list[i], [0.1, 0.1, 0.1])
        markers = file_loader.markers

        current_z = np.repeat(raw_csv, 23, axis=2)
        current_z = np.repeat(current_z, markers.shape[0], axis=0)

        z[character_list.index(file_character)].append(current_z)

    for i in range(len(character_list)):
        z[i] = np.vstack(z[i])

    return z




def get_marker_gaps(file_list, character_list):
    gaps = [[] for i in range(len(character_list))]

    for i in tqdm(range(len(file_list))):
        logging.info(f'get_data -> {file_list[i]}')
        file_character = os.path.basename(file_list[i])[0:3]
        raw_csv = load_csv(file_list[i])
        raw_csv = raw_csv.reshape((raw_csv.shape[0], raw_csv.shape[1])).T
        gaps[i].append(np.abs(raw_csv))

    for i in tqdm(range(len(gaps))):
        gaps[i] = np.vstack(gaps[i])
    gaps = np.asarray(gaps)
    return gaps


def load_csv(file):

    data = pd.read_csv(file, header=None)
    return data.values




def get_rigid_body_groups(file, num_markers):
    raw_csv = np.genfromtxt(file, delimiter=',')
    raw_csv = raw_csv.reshape((num_markers, num_markers))
    return raw_csv

def get_marker_weights():
    w = np.zeros((60, 23))
    w[0, 8] = 1  # head
    w[1, 8] = 1  # head
    w[2, 8] = 1  # head
    w[3, 8] = 1  # head
    w[4, 6] = 1
    w[5, 6] = 1
    w[6, 6] = 1
    w[7, 6] = 1
    w[8, 5] = 1
    w[9, 5] = 1
    w[10, 5] = 1
    w[11, 5] = 1
    w[12, 6] = 1
    w[13, 6] = 1
    w[14, 14] = 1
    w[15, 14] = 1
    w[16, 15] = 1
    w[17, 15] = 1
    w[18, 15] = 1
    w[19, 15] = 1
    w[20, 16] = 1
    w[21, 16] = 1
    w[22, 16] = 1
    w[23, 17] = 1
    w[24, 17] = 1
    w[25, 9] = 1
    w[26, 9] = 1
    w[27, 10] = 1
    w[28, 10] = 1
    w[29, 10] = 1
    w[30, 10] = 1
    w[31, 11] = 1
    w[32, 11] = 1
    w[33, 11] = 1
    w[34, 12] = 1
    w[35, 12] = 1
    w[36, 0] = 1
    w[37, 0] = 1
    w[38, 0] = 1
    w[39, 0] = 1
    w[40, 0] = 1
    w[41, 0] = 1
    w[42, 1] = 1
    w[43, 1] = 1
    w[44, 1] = 1
    w[45, 2] = 1
    w[46, 2] = 1
    w[47, 3] = 1
    w[48, 3] = 1
    w[49, 3] = 1
    w[50, 4] = 1
    w[51, 19] = 1
    w[52, 19] = 1
    w[53, 19] = 1
    w[54, 20] = 1
    w[55, 20] = 1
    w[56, 21] = 1
    w[57, 21] = 1
    w[58, 21] = 1
    w[59, 22] = 1

    return w

def get_rigid_bodies(num_markers):
    rigids = [[0,1,2,3],[4,5,12,14,15,25,26],[14,15,16,17,18,19],[25,26,27,28,29,30],
              [18,19,20,21,22], [29,30,31,32,33],[21,22,23,24],[32,33,34,35],[12,13],
              [8,9,13],[4,5,6,7],[6,7,8,9],[8,9,10,11],[10,11,36,37],[36,37,38,39,40,41],
              [39,41,51,52,53],[38,40,42,43,44],[52,53,54,55],[43,44,45,46],[55,56,57,58],
              [46,47,48,49],[57,58,59],[48,49,50]]

    rigid_bodies = np.zeros((num_markers, len(rigids)))
    for i in range(len(rigids)):
        rigid_bodies[rigids[i], i] = 1

    return rigid_bodies