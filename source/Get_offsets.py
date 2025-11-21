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

TYPE_DATA = 'Clean'
C3D_DIR = Path.cwd()/'database_ubisoft'
C3D_LIST = make_list_files(C3D_DIR, '.c3d')
C3D_LIST.sort()
BVH_DIR = Path.cwd()/'database_SFU'
BVH_LIST = make_list_files(BVH_DIR, '.bvh')
BVH_LIST.sort()
characters_import = get_character_list(C3D_LIST)

markers, rates, gaps,labels = dw.get_markers(C3D_LIST, characters_import, organize_by_animation=True)
#markers[0]=markers[0][:,12:53]
labels=['ARIEL', 'LFHD', 'RBHD', 'C7', 'CLAV', 'LFSH', 'LBSH', 'LUPA','LELB', 'LOWR', 'LIWR', 'LIHAND', 'RFSH', 'RBSH', 'RUPA', 'RELB','ROWR', 'RIWR', 'RIHAND', 'LFWT', 'BACKLEFT', 'LBWT', 'RFWT','BACKRIGHT', 'RBWT', 'LHIP', 'LKNE', 'LSHN', 'LANK', 'LHEL','LMT5', 'LMT1', 'LTOE', 'RHIP', 'RKNE', 'RSHN', 'RANK', 'RHEL','RMT5', 'RMT1', 'RTOE']
labels=np.asarray(labels)
#export_markers = Loader()
#export_markers.export_cloud(markers[0], 'F:/Python_projects/denoise/denoise/database_CMU/totest/test_cordinate_system.c3d', [10, 10, 10], 120, labels)

global_joints, local_joints, joints_offsets,labels_joints = dw.get_joints(BVH_LIST, characters_import, organize_by_animation=True)
#np.savetxt('F:/Python_projects/denoise/denoise/database_SFU/joints_offsets.csv', joints_offsets[0][0], delimiter=',')
#global_joints=np.load('F:/Python_projects/denoise/denoise/database_SFU/global_joints.npz', allow_pickle=True)['var_name']
dist_matrix=np.zeros((len(markers),markers[0].shape[0],markers[0].shape[1],global_joints[0].shape[1]))
dist_matrix_vect=np.zeros((len(markers),markers[0].shape[0],markers[0].shape[1],global_joints[0].shape[1],3))
z=np.zeros((len(markers),markers[0].shape[0],markers[0].shape[1],global_joints[0].shape[1],4))
Recalculate=True
if(Recalculate):
    for i in range(len(markers)):
        for n in range(markers[i].shape[0]):
            for m in range(markers[i][n].shape[0]):
                for j in range(global_joints[i][n].shape[0]):
                    z[i][n, m, j] = np.dot(np.linalg.inv(global_joints[i][n][j]), markers[i][n][m])
                    dist_matrix[i][n,m,j]=np.linalg.norm(global_joints[i][n][j][:,3][0:3]-markers[i][n][m][0:3])

    z_mean = np.nanmean(z[0], axis=0)
    np.savez_compressed(('F:/Python_projects/denoise/denoise/database_SFU/offsets_Z_mean_motive.npz'), var_name=z_mean)
else:
    z_mean=np.load('F:/Python_projects/denoise/denoise/database_SFU/offsets_Z_mean_motive.npz', allow_pickle=True)['var_name']

weights= np.genfromtxt('F:/Python_projects/denoise/denoise/database_SFU/Weights_joints_motive_SFU.csv', delimiter=',')
weights[0,0]=0
dist_matrix_mean=np.nanmean(dist_matrix[0], axis=0)
dist_matrix_vect_mean=np.nanmean(dist_matrix_vect[0], axis=0)
dist_matrix_std=np.nanstd(dist_matrix[0], axis=0)
matrix_std_ones = np.copy(dist_matrix_std)
min_std=matrix_std_ones.min(axis=1)
for m in range(min_std.shape[0]):
    matrix_std_ones[m][matrix_std_ones[m]==min_std[m]]=1
matrix_std_ones[matrix_std_ones!=1]=0
offsets=[]
for o in range(z_mean.shape[0]):
    index_joint=np.argmax(weights[o])
    offsets.append(z_mean[o,index_joint,0:3])
offsets=np.asarray(offsets)

np.savez_compressed(('F:/Python_projects/denoise/denoise/database_SFU/offsets_CMU_motive.npz'), var_name=offsets)
np.savez_compressed(('F:/Python_projects/denoise/denoise/database_SFU/global_joints.npz'), var_name=global_joints)
np.savez_compressed(('F:/Python_projects/denoise/denoise/database_SFU/weights_one_joints.npz'), var_name=weights)
np.savez_compressed(('F:/Python_projects/denoise/denoise/database_SFU/offsets_mean_CMU_motive.npz'), var_name=dist_matrix_vect_mean)
np.savez_compressed(('F:/Python_projects/denoise/denoise/database_SFU/dist_matrix_mean_motive.npz'), var_name=dist_matrix_vect_mean)
np.savetxt('F:/Python_projects/denoise/denoise/database_SFU/offsets_SFU_motive.csv', offsets, delimiter=',')


