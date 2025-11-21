import numpy as np
import transform as tr
import os
from loader import Loader
from tqdm import tqdm
import logging
from scipy.spatial.transform import Rotation as R
from pathlib import Path
import yaml
from rigid_body_fitting import rigid_body_fitting

def make_list_files(folder, fmt):
    return [os.path.join(folder,f) for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)) and f.endswith(fmt)]


config = yaml.safe_load(open('params.yaml'))

# Folders
VERSION = config['version']
OUTPUTFOLDER = config['general']['output_folder']
SUBDIRECTORY = 'train'
DATAFOLDER = config['general']['data_folder']
LOCAL_DIRECTORY = config['convert_to_local']['folder']

BVH_LIST = make_list_files('database/BVH', '.bvh')
MARKERS_LIST = make_list_files('database/Unclean/C3D', '.c3d')
RIGID_BODY = 'rigid_body.npz'

LOCAL_DATA = 'local_windowed.npz'


def get_motions(bvh_list, window_size=64, step=32):
    loader = Loader()
    motion_total = []
    offsets_windows = []
    for i in tqdm(range(len(bvh_list))):
        logging.info(f'get_data -> {bvh_list[i]}')

        loader.import_skeleton(bvh_list[i], 1)
        joints = loader.local_transformations
        offsets = loader.offsets
        N = joints.shape[0]
        j = joints.shape[1]

        windows_count = np.int(np.ceil(N / step))

        for w in range(windows_count):
            frames = joints[w * step: min(w * step + window_size, N)]
            motion_frame = np.zeros((frames.shape[0], j + 1, 4))

            offset_frames = offsets[w * step: min(w * step + window_size, N)]
            offsets_windows.append(offset_frames)

            rot = frames[:, :, 0:3, 0:3].reshape(frames.shape[0] * j, 3, 3)
            q = R.as_quat(R.from_matrix(rot)).reshape(frames.shape[0], j, 4)
            root_t = frames[:, 0, :, -1]

            motion_frame[:, :j] = q
            motion_frame[:, j] = root_t
            motion_total.append(motion_frame)

    return motion_total, offsets_windows


def get_markers(marker_list, window_size=64, step=32):
    loader = Loader()
    markers = []
    for i in tqdm(range(len(marker_list))):
        logging.info(f'get_data -> {marker_list[i]}')

        loader.import_cloud(marker_list[i], [0.1, 0.1, 0.1])
        anim_markers = loader.markers
        N = anim_markers.shape[0]
        m = anim_markers.shape[1]

        windows_count = np.int(np.ceil(N / step))

        for w in range(windows_count):
            windows = anim_markers[w * step: min(w * step + window_size, N)]
            markers.append(windows)

    return markers


def get_window_root_motion(rigid_body, reference_markers):
    f = np.identity(4)
    best_angle = np.pi
    for frame in range(len(reference_markers)):
        frame_f = rigid_body_fitting(rigid_body, reference_markers[frame])
        current_angle = np.linalg.norm(R.as_rotvec(R.from_matrix(frame_f[:3, :3])))
        if current_angle < best_angle:
            f = frame_f
            best_angle = current_angle
    return f


def convert_to_local(f, motion):
    for w in range(len(motion)):

        motion_root_tr = motion[w][:, -1, :3].reshape((motion[w].shape[0], 3, 1))
        motion_root_r = R.as_matrix(R.from_quat(motion[w][:, 0]))
        filler = np.tile(np.array([0, 0, 0, 1]), [motion_root_tr.shape[0], 1]).reshape((motion_root_tr.shape[0], 1, 4))
        root_transform = np.concatenate((motion_root_r, motion_root_tr), axis=2)
        root_transform = np.concatenate((root_transform, filler), axis=1).reshape((root_transform.shape[0], 1, 4, 4))

        f_window = np.tile(f[w], [motion_root_tr.shape[0], 1, 1])
        local_root = tr.transform_to_local(f_window, root_transform).reshape(motion_root_tr.shape[0], 4, 4)

        local_tr = local_root[:, :, -1]
        local_r = R.as_quat(R.from_matrix(local_root[:, :3, :3]))

        motion[w][:, -1, :] = local_tr
        motion[w][:, 0] = local_r

    return motion


global_motion, offsets_total = get_motions(BVH_LIST)
markers = get_markers(MARKERS_LIST)


rigid_body = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / RIGID_BODY, allow_pickle=True)['var_name']

ones = np.ones((6, 1))
rigid_body = np.hstack((rigid_body, ones))

F = []
for w in range(len(markers)):
    F.append(get_window_root_motion(rigid_body, markers[w][:, 36:42]))

local_data = convert_to_local(F,global_motion)

np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / LOCAL_DIRECTORY / LOCAL_DATA, var_name=local_data)
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / 'offsets_total.npz', var_name=offsets_total)