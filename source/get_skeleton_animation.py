import numpy as np
import transform as tr
import os
from tqdm import tqdm
import logging
from scipy.spatial.transform import Rotation as R
from pathlib import Path
import yaml
from rigid_body_fitting import rigid_body_fitting
from loader import Loader
import skeleton_utils as sku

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
USE_YM = True
skeleton_template = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / 'skeleton_template.npz',allow_pickle=True)['var_name']

t_pose = Loader()
t_pose.import_skeleton('C:/PythonScripts/ProjectDenoise/denoise/T-Pose.bvh', 1)
motion_t_pose = t_pose.motion


def remove_window_different(skeleton_template):
    skeleton_template_new = []
    for w in range(skeleton_template.shape[0]):
        if (skeleton_template[w].shape[0] == 64):
            skeleton_template_new.append(skeleton_template[w])
    return skeleton_template_new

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
        if np.abs(current_angle) < best_angle:
            f = frame_f
            best_angle = current_angle
    return f


def convert_to_global(f, motion):
    motion_global = []
    for w in range(len(motion)):
        f_window = np.tile(f[w], [motion[w].shape[0], 1, 1])
        root_transform = motion[w][:,0,:,:].reshape((motion[w].shape[0], 1, 4, 4))
        global_root = tr.transform_from_local(f_window,root_transform).reshape(motion[w].shape[0], 4, 4)
        motion[w][:,0] = global_root
        #motion_global.append(tr.transform_from_local(f_window, motion[w]))

    return motion

def get_mean_window(joints_current, joints_previously, window_size=64, step=32):
    joints_current_r = joints_current[:,:,:3,:3]
    joints_current_r = R.from_matrix(joints_current_r.reshape((joints_current.shape[0]*joints_current.shape[1], 3, 3)))
    joints_current_e = joints_current_r.as_euler('zxy', degrees=True).reshape((joints_current.shape[0],joints_current.shape[1], 3))
    joints_current_tr = joints_current[:,:,:,3]
    joints_previously_r = joints_previously[:, :, :3, :3]
    joints_previously_r = R.from_matrix(joints_previously_r.reshape((joints_previously.shape[0] * joints_previously.shape[1], 3, 3)))
    joints_previously_e = joints_previously_r.as_euler('zxy', degrees=True).reshape((joints_previously.shape[0], joints_previously.shape[1], 3))
    joints_previously_tr = joints_previously[:,:,:,3]
    mean_euler = np.mean([joints_current_e, joints_previously_e], axis=0)
    mean_euler = R.as_matrix(R.from_euler('zxy', mean_euler.reshape((joints_current.shape[0]*joints_current.shape[1], 3)), degrees=True))
    mean_r = mean_euler.reshape((joints_current.shape[0], joints_current.shape[1], 3, 3))
    mean_tr = np.mean([joints_current_tr, joints_previously_tr], axis=0)
    mean_complete = np.zeros((joints_current.shape[0],joints_current.shape[1],joints_current.shape[2],joints_current.shape[3]))
    mean_complete[:, :, :, -1] = mean_tr
    mean_complete[:, :, :3,:3] = mean_r
    #mean_complete = np.mean([joints_current, joints_previously], axis=0)
    return mean_complete

def remove_window(joints, window_size=64, step=32):
    joints_complete = []
    isfirst_window = True
    for w in range(len(joints)):
        if(isfirst_window):
            joints_complete.append(joints[w][0:step])
            isfirst_window = False
        elif(joints[w].shape[0] == window_size or joints[w].shape[0] > step):
            joints_complete.append(get_mean_window(joints[w][0:step],joints[w-1][step:window_size]))
        else:
            joints_complete.append(get_mean_window(joints[w],joints[w-1][step:(step+joints[w].shape[0])]))
            isfirst_window = True

    joints_complete = np.asarray(joints_complete)
    joints_complete = np.vstack(joints_complete)

    return joints_complete


markers = get_markers(MARKERS_LIST)
markers = np.asarray(markers)

if(USE_YM):
    ym = np.load('C:/PythonScripts/ProjectDenoise/denoise/processed_data/all_anim/train/data/predictionYM.npz')['var_name']
    motiondb = []
    for window in range(ym.shape[0]):
        motiondb.append(ym[window].reshape(64, 24, 4))
    motiondb = np.asarray(motiondb)
    skeleton_template = remove_window_different(skeleton_template)
    skeleton_template = np.asarray(skeleton_template)
    markers = remove_window_different(markers)
else:
    motiondb = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / LOCAL_DIRECTORY / LOCAL_DATA, allow_pickle=True)['var_name']

motion_total = sku.rebuild_skeleton(motiondb, skeleton_template)



rigid_body = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / RIGID_BODY, allow_pickle=True)['var_name']

ones = np.ones((6, 1))
rigid_body = np.hstack((rigid_body, ones))

F = []
for w in range(len(markers)):
    F.append(get_window_root_motion(rigid_body, markers[w][:, 36:42]))

joints_global = convert_to_global(F, motion_total)
joints_global = remove_window(joints_global)
joints_global = sku.move_to_globalspace(joints_global, t_pose)


np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / 'joints_global_test.npz', var_name=joints_global)

print('end')