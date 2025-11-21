import numpy as np
from scipy.spatial.transform import Rotation as R

def rebuild_skeleton_windowed(motiondb, skeleton_template):
    j = skeleton_template[0].shape[1]
    motion_total = []
    for w in range(motiondb.shape[0]):
        quat = motiondb[w][:, 0:23, :].reshape((motiondb[w].shape[0] * j, 4))
        rotation = R.as_matrix(R.from_quat(quat)).reshape((motiondb[w].shape[0], j, 3, 3))
        translation = skeleton_template[w]
        motion_window = np.zeros((motiondb[w].shape[0], 23, 4, 4))
        motion_window[:,:,0:3,0:3] = rotation
        motion_window[:,:,:,3] = translation
        motion_window[:, 0, :,3] = motiondb[w][:,23]
        motion_total.append(motion_window)
    return np.asarray(motion_total)


def rebuild_skeleton(motiondb, skeleton_template):
    j = skeleton_template.shape[1]
    quat = motiondb[:, 0:23, :].reshape((motiondb.shape[0] * j, 4))
    rotation = R.as_matrix(R.from_quat(quat)).reshape((motiondb.shape[0], j, 3, 3))
    translation = skeleton_template
    motion_window = np.zeros((motiondb.shape[0], 23, 4, 4))
    motion_window[:,:,0:3,0:3] = rotation
    motion_window[:,:,:,3] = translation
    motion_window[:, 0, :,3] = motiondb[:,23]
    return motion_window


def move_to_globalspace(motion_total,t_pose):
    motion_t_pose = t_pose.motion
    motion_globalspace = t_pose.bonespace_to_globalspace(motion_total, motion_t_pose)
    return motion_globalspace
