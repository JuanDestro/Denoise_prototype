import numpy as np
from numba import jit

from scipy.spatial.transform import Rotation

def transform_to_local(F, Y):
    Finv = np.linalg.inv(F)
    a = np.zeros_like(Y)
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            a[i, j] = (Finv[i].dot(Y[i, j]))
    return a

def transform_from_local(F, Y):
    a = np.zeros_like(Y)
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            a[i, j] = (F[i].dot(Y[i, j]))
    return a

def transform_from_local_delta(F, Y, delta_location):
    a = np.zeros_like(Y)
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            a[i, j] = ((F[i].dot(delta_location)).dot(Y[i, j]))
    return a

def transform_to_local_delta(F, Y, delta_location):
    Finv = np.linalg.inv(F)
    deltainv = np.linalg.inv(delta_location)
    a = np.zeros_like(Y)
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            a[i, j] = ((deltainv.dot(Finv[i])).dot(Y[i, j]))
    return a

def normalize_3d(x):
    y = []
    norms =[]
    for n in x:
        temp, temp_nor = normalize_2d(n)
        y.append(np.array(temp))
        norms.append(np.array(temp_nor))
    y = np.array(y)
    norms = np.array(norms)
    return y, norms

def normalize_2d(x):
    temp = []
    temp_nor = []
    for m in x:
        nor = np.linalg.norm(m)
        temp_nor.append(nor)
        temp.append(m / nor)
    temp = np.array(temp)
    temp_nor = np.array(temp_nor)
    return temp, temp_nor


def get_d(a):
    a = a[:, :, :-1]
    f = np.zeros((a.shape[0], a.shape[1], a.shape[1]))
    for n in range(a.shape[0]):
        repeated_marker = np.tile(a[n].T, (a.shape[1], 1)).T.reshape(a.shape[1] * a.shape[1], a.shape[2])
        repeated_matrix = np.tile(a[n], (a.shape[1], 1)).reshape(a.shape[1] * a.shape[1], a.shape[2])
        f[n] = np.linalg.norm(repeated_marker - repeated_matrix, axis=1).reshape(a.shape[1], a.shape[1])
    return f


def get_max_d(array):
    return np.max(array, axis=0)


def get_min_d(array):
    return np.min(array, axis=0)


def get_mean(array):
    return np.mean(array, axis=0)


def get_std(array):
    return np.std(array, axis=0)


def outlier_removal(dunclean, delta=2):
    dremove = np.zeros((dunclean.shape[0], dunclean.shape[1]))
    boolmax = np.zeros((dunclean.shape[1]), dtype=bool)
    boolmin = np.zeros((dunclean.shape[1]), dtype=bool)
    for n in range(dunclean.shape[0]):
        dunclean_sum = np.apply_along_axis(sum, 1, dunclean[n])
        dunclean_sum_mean = np.mean(dunclean_sum)
        dunclean_sum_std = np.std(dunclean_sum)
        boolmin = dunclean_sum < (dunclean_sum_mean-(delta*dunclean_sum_std))
        boolmax = dunclean_sum > (dunclean_sum_mean+(delta*dunclean_sum_std))
        for i in range(dunclean.shape[1]):
            if boolmin[i] or boolmax[i]:
                dremove[n][i] = 1
    return dremove

def apply_outlier_removal(dremove, markers_unclean):
    for n in range(markers_unclean.shape[0]):
        for i in range(markers_unclean.shape[1]):
            if (dremove[n][i] == 1):
                markers_unclean[n][i] = [0, 0, 0, 1]
    return markers_unclean

def batch_auto_reshape(x, fn, shape_in, shape_out):
    reshape = x.ndim - len(shape_in) > 1
    xx = x.reshape(-1, *shape_in) if reshape else x
    y = fn(xx)
    return y.reshape(x.shape[: -len(shape_in)] + shape_out) if reshape else y


def A2E(A, order="xyz", degrees=False):
    return batch_auto_reshape(
        A,
        lambda x: Rotation.from_rotvec(x).as_euler(order, degrees=degrees),
        (3,),
        (3,),
    )

def E2R(theta, order = "xyz"):
    return Rotation.from_euler(order, theta).as_matrix()


def get_rigid_body(markers_T):
    rigid_body_T = markers_T[0, 36:42, :]
    rigid_body_T = rigid_body_T[:, :-1]
    point_center_T = rigid_body_T.mean(axis=0)
    vector_origin_T = rigid_body_T - point_center_T
    rigid_body_T_norm, _ = normalize_2d(vector_origin_T)


    return rigid_body_T_norm

def create_local_reference_frame(markers, skel_trans_t, rigid_body_T, point_center_T):
    #vector_origin_T_norm, vector_origin_n_norm, point_center_n, delta_location_matrix = get_rigid_body(markers, markers_T, skel_trans_t)
    rigid_body = markers[:, 36:42, :]
    rigid_body = rigid_body[:, :, :-1]


    joint_hips_location = skel_trans_t[0, 0, 0:3, 3]

    point_center_n = np.array([f.mean(axis=0) for f in rigid_body])
    #point_center_T = rigid_body_T.mean(axis=0)
    delta_location = joint_hips_location - point_center_T
    delta_location = np.append(delta_location, 1)
    delta_location_matrix = np.identity(4)
    delta_location_matrix[:, 3] = delta_location

    ## calculate vector origin to vertex
    vector_origin_T = rigid_body_T

    vector_origin_n = []
    for n in range(len(rigid_body)):
        vector_origin_n.append(rigid_body[n] - point_center_n[n])
    vector_origin_n = np.array(vector_origin_n)
    # normalize vectors
    vector_origin_T_norm, _ = normalize_2d(vector_origin_T)

    vector_origin_n_norm, _ = normalize_3d(vector_origin_n)

    # calculate rotation by cross between T-Pose N-frames normalized
    rotation_rigid_body = []
    for n in vector_origin_n_norm:
        rotation_rigid_body.append(np.cross(vector_origin_T_norm, n))
    rotation_rigid_body = np.array(rotation_rigid_body)
    # calculate axis and angle
    rotation_rigid_body_norm, magnitude_rotation_rigid_body = normalize_3d(rotation_rigid_body)
    angle = np.arcsin(magnitude_rotation_rigid_body)
    # create Axis
    axis = np.zeros((angle.shape[0], angle.shape[1], rotation_rigid_body_norm.shape[-1]))
    for i in range(rotation_rigid_body_norm.shape[0]):
        for m in range(rotation_rigid_body_norm.shape[1]):
            axis[i][m] = (angle[i][m] * (rotation_rigid_body_norm[i][m]))
    # convert to euler angles
    angle_euler = np.zeros((axis.shape[0], axis.shape[1], axis.shape[2]))
    for n in range(axis.shape[0]):
        for m in range(axis.shape[1]):
            angle_euler[n][m] = A2E(axis[n][m], order="xyz")

    # sacar el promedio de los 6 arrays en el eje vertical(eje z)-oprden 630
    angle_euler_mean = angle_euler.mean(axis=1)

    # crear un array de 3 (0, 0 , promedio de arriba)-orden 630*3
    angle_euler_Z = angle_euler_mean.copy()
    angle_euler_Z[:, [0, 2]] = 0
    # coger la matriz anterior convertirla en matriz de rotacion-orden 630*3*3
    matrix_rotation = np.zeros((angle_euler_Z.shape[0], 3, 3))

    for n in range(angle_euler_Z.shape[0]):
        matrix_rotation[n] = E2R(angle_euler_Z[n], order="xyz")

    # calculate delta location = translation
    trans_rigid_body = point_center_n
    #   [R11, R12, R13, X
    #   R21, R22 R23, Y
    #   R31, R32, R33, Z
    #   0, 0, 0, 1]
    # create F[]
    F = np.zeros((matrix_rotation.shape[0], 4, 4))
    filler = np.array([0, 0, 0, 1])
    filler = filler.reshape(1, 4)
    for n in range(matrix_rotation.shape[0]):
        translation = trans_rigid_body[n].reshape(3, 1)
        matrix_rotation_translation = np.array(np.concatenate((matrix_rotation[n], translation), axis=1))
        F[n] = np.concatenate((matrix_rotation_translation, filler), axis=0)

    # F = []
    # for i in trans_rigid_body:
    #    ident = np.eye(4)
    #    ident[:-1, -1] = i
    #    F.append(ident)
    # F = np.array(F)
    Fdelta = np.zeros((matrix_rotation.shape[0], 4, 4))
    for n in range(F.shape[0]):
        Fdelta[n] = F[n].dot(delta_location_matrix)

    return Fdelta


'''def create_local_reference_frame(markers, markers_T,  skel_trans, skel_trans_t, rigid_body):

    F, Fdelta, delta_location_matrix, matrix_rotation = create_local_reference_frame_to_inference(markers, markers_T, skel_trans_t,rigid_body)
    
    skel_locations = skel_trans[:, 0, 0:3, 3]
    Fmix = np.zeros((matrix_rotation.shape[0], 4, 4))
    filler = np.array([0, 0, 0, 1])
    filler = filler.reshape(1, 4)
    for n in range(matrix_rotation.shape[0]):
        matrix_rotation_translation = np.array(
            np.concatenate((matrix_rotation[n], skel_locations[n].reshape(3, 1)), axis=1))
        Fmix[n] = np.concatenate((matrix_rotation_translation, filler), axis=0)
        
    return F, Fmix, Fdelta, delta_location_matrix'''



def pre_weighted_local_offsets(z, w):
    pre_weight = np.zeros((z.shape[0], z.shape[1], 3))
    for n in range(z.shape[0]):
        for j in range(z.shape[2]):
            pre_weight[n] += np.multiply(w[:, j].reshape(z.shape[1], 1), z[n, :, j, :])
    return pre_weight


