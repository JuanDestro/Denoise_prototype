import numpy as np
import scipy.linalg
from scipy.spatial.transform import Rotation as R
from collections import deque


def invert_quaternion_w(q):
    result = deque(q)
    result.rotate(-1)
    return np.array(result)


def get_distance(a, b):
    return np.linalg.norm(a-b, axis=1)


def get_closest_point(point_set, point):
    point = np.tile(point, [point_set.shape[0], 1])
    distances = get_distance(point_set, point)
    return np.argmin(distances)


def get_closest_point_list(x_set, p_set):
    # removing the mean location improves the algorithm
    p_set_mean = p_set - np.mean(p_set, axis=0)
    x_set_mean = x_set - np.mean(x_set, axis=0)

    yk = []
    for point in p_set_mean:
        index = get_closest_point(x_set_mean, point)
        yk.append(x_set[index])
        x_set_mean = np.delete(x_set_mean, index, axis=0)
        x_set = np.delete(x_set, index, axis=0)

    return np.array(yk)


def objective_function(q, p_set, x_set):
    if p_set.shape[0] != x_set.shape[0]:
        print('set have different sizes')
        return
    number_of_points = p_set.shape[0]
    mean_squared = 0
    for i in range(number_of_points):
        mean_squared += (np.linalg.norm(x_set[i] - np.dot(convert_to_matrix(q), p_set[i]))**2)
    return mean_squared/number_of_points


def center_of_mass(point_set):
    return np.mean(point_set, axis=0)


def get_cross_covariance(p_set, u_p, x_set, u_x):
    if p_set.shape[0] != x_set.shape[0]:
        print('set have different sizes')
        return
    # converting from homogeneous coordinates
    p_set = p_set[:, :-1]
    u_p = u_p[:-1]
    x_set = x_set[:, :-1]
    u_x = u_x[:-1]

    result = np.zeros((p_set.shape[0], u_p.shape[0], u_x.shape[0]))
    for i in range(p_set.shape[0]):
        result[i] = np.dot(p_set[i].reshape(3, 1), x_set[i].reshape(1, 3))

    return np.mean(result, axis=0) - np.matmul(u_p.reshape(3, 1), u_x.reshape(1, 3))


def compute_quaternion(cross_covariance):
    trace = np.trace(cross_covariance)

    anti_symmetric = cross_covariance - cross_covariance.T
    delta = np.array([anti_symmetric[1, 2], anti_symmetric[2, 0], anti_symmetric[0, 1]])
    first_row = np.concatenate(([trace], delta))
    inner_matrix = cross_covariance + cross_covariance.T - trace*np.identity(cross_covariance.shape[0])

    q_sigma = np.concatenate((delta.reshape(delta.shape[0], 1), inner_matrix), axis=1)
    q_sigma = np.concatenate((first_row.reshape(first_row.shape[0], 1).T, q_sigma))

    eigvals, eigvecs = scipy.linalg.eig(q_sigma)
    quaternion = eigvecs[:, np.argmax(eigvals.real)]

    quaternion *= np.sign(quaternion[0])
    return quaternion


def compute_translation(qr, u_x, u_p):
    u_p = u_p[:-1]
    u_x = u_x[:-1]

    rotation_matrix = R.as_matrix(R.from_quat(invert_quaternion_w(qr)))
    return u_x - np.dot(rotation_matrix, u_p)


def least_square_quaternion(q, p_set, x_set):

    dk = objective_function(q, p_set, x_set)

    u_p = center_of_mass(p_set)
    u_x = center_of_mass(x_set)

    cc = get_cross_covariance(p_set, u_p, x_set, u_x)

    qr = compute_quaternion(cc)
    qt = compute_translation(qr, u_x, u_p)

    qk = np.concatenate((qr, qt))
    return dk, qk


def update_point_set(q, point_set):
    homogeneous_matrix = convert_to_matrix(q)
    return apply_transform(homogeneous_matrix, point_set)


def convert_to_matrix(q):
    rotation_matrix, translation_matrix = np.identity(4), np.identity(4)
    rotation_matrix[:-1,:-1] = R.as_matrix(R.from_quat(invert_quaternion_w(q[0:4])))
    translation_matrix[:-1, -1] = np.array(q[4:])
    return np.dot(translation_matrix, rotation_matrix)


def apply_transform(f, points):
    result = np.zeros((points.shape[0], points.shape[1]))
    for i in range(points.shape[0]):
        result[i] = np.dot(f, points[i])

    return result


def iterative_closest_point(p_set, x_set, allow_shuffling):
    p0 = p_set

    k = 0

    q = np.expand_dims(np.array([1, 0, 0, 0, 0, 0, 0]), axis=0)
    p = np.expand_dims(p0, axis=0)

    tolerance = 0.00001
    delta_error = 1000000
    d = [-1]
    while delta_error >= tolerance:

        y_k = get_closest_point_list(x_set, p[k]) if allow_shuffling else x_set

        d_k, q_k_1 = least_square_quaternion(q[k], p0, y_k)
        q = np.vstack((q, q_k_1))

        p_k_1 = update_point_set(q[k], p0)
        p = np.vstack((p, np.expand_dims(p_k_1, axis=0)))

        d.append(d_k)

        delta_error = np.abs(d[k+1] - d[k])
        k += 1

    return q[k]


def rigid_body_fitting(rigid_body, x, allow_shuffling=False):
    if rigid_body.shape[1] == 3:
        rigid_body = np.concatenate((rigid_body, np.ones((rigid_body.shape[0], 1))), axis=1)

    if x.shape[1] == 3:
        x = np.concatenate((x, np.ones((x.shape[0], 1))), axis=1)

    q = iterative_closest_point(rigid_body, x, allow_shuffling)
    return convert_to_matrix(q)

