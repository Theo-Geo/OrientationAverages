import numpy as np
from numba import njit
from .quaternion_utils import (SO3_metric, symmetrize_wrt_ref,
                               rotation_matrix_to_quaternion)


# objective function of a symmetrized quaternion array and their mean
@njit
def objective_fct(quat_sym, q_mean, weights, euclid=False): 
    obj = 0
    for i in range(len(quat_sym)):
        obj += weights[i]*SO3_metric(quat_sym[i], q_mean, euclid)**2
    return obj/np.sum(weights)

@njit
def RMS_metric_distance(quat_array, q_mean, weights,
                        sym_group="orthorhombic", euclid=False, deg=False):
    geo = 0
    for i in range(len(quat_array)):
        q_sym = symmetrize_wrt_ref(quat_array[i], q_mean, sym_group, euclid)
        geo += weights[i]*SO3_metric(q_sym, q_mean, euclid, deg)**2
    return np.sqrt(geo/np.sum(weights))
    

def objective_fct_rotation(rotation_matrix_array, mean_rotation, weights, 
                           sym_group="orthorhombic", euclid=False): 
    quaternion_array = np.array([rotation_matrix_to_quaternion(R) 
                                 for R in rotation_matrix_array])
    q_mean = rotation_matrix_to_quaternion(mean_rotation)
    q_sym = np.array([symmetrize_wrt_ref(q, q_mean, sym_group, euclid) 
                      for q in quaternion_array])
    obj = 0
    for i in range(len(quaternion_array)):
        obj += weights[i]*SO3_metric(q_sym[i], q_mean, euclid)**2
    return obj/np.sum(weights)

