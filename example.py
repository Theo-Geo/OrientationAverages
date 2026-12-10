# -*- coding: utf-8 -*-

import numpy as np
import sys; sys.path.append("./app") # can be omited if package is installed
from orientation_averages import (symmetry_average, RMS_metric_distance,
                                  quaternions_to_rotation_matrix)


#%% load CPO data from example in toy odfs
input_name = "CPO-DDRX"

cpo_data = np.genfromtxt("toy_odfs/" + input_name + "-quaternion.dat", skip_header=1)
ids = np.unique(np.int64(cpo_data[:,0]))
id_mask = cpo_data[:,0] == ids[0]

quat_array = cpo_data[id_mask, 2:]
volume_fraction = cpo_data[id_mask, 1] 

#%% compute average 

ave_quat = symmetry_average(quat_array, volume_fraction, 
                            sym_group="orthorhombic", euclid=True)

print("The average orientation is: ", ave_quat)
print("as an active rotation matrix: \n", quaternions_to_rotation_matrix(ave_quat))


#%% evaluate performance

RMS_geodesic = RMS_metric_distance(quat_array, ave_quat, volume_fraction,
                            sym_group="orthorhombic", euclid=False, deg=True)

print(f"The RMS geodesic distance is: {RMS_geodesic:.2f}°")
