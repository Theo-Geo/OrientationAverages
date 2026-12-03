#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
rng = np.random.default_rng(seed=42)
import unittest

#import sys; sys.path.append("../app")
from ..src.quaternion_utils import (axis_angle_to_quaternion, 
                                    quaternion_to_axis_angle, 
                                    quaternions_to_rotation_matrix, 
                                    rotation_matrix_to_quaternion)

class TestConversions(unittest.TestCase):
    
    def test_quat_rotmat(self): 
        quat = 2*rng.random(4)-1; quat /= np.sqrt(np.sum(quat**2))
        R = quaternions_to_rotation_matrix(quat)
        quat_new = rotation_matrix_to_quaternion(R)
        self.assertTrue(all(np.abs(quat - quat_new)<1e-12) ^
                        all(np.abs(quat + quat_new)<1e-12))
        R_new = quaternions_to_rotation_matrix(quat_new)
        for i in range(3):
            for j in range(3): 
                self.assertAlmostEqual(R[i,j], R_new[i,j])
    
    def test_quat_rotmat_180deg_rotation(self):
        for quat in np.eye(4)@np.diag([1,-1, 1,-1]):
            R = quaternions_to_rotation_matrix(quat)
            quat_new = rotation_matrix_to_quaternion(R)
            self.assertTrue(all(np.abs(quat - quat_new)<1e-12) ^
                            all(np.abs(quat + quat_new)<1e-12), 
                            f"{quat}, {quat_new}")
            R_new = quaternions_to_rotation_matrix(quat_new)
            for i in range(3):
                for j in range(3): 
                    self.assertAlmostEqual(R[i,j], R_new[i,j])
        
    def test_axis_angle(self):
        quat = 2*rng.random(4)-1; quat /= np.sqrt(np.sum(quat**2))
        axis, angle = quaternion_to_axis_angle(quat)
        quat_new = axis_angle_to_quaternion(axis, angle)
        self.assertTrue(all(np.abs(quat - quat_new)<1e-12) ^
                        all(np.abs(quat + quat_new)<1e-12))
        axis_new, angle_new = quaternion_to_axis_angle(quat_new)
        for j in range(3): self.assertAlmostEqual(axis[j], axis_new[j])
        self.assertAlmostEqual(angle, angle_new)

class TestSymmetrization(unittest.TestCase): 
    def test_SO3_metric(self):
        pass

#if __name__=="__main__":
#    unittest.main()

