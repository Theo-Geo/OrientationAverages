#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np 
from scipy.stats import vonmises_fisher, uniform_direction
from mtex import (crystalFrame, orientation, Miller, uniformODF,
                  plotPF, unimodalODF, degree, hold)
seed = 42
rng = np.random.default_rng(seed=seed)

#%%

def sample_multimodal_odf(N_grains, means, halfwidth, sym_group, 
                          optimal = True): 
    if sym_group=="orthorhombic":   cs = crystalFrame("222")
    elif sym_group=="triclinic":    cs = crystalFrame("1")
    else: cs = crystalFrame(sym_group)
    
    odf = 0*uniformODF(cs)
    
    for mean in np.atleast_2d(means):
        ori = orientation(mean, cs)
        odf += unimodalODF(ori, halfwidth = halfwidth * degree)
    
    if optimal: return odf.optimalSample(N_grains).data
    else:       return odf.discreteSample(N_grains).data
    
def generate_texture_vmf(N_grains, mean, spread):
    assert np.abs(spread - 180)>1e-12, "spread cannot be 180°" 
    sigma_sq = 2*(1 - np.cos(np.deg2rad(spread)))
    kappa = 1/sigma_sq
    vmf = vonmises_fisher(mean, kappa)    
    
    return vmf.rvs(N_grains)

def sample_uniform_odf(N_grains): 
    uniform_dist = uniform_direction(4)
    return uniform_dist.rvs(N_grains)

def apply_sym_group_random(quat_array, sym_group): 
    
    if sym_group == "orthorhombic":
        quat_sym = np.empty_like(quat_array)
        for i, quat in enumerate(quat_array):
            p = np.random.random()
            # q*g_i where gi = {identity, +/-i, +/-j, +/-k }
            if   p < 0.25:  quat_sym[i] = np.copy(quat)
            elif p < 0.5:   quat_sym[i] = np.array([-quat[1], quat[0], 
                                                  quat[3],-quat[2]])
            elif p < 0.75:  quat_sym[i] = np.array([-quat[2],-quat[3],
                                                  quat[0], quat[1]])
            else:           quat_sym[i] = np.array([-quat[3], quat[2],
                                                    -quat[1], quat[0]])

        return quat_sym
                
    elif sym_group =="triclinic": 
        return quat_array 
    else: raise NotImplementedError(sym_group," is not a valid symmetry group")
