#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np 
from matplotlib import pyplot as plt
import time
import os

import sys; sys.path.append("../app/")
from orientation_averages import (quaternions_to_rotation_matrix, 
                                  rotation_matrix_to_quaternion,
                                  objective_fct_rotation, SO3_metric,
                                  markley_average, wrapper_of,
                                  symmetry_average, symmetry_average_approx, 
                                  bingham_average, RMS_metric_distance)

def measure_time(fct, *args, **kwargs): 
    run_time = np.empty(4, dtype=float)
    
    t0 = time.time()
    for i in range(4): 
        out = fct(*args, **kwargs)
        run_time[i] = time.time() - t0
        t0 = time.time()
    return out, np.min(run_time)

def pm_mean(arr): 
    mean = np.mean(arr)
    std = np.std(arr, ddof=1)
    return mean-std, mean, mean+std

#%% load and define data 

input_name = "CPO-DDRX"

cpo_data = np.genfromtxt(input_name + "-quaternion.dat", skip_header=1)
ids = np.unique(np.int64(cpo_data[:,0]))
N_samples = len(ids)

# plotting specifications
names = ["corrected bingham avg.",
         "markley average",
         "sym. avg. guess min obj.",
         "sym. avg. guess max outlier"]

colors = ["k", "tab:red", "tab:blue", "tab:green"]

use_euclid = True
symmetry_group = "orthorhombic"
plot_deg = True
use_mean_std = True
use_vf = False
use_random_masking = True
if plot_deg: xlab = "weighted RMS geodesic (°)"
else:        xlab = "weighted RMS geodesic (rad)"
max_geo = 100 


folder = ("../plots/" + input_name + "_stats_" +
          ("euclidean_" if use_euclid else "geodesic_") + 
          ("rand_masking_" if use_random_masking else "") +
          ("weighted/" if use_vf else "unit_weights/"))

if not os.path.exists(folder): os.makedirs(folder)
    
# which volume fractions to include 
fractions = np.array([0, 25, 50, 75, 85, 90, 95, 97, 98, 99, 99.5])
plot_fig  = np.array([1,  0,  1,  0,  0,  1,  0,  0,  0,  1,    1])

#fractions = np.array([90, 95, 97, 98, 99, 99.5])
#plot_fig  = np.array([1,  0,  0,  0,  1,    1])

#%%

run_time_stats = np.empty((len(fractions), 4, 3))
RMS_metric_stats  = np.empty((len(fractions), 4, 3))
 
N_grains = np.empty_like(fractions, dtype=int)

for j0, p_ in enumerate(fractions):
    
    print(f"current p: {p_}")
    
    run_times  = np.empty((N_samples, 4), dtype=float)
    RMS_metric = np.empty((N_samples, 4), dtype=float)
    means = np.empty((4, 4), dtype=float)
    
    for i0, id_ in enumerate(ids):
        
        id_mask = cpo_data[:,0] == id_
        quat_array = cpo_data[id_mask, 2:]
        if use_random_masking: vf = np.random.rand(len(quat_array))
        else: vf = cpo_data[id_mask, 1] 
        
        # reduce number of points if wanted
        mask = vf > np.percentile(vf, p_)
        N_grains[j0] = np.sum(mask)
        
        quat_array = quat_array[mask]
        vf = vf[mask] if use_vf else np.ones_like(vf[mask])
        
        R_mats = np.array([quaternions_to_rotation_matrix(q).T 
                           for q in quat_array])
        
        # bingham average
        R_bing, run_times[i0,0] = measure_time(bingham_average, R_mats, vf)
        
        means[0] = rotation_matrix_to_quaternion(R_bing)
    
        # # # quaternion averages # # # 
        means[1], run_times[i0,1] = measure_time(markley_average, 
                                                 quat_array, vf) 
        
        means[2], run_times[i0,2] = measure_time(symmetry_average, 
                                             quat_array, vf, 
                                             euclid=use_euclid)
        
        means[3], run_times[i0,3] = measure_time(symmetry_average_approx,
                                             quat_array, vf, 
                                             guess = "outlier",
                                             euclid=use_euclid)
        
        RMS_metric[i0,:] = np.array([RMS_metric_distance(quat_array, mean,
                                        vf, sym_group="orthorhombic",
                                        euclid=False, deg=plot_deg) 
                                     for mean in means])
        
    # possibly plotting
    if plot_fig[j0]:
        fig, (ax,ax_hist) = plt.subplots(2,1, dpi=200, sharex=True)
        for i in range(4):
           
            ax.scatter(RMS_metric[:,i], run_times[:,i]*1000, 
                       label=names[i], c=colors[i], s=5)
            ax_hist.hist(RMS_metric[:,i], label=names[i], 
                         bins=20, range=(0,max_geo),
                         color=colors[i], histtype="step")
            ax_hist.axvline(np.mean(RMS_metric[:,i]), ls="--",
                            color=colors[i])
            
        ax.set(yscale="log", xlim=(0,max_geo), 
               ylabel="run time per sample (ms)",
               title=(f"$N_{{grains}}$ = {N_grains[j0]},"+ 
                      f" $N_{{samples}}$ = {len(ids)}"))
        ax_hist.set(xlabel= xlab, ylabel="count")
        ax.legend(frameon=False)
        fig.savefig(folder + "run_time_vs_RMS_metric" + 
                        f"_{N_grains[j0]}_{len(ids)}.png", 
                        bbox_inches='tight',dpi=400)
        plt.close(fig)

    # meta evaluation
    for n in range(4): # averaging method
        if use_mean_std:   
            run_time_stats[j0, n, :] = pm_mean(run_times[:,n])
            RMS_metric_stats[j0, n, :] = pm_mean(RMS_metric[:,n])
        else:
            for i, q in enumerate([33, 50, 66]):
                run_time_stats[j0, n, i]   = np.percentile(run_times[:,n], q)
                RMS_metric_stats[j0, n, i] = np.percentile(RMS_metric[:,n],q)
    mask_better = RMS_metric[:,0] < RMS_metric[:,2] 
    
    print("bingham better than symmetry average:"+
          f"{np.sum(mask_better)} times " +
          f"{np.sum(mask_better)/N_samples*100:.1f} %")

        
#%% final evaluation 

fig, (axt, axgeo) = plt.subplots(2,1, dpi=400, sharex=True, figsize=(5,5))
for n in range(4): # averaging method
    axt.plot(N_grains, run_time_stats[:,n,1]*1000, ".-", 
             label=names[n], c=colors[n])
    axt.fill_between(N_grains, run_time_stats[:,n,0]*1000, 
                     run_time_stats[:,n,2]*1000, alpha=0.2, color=colors[n])
    
    axgeo.plot(N_grains, RMS_metric_stats[:,n,1], ".-", c=colors[n], 
               label="mean" if n==0 else None)
    axgeo.fill_between(N_grains, RMS_metric_stats[:,n,0],
                       RMS_metric_stats[:,n,2], alpha=0.2, color=colors[n], 
                       label=r"$\pm$ std." if n==0 else None)
    
axt.legend(frameon=False)
axgeo.legend(frameon=False)
axgeo.tick_params(right=True)
axt.tick_params(right=True)
axgeo.set(xlabel=r"$N_{grains}$", ylabel=xlab, ylim=(0,90),
          xlim=(4,1e3), xscale="log")
axt.set(ylabel="average run time \nper sample (ms)", yscale="log")

fig.savefig(folder + f"run_time_scaling_{len(ids)}.png", 
            bbox_inches='tight', dpi=400)




