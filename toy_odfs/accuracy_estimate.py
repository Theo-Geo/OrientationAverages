#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np 
seed = 420
rng = np.random.default_rng(seed=seed)
from matplotlib import pyplot as plt
import time
import os

import sys; sys.path.append("../app/")
from orientation_averages import (quaternions_to_rotation_matrix, 
                                  rotation_matrix_to_quaternion,
                                  markley_average, symmetry_average,
                                  symmetry_average_approx, SO3_metric, 
                                  symmetrize_wrt_ref,
                                  bingham_average, RMS_metric_distance)

def pm_mean(arr): 
    mean = np.mean(arr)
    std_err = np.std(arr, ddof=1)/np.sqrt(len(arr))
    return mean - std_err, mean, mean + std_err

#%% load and define data 

input_name = "CPO-DDRX"

cpo_data = np.genfromtxt(input_name + "-quaternion.dat", skip_header=1)
ids = np.unique(np.int64(cpo_data[:,0]))
N_samples = len(ids)

# plotting specifications
names = ["bingham avg.",
         "markley average",
         "sym. avg. approx",
         "sym. avg."]

colors = ["k", "tab:red", "tab:green", "tab:blue"]

use_euclid = True
symmetry_group = "orthorhombic"
use_vf = False
use_random_masking = True
max_geo = 100 

folder = ("../plots/" + input_name + "_stats_" +
          ("euclidean_" if use_euclid else "geodesic_") + 
          (f"rand_masking_seed{seed}" if use_random_masking else "") +
          ("weighted/" if use_vf else "unit_weights/"))

if not os.path.exists(folder): os.makedirs(folder)
    
# which volume fractions to include 
fractions = np.array([0,25,50,75,85,90,95,97,98,98.5,99,99.25,99.5])
plot_fig  = np.array([1, 0, 0, 0, 0, 1, 0, 0, 0,   0, 1,    0,   0])

#fractions = np.array([90, 95, 97, 98, 99, 99.5])
#plot_fig  = np.array([1,  0,  0,  0,  1,    1])

#%%

RMS_metric_stats  = np.empty((len(fractions), 4, 3))
diff_stats  = np.empty((len(fractions), 4, 3))
diff_rel_stats = np.empty((len(fractions), 4, 3))
distance_stats = np.empty((len(fractions), 4, 3))
 
N_grains = np.empty_like(fractions, dtype=int)

for j0, p_ in enumerate(fractions):
    
    print(f"current p: {p_}")
    
    RMS_metric  = np.empty((N_samples, 4), dtype=float)
    diffs       = np.empty((N_samples, 4), dtype=float)
    diffs_rel   = np.empty((N_samples, 4), dtype=float)
    distances   = np.empty((N_samples, 4), dtype=float)

    means = np.empty((4, 4), dtype=float)
    
    for i0, id_ in enumerate(ids):
        
        id_mask = cpo_data[:,0] == id_
        quat_array = cpo_data[id_mask, 2:]
        if use_random_masking: vf = rng.random(len(quat_array))
        else: vf = cpo_data[id_mask, 1] 
        
        # reduce number of points if wanted
        mask = vf >= np.percentile(vf, p_)
        N_grains[j0] = np.sum(mask)
        
        quat_array = quat_array[mask]
        vf = vf[mask] if use_vf else np.ones_like(vf[mask])
        
        R_mats = np.array([quaternions_to_rotation_matrix(q).T 
                           for q in quat_array])
        
        # bingham average
        R_bing = bingham_average(R_mats, vf)
        
        means[0] = rotation_matrix_to_quaternion(R_bing)
    
        # # # quaternion averages # # # 
        means[1] = markley_average(quat_array, vf) 
        
        means[2] = symmetry_average_approx(quat_array, vf, 
                                           guess = "outlier",
                                           euclid=use_euclid)
        
        means[3] = symmetry_average(quat_array, vf, euclid=use_euclid)
        
        for n in range(4):     
            RMS_metric[i0,n] = RMS_metric_distance(quat_array, means[n],
                                        vf, sym_group="orthorhombic",
                                        euclid=False, deg=True) 
        for n in range(3): 
            distances[i0,n] = SO3_metric(means[3],
                                symmetrize_wrt_ref(means[n], means[3],
                                                    euclid=use_euclid), 
                                euclid=False, deg=True)
            diffs[i0,n] = RMS_metric[i0,n] - RMS_metric[i0,3]
            diffs_rel[i0,n] = 100*diffs[i0,n]/RMS_metric[i0,3]
        
        distances[i0,3] = SO3_metric(symmetrize_wrt_ref(means[2], means[0],
                                                        euclid=use_euclid), 
                                       means[0], euclid=False, deg=True)
        diffs[i0,3] = RMS_metric[i0,2] - RMS_metric[i0,0]
        diffs_rel[i0,3] = 100*diffs[i0,3]/RMS_metric[i0,0]
        
    # meta evaluation
    for n in range(4): # averaging method       
        distance_stats[j0,n, :]       = pm_mean(distances[:,n])
        RMS_metric_stats[j0, n, :] = pm_mean(RMS_metric[:,n])
        diff_stats[j0, n, :]       = pm_mean(diffs[:,n])
        diff_rel_stats[j0,n,:]     = pm_mean(diffs_rel[:,n])
    
    mask_better = RMS_metric[:,0] < RMS_metric[:,3] 
    
    print("bingham better than symmetry average:"+
          f"{np.sum(mask_better)} times " +
          f"{np.sum(mask_better)/N_samples*100:.1f} %")
    
    #%% possibly plotting
    if plot_fig[j0]:
        fig = plt.figure(dpi=200, figsize=(5,5))
        gs = fig.add_gridspec(2,2, width_ratios=(0.6,0.4),
                              height_ratios=(0.6,0.4), wspace=0.1, hspace=0.1)
        axd = fig.add_subplot(gs[0,0])
        ax_hist1 = fig.add_subplot(gs[0,1], sharey=axd)
        ax_hist2 = fig.add_subplot(gs[1,0], sharex=axd)
        count = np.empty((20,3))
        for n in range(4):
            if n<3:
                axd.scatter(RMS_metric[:,n], distances[:,n], 
                           label=names[n], c=colors[n], s=5)
                
                count[:,n], *_ = ax_hist1.hist(distances[:,n], bins=20,
                                          range=(0,max_geo/2),
                                          orientation="horizontal",
                                          color=colors[n], histtype="step")
                ax_hist1.axhline(distance_stats[j0,n,1], ls="--",
                                color=colors[n], label="mean" if n==0 else None)
                ax_hist1.fill_between([0,500],
                                      np.ones(2)*distance_stats[j0,n,0], 
                                      np.ones(2)*distance_stats[j0,n,2],
                                      alpha=0.2, color=colors[n], 
                                      label=r"$\pm$ std. err." if n==0 else None)
            ax_hist2.hist(RMS_metric[:,n], bins=20, range=(0,max_geo),
                         color=colors[n], histtype="step")
            ax_hist2.axvline(RMS_metric_stats[j0,n,1], ls="--",
                            color=colors[n], label="mean" if n==0 else None)
            ax_hist2.axvspan(RMS_metric_stats[j0,n,0], 
                            RMS_metric_stats[j0,n,2], 
                            alpha=0.2, color=colors[n], 
                            label=r"$\pm$ std. err." if n==0 else None)
            
        axd.set(xlim=(0,max_geo), ylim=(0,max_geo/2),
               ylabel=r"$d(\bar{\mathbf{q}}, \bar{\mathbf{q}}_{sym})$",
               title=(f"$N_{{grains}}$ = {N_grains[j0]},"+ 
                      f" $N_{{samples}}$ = {len(ids)}"))
        ax_hist2.set(xlabel= "RMS geodesic (°)", ylabel="count")
        ax_hist1.set(xlabel="count",xlim=(0,count.max()+1))
        ax_hist1.tick_params(labelleft=False)
        axd.legend(frameon=False, loc="upper left", bbox_to_anchor=(1,-0.2))
        axd.tick_params(labelbottom=False,right=True)
        ax_hist2.legend(frameon=False)
        plt.show()
        fig.savefig(folder + "distance_vs_RMS_metric" + 
                        f"_{N_grains[j0]}_{len(ids)}.png", 
                        bbox_inches='tight',dpi=400)
        plt.close(fig)

        
#%% final evaluation 


fig, ((axd, axdiff), (axgeo, axrel)) = plt.subplots(2,2, dpi=400,sharex=True,
                                                    figsize=(8,4))
fig.subplots_adjust(wspace=0.3)
for n in range(4): # averaging method    
    axgeo.plot(N_grains, RMS_metric_stats[:,n,1], ".-", c=colors[n])
    axgeo.fill_between(N_grains, RMS_metric_stats[:,n,0],
                       RMS_metric_stats[:,n,2], alpha=0.2, color=colors[n])
    
    if n==0 or n==2:
        axd.plot(N_grains, distance_stats[:,n,1], ".-", 
                 label=names[n], c=colors[n])
        axd.fill_between(N_grains, distance_stats[:,n,0], 
                         distance_stats[:,n,2], alpha=0.2,
                         color=colors[n])
        
        axdiff.plot(N_grains, diff_stats[:,n,1], ".-", c=colors[n], 
                   label="mean" if n==0 else None)
        axdiff.fill_between(N_grains, diff_stats[:,n,0],
                           diff_stats[:,n,2], alpha=0.2, color=colors[n], 
                           label=r"$\pm$ std. err." if n==0 else None)
        
        axrel.plot(N_grains, diff_rel_stats[:,n,1], ".-", c=colors[n], 
                   label=names[n])
        axrel.fill_between(N_grains, diff_rel_stats[:,n,0],
                           diff_rel_stats[:,n,2], alpha=0.2, color=colors[n])

axd.legend(frameon=False, loc="lower left", bbox_to_anchor=(0,1))
axdiff.legend(frameon=False, loc="lower left", bbox_to_anchor=(0,1))

for ax in [axd, axgeo, axdiff, axrel]: 
    ax.tick_params(left=False); ax.grid(True)

axgeo.set(ylabel="RMS geodesic (°)", ylim=(None,RMS_metric_stats[0,0,2]))
axrel.set(xlabel=r"$N_{grains}$", xlim=(4,1e3), xscale="log",
          ylabel="relative difference \nRMS geodesic (%)")
axd.set(ylabel=r"$d_{\mathrm{geo.}}(\bar{\mathbf{q}}, \bar{\mathbf{q}}_{\mathrm{sym}})$ (°)")

axdiff.set(ylabel="(avg. - symmetry avg.) \nRMS geodesic (°)")

fig.savefig(folder + f"accuracy_scaling_{len(ids)}.png", 
            bbox_inches='tight', dpi=400)



