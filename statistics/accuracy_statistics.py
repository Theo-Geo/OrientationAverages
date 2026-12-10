#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np 
seed = 42
rng = np.random.default_rng(seed=seed)
from matplotlib import pyplot as plt
import os

import sys; sys.path.append("../app/")
from orientation_averages import (quaternions_to_rotation_matrix, 
                                  rotation_matrix_to_quaternion,
                                  markley_average, symmetry_average,
                                  symmetry_average_approx, SO3_metric, 
                                  symmetrize_wrt_ref,
                                  bingham_average, RMS_metric_distance)
from generate_textures import (sample_uniform_odf,
                               sample_multimodal_odf)

def pm_mean(arr): 
    mean = np.mean(arr) # np.median(arr)
    std_err = np.std(arr, ddof=1)/np.sqrt(len(arr))
    return mean - std_err, mean, mean + std_err

#%% define data 


use_euclid = False
symmetry_group = "orthorhombic"
rand_weight = False
uniform_texture = False
modes = 1
spread = 30 # degrees 


# plotting specifications
names = np.array(["markley average", "bingham avg.", "sym. avg. approx", 
                  "sym. avg.", "true avg."])

colors = np.array(["tab:red", "k",  "tab:green", "tab:blue", "brown"])

max_geo = 100
min_geo = 0
N_bins = 200 


folder = ("../plots/accuracy_statistics_" +
          ("euclidean_" if use_euclid else "geodesic_") + 
          ("rand_weighted/" if rand_weight else "unit_weights/"))
post = ("_rand_dist" if uniform_texture else f"_unimodal_{spread}deg")+".png"

if not os.path.exists(folder): os.makedirs(folder)
    
# which volume fractions to include 
#N_grains = np.int64(np.round(10**np.linspace(3,0.7, 24)))
N_grains = np.int64(np.round(10**np.linspace(2, 0.7, 14)))
N_samples = np.int64(np.round(500_000/N_grains))

plot_fig = np.zeros(len(N_grains),dtype=bool)
#plot_fig[[0,10,20]] = True # corresponds to 1000, 100, 10
plot_fig[[0,10]] = True    # corresponds to 100, 10

#%%
if uniform_texture: N_means = 4
else:               N_means = 5


RMS_metric_stats  = np.empty((len(N_grains), N_means, 3))
diff_stats  = np.empty((len(N_grains), 3, 3))
#diff_rel_stats = np.empty((len(N_grains), N_means-1, 3))
distance_stats = np.empty((len(N_grains), N_means-1, 3))
dist_sym_stats = np.empty((len(N_grains), 3, 3))

for j0, N_g, N_s in zip(np.arange(len(N_grains)), N_grains, N_samples):
    
    print(f"current number of grains: {N_g}")
    
    RMS_metric  = np.empty((N_s, N_means), dtype=float)
    diffs       = np.empty((N_s, N_means-1), dtype=float)
    #diffs_rel   = np.empty((N_s, N_means-1), dtype=float)
    distances   = np.empty((N_s, N_means-1), dtype=float)
    dist_sym    = np.empty((N_s, 3), dtype=float)

    means = np.empty((N_means, 4), dtype=float)
    
    for i0 in range(N_s):
        
        w = np.random.rand(N_g) if rand_weight else np.ones(N_g)
        
        if uniform_texture: quat_array = sample_uniform_odf(N_g)
        else:
            if modes > 1:
                peaks = sample_uniform_odf(modes)
                means[4] = symmetry_average(peaks, np.ones(modes))
                quat_array = sample_multimodal_odf(N_g, peaks, spread,
                                                   symmetry_group, False)
            else: 
                means[4] = sample_uniform_odf(1)[0]
                quat_array = sample_multimodal_odf(N_g, means[4], spread,
                                                   symmetry_group, False)
                
        R_mats = np.array([quaternions_to_rotation_matrix(q).T 
                           for q in quat_array])
        
        # bingham average
        R_bing = bingham_average(R_mats, w)
        
        means[1] = rotation_matrix_to_quaternion(R_bing)
    
        # # # quaternion averages # # # 
        means[0] = markley_average(quat_array, w) 
        
        means[2] = symmetry_average_approx(quat_array, w, guess = "outlier",
                                           sym_group=symmetry_group,
                                           max_iterations=200,
                                           euclid=use_euclid)
        
        means[3] = symmetry_average(quat_array, w, euclid=use_euclid,
                                    max_iterations=200,
                                    sym_group=symmetry_group)
        
        for n in range(N_means):     
            RMS_metric[i0,n] = RMS_metric_distance(quat_array, means[n], 
                                    w, sym_group=symmetry_group,
                                    euclid=False, deg=True)
        for n in range(N_means-1): 
            if not uniform_texture:
                distances[i0,n] = SO3_metric(means[4],
                            symmetrize_wrt_ref(means[n], means[4],
                                               euclid=use_euclid), 
                            euclid=False, deg=True)
            #diffs_rel[i0,n] = 100*diffs[i0,n]/RMS_metric[i0, N_means-1]          
            if n<3:
                diffs[i0,n] = RMS_metric[i0,n] - RMS_metric[i0, 3]
                dist_sym[i0,n] = SO3_metric(means[3],
                            symmetrize_wrt_ref(means[n],means[3],
                                               euclid=use_euclid), 
                            euclid=False, deg=True)
            
    # meta evaluation
    for n in range(N_means-1): # averaging method    
        RMS_metric_stats[j0, n, :]      = pm_mean(RMS_metric[:,n])
        if not uniform_texture:
            distance_stats[j0,n, :]     = pm_mean(distances[:,n])
        #diff_rel_stats[j0,n,:]     = pm_mean(diffs_rel[:,n])
        if n < 3: 
            dist_sym_stats[j0,n,:]      = pm_mean(dist_sym[:,n])
            diff_stats[j0, n, :]        = pm_mean(diffs[:,n])

        
    RMS_metric_stats[j0, N_means-1, :]  = pm_mean(RMS_metric[:,N_means-1])
    
    #%% possibly plotting
    
    if plot_fig[j0]:        
        fig = plt.figure(dpi=200, figsize=(5,5))
        gs = fig.add_gridspec(2,2, width_ratios=(0.6,0.4),
                          height_ratios=(0.6,0.4), wspace=0.1, hspace=0.1)
        axd = fig.add_subplot(gs[0,0])
        ax_hist1 = fig.add_subplot(gs[0,1], sharey=axd)
        ax_hist2 = fig.add_subplot(gs[1,0], sharex=axd)
        count = np.empty((N_bins,3))
        for n in range(N_means):
            if n < 3:
                axd.scatter(RMS_metric[:,n], dist_sym[:,n], 
                           label=names[n], c=colors[n], s=5, alpha=0.1)
                
                count[:,n], *_ = ax_hist1.hist(dist_sym[:,n],
                                    bins=N_bins, range=(0,max_geo/2),
                                    color=colors[n], histtype="step", 
                                    orientation="horizontal")
                ax_hist1.axhline(dist_sym_stats[j0,n,1], ls="--",
                        color=colors[n], label="mean" if n==0 else None)
                ax_hist1.fill_between([0,N_s],
                            np.ones(2)*dist_sym_stats[j0,n,0], 
                            np.ones(2)*dist_sym_stats[j0,n,2],
                            alpha=0.2, color=colors[n], 
                            label=r"$\pm$ std. err." if n==0 else None)
                
            ax_hist2.hist(RMS_metric[:,n], bins=N_bins, range=(0,max_geo),
                          color=colors[n], histtype="step",
                          label=names[n])
            ax_hist2.axvline(RMS_metric_stats[j0,n,1], ls="--",
                     color=colors[n]) #label="mean" if n==N_means-1 else None)
            ax_hist2.axvspan(RMS_metric_stats[j0,n,0], 
                        RMS_metric_stats[j0,n,2], 
                        alpha=0.2, color=colors[n])
                        #label=r"$\pm$ std. err." if n==N_means-1 else None)
            
        axd.set(xlim=(min_geo, max_geo), ylim=(0,max_geo/2),
               ylabel=r"$d(\bar{\mathbf{q}}, \bar{\mathbf{q}}_{sym})$",
               title=(f"$N_{{grains}}$ = {N_grains[j0]},"+ 
                      f" $N_{{samples}}$ = {N_s}"))
        ax_hist2.set(xlabel= "RMS geodesic (°)", ylabel="count")
        ax_hist1.set(xlabel="count",xlim=(0,count.max()+1))
        ax_hist1.tick_params(labelleft=False)
        ax_hist2.legend(frameon=False, loc="upper left",
                        bbox_to_anchor=(1.05,0.8))
        axd.tick_params(labelbottom=False,right=True)
        plt.show()
        fig.savefig(folder + f"distance_vs_RMS_metric_{N_grains[j0]}" +post, 
                    bbox_inches='tight', dpi=400)
        plt.close(fig)

        
#%% final evaluation 


fig, ((axgeo, axdiff), (axd, axd_sym)) = plt.subplots(2,2, sharex=True,
                                            dpi=400, figsize=(8,4))
fig.subplots_adjust(wspace=0.35)

for n in range(1, N_means): #[0,3]: 
    axgeo.plot(N_grains, RMS_metric_stats[:,n,1], ".-", c=colors[n],
               label=names[n])
    axgeo.fill_between(N_grains, RMS_metric_stats[:,n,0],
                       RMS_metric_stats[:,n,2], alpha=0.2, color=colors[n])
    if n < N_means-1:
        if not uniform_texture:
            axd.plot(N_grains, distance_stats[:,n,1], ".-", c=colors[n])
            axd.fill_between(N_grains, distance_stats[:,n,0], 
                             distance_stats[:,n,2], alpha=0.2,
                             color=colors[n])
        if n < 3:
            axd_sym.plot(N_grains, dist_sym_stats[:,n,1], ".-", 
                         c=colors[n], label=names[n])
            axd_sym.fill_between(N_grains, dist_sym_stats[:,n,0],
                         dist_sym_stats[:,n,2], alpha=0.2,color=colors[n])
            
            axdiff.plot(N_grains, diff_stats[:,n,1], ".-", c=colors[n], 
                       label="mean" if n==1 else None)
            axdiff.fill_between(N_grains, diff_stats[:,n,0],
                              diff_stats[:,n,2], alpha=0.2, color=colors[n], 
                              label=r"$\pm$ std. err." if n==1 else None)
            
axd.plot(N_grains, spread/np.sqrt(N_grains), "--", c="grey", 
         label=r"$\alpha / \sqrt{N_{\mathrm{grains}}}$")

axgeo.legend(frameon=False, loc="lower left", bbox_to_anchor=(0,1), 
             ncol=2)
axd.legend(frameon=False, loc="upper right")
#axdiff.legend(frameon=False, loc="lower left", bbox_to_anchor=(0,1))

for ax in [axd, axgeo, axdiff, axd_sym]: 
    ax.tick_params(left=False); ax.grid(True)

axgeo.set(ylabel="RMS geodesic (°)", ylim=(None,None)) 

axd.set(xlabel=r"$N_{grains}$", xlim=(4,1e3),xscale="log",ylim=(0,None), 
        ylabel=(r"$d_{\mathrm{geo.}}(\bar{\mathbf{q}}, $" 
        + r"$ \bar{\mathbf{q} }_{ \mathrm{true} })$ (°)"))

axd_sym.set(xlabel=r"$N_{grains}$", xlim=(4,1e3), xscale="log", ylim=(0,None),
            ylabel=(r"$d_{\mathrm{geo.}}(\bar{\mathbf{q}}, $" 
                    + r"$\bar{\mathbf{q} }_{ \mathrm{sym} })$ (°)"))

axdiff.set(ylabel="(avg. - sym. avg.) \nRMS geodesic (°)", ylim=(None,None))

fig.savefig(folder + "scaling" + post, bbox_inches='tight', dpi=400)



