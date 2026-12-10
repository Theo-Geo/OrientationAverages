#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np 
seed = 42
rng = np.random.default_rng(seed=seed)
from matplotlib import pyplot as plt
import time
import os

import sys; sys.path.append("../app/")
from orientation_averages import (quaternions_to_rotation_matrix, 
                                  rotation_matrix_to_quaternion,
                                  markley_average, symmetry_average,
                                  symmetry_average_approx, bingham_average,
                                  RMS_metric_distance)
from generate_textures import (sample_uniform_odf,
                               sample_multimodal_odf)

def measure_time(fct, *args, **kwargs): 
    run_time = np.empty(3, dtype=float)
    
    t0 = time.time()
    for i in range(3): 
        out = fct(*args, **kwargs)
        run_time[i] = time.time() - t0
        t0 = time.time()
    return out, np.min(run_time)*1000

def pm_mean(arr): 
    mean = np.mean(arr) # np.median(arr)
    std_err = np.std(arr, ddof=1)/np.sqrt(len(arr))
    return mean - std_err, mean, mean + std_err

#%% define data 


use_euclid = True
symmetry_group = "orthorhombic"
rand_weight = False
uniform_texture = False
modes = 1
spread = 40 # degrees 


# plotting specifications
names = np.array(["markley average", "bingham avg.", 
                  "sym. avg. approx", "sym. avg."])

colors = np.array(["tab:red", "k",  "tab:green", "tab:blue"])

max_geo = 100
min_geo = 0
N_bins = 100
runtime_bins = np.logspace(-2, 2.5, N_bins+1) 
min_run = runtime_bins.min(); max_run = runtime_bins.max()
# should be about sqrt(N_samples)*2 (histogram goes from 0 to max_geo)

folder = ("../plots/runtime_statistics_" +
          ("euclidean_" if use_euclid else "geodesic_") + 
          ("rand_weighted/" if rand_weight else "unit_weights/"))
post = ("_rand_dist" if uniform_texture else f"_unimodal_{spread}deg")+".png"

if not os.path.exists(folder): os.makedirs(folder)
    
# which volume fractions to include 
N_grains = np.int64(np.round(10**np.linspace(3,0.7, 24)))
#N_grains = np.int64(np.round(10**np.linspace(2, 0.7, 14)))
N_samples = np.int64(np.round(100_000/N_grains))

plot_fig = np.zeros(len(N_grains),dtype=bool)
plot_fig[[0,10,20]] = True # corresponds to 1000, 100, 10
#plot_fig[[0,10]] = True

#%%
N_means = 4


RMS_metric_stats  = np.empty((len(N_grains), N_means, 3))
run_time_stats    = np.empty((len(N_grains), N_means, 3))

for j0, N_g, N_s in zip(np.arange(len(N_grains)), N_grains, N_samples):
    
    print(f"current number of grains: {N_g}")
    
    RMS_metric  = np.empty((N_s, N_means), dtype=float)
    run_times   = np.empty((N_s, N_means), dtype=float)
    means = np.empty((N_means, 4), dtype=float)
    
    for i0 in range(N_s):
        
        w = np.random.rand(N_g) if rand_weight else np.ones(N_g)
        
        if uniform_texture: quat_array = sample_uniform_odf(N_g)
        else:
            peaks = sample_uniform_odf(modes)
            quat_array = sample_multimodal_odf(N_g, peaks, spread,
                                                 symmetry_group, False)
                
        R_mats = np.array([quaternions_to_rotation_matrix(q).T 
                           for q in quat_array])
        
        # bingham average
        R_bing, run_times[i0,1] = measure_time(bingham_average, R_mats, w)
        
        means[1] = rotation_matrix_to_quaternion(R_bing)
    
        # # # quaternion averages # # # 
        means[0], run_times[i0, 0] = measure_time(markley_average, 
                                                  quat_array, w) 
        
        means[2], run_times[i0, 2] = measure_time(symmetry_average_approx,
                                        quat_array, w, guess="outlier",
                                        sym_group=symmetry_group,
                                        max_iterations=200,
                                        euclid=use_euclid)
        
        means[3], run_times[i0, 3] = measure_time(symmetry_average, 
                                        quat_array, w, euclid=use_euclid,
                                        max_iterations=200,
                                        sym_group=symmetry_group)
        
        for n in range(N_means):     
            RMS_metric[i0,n] = RMS_metric_distance(quat_array, means[n], 
                                    w, sym_group=symmetry_group,
                                    euclid=False, deg=True)
                
    # meta evaluation
    for n in range(N_means): # averaging method    
        RMS_metric_stats[j0, n, :]      = pm_mean(RMS_metric[:,n])
        run_time_stats[j0, n, :]        = pm_mean(run_times[:,n])

    #%% possibly plotting
    
    if plot_fig[j0]:        
        fig = plt.figure(dpi=200, figsize=(5,5))
        gs = fig.add_gridspec(2,2, width_ratios=(0.6,0.4),
                          height_ratios=(0.6,0.4), wspace=0.1, hspace=0.1)
        axd = fig.add_subplot(gs[0,0])
        ax_hist1 = fig.add_subplot(gs[0,1], sharey=axd)
        ax_hist2 = fig.add_subplot(gs[1,0], sharex=axd)
        count = np.empty((N_bins,N_means))
        for n in range(N_means):
            axd.scatter(RMS_metric[:,n], run_times[:,n], 
                       label=names[n], c=colors[n], s=5, alpha=0.1)
            
            count[:,n], *_ = ax_hist1.hist(run_times[:,n],
                                bins=runtime_bins,
                                color=colors[n], histtype="step", 
                                orientation="horizontal")
            ax_hist1.axhline(run_time_stats[j0,n,1], ls="--",
                    color=colors[n], label="mean" if n==0 else None)
            ax_hist1.fill_between([0,N_s],
                        np.ones(2)*run_time_stats[j0,n,0], 
                        np.ones(2)*run_time_stats[j0,n,2],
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
            
        axd.set(xlim=(min_geo, max_geo), ylim=(min_run,max_run), 
                yscale="log", ylabel=r"run time (ms)",
                title=(f"$N_{{grains}}$ = {N_grains[j0]}, "+ 
                       f"$N_{{samples}}$ = {N_s}"))
        ax_hist2.set(xlabel= "RMS geodesic (°)", ylabel="count")
        ax_hist1.set(xlabel="count",xlim=(0,count.max()+1), yscale="log")
        ax_hist1.tick_params(labelleft=False)
        ax_hist2.legend(frameon=False, loc="upper left",
                        bbox_to_anchor=(1.05,0.8))
        axd.tick_params(labelbottom=False,right=True)
        plt.show()
        fig.savefig(folder + f"runtime_vs_RMS_geodesic_{N_grains[j0]}" +post, 
                    bbox_inches='tight', dpi=400)
        plt.close(fig)

        
#%% final evaluation 

fig, (axt, axgeo) = plt.subplots(2,1, sharex=True, dpi=400, figsize=(5,4))

for n in range(N_means): 
    axt.plot(N_grains, run_time_stats[:,n,1], ".-", 
             c=colors[n],label=names[n])
    axt.fill_between(N_grains, run_time_stats[:,n,0], 
                     run_time_stats[:,n,2], alpha=0.2,
                     color=colors[n])
    
    axgeo.plot(N_grains, RMS_metric_stats[:,n,1], ".-", c=colors[n],
               label=names[n])
    axgeo.fill_between(N_grains, RMS_metric_stats[:,n,0],
                       RMS_metric_stats[:,n,2], alpha=0.2, color=colors[n])
   
            
axd.plot(N_grains, spread/np.sqrt(N_grains), "--", c="grey", 
         label=r"$\alpha / \sqrt{N_{\mathrm{grains}}}$")

axt.legend(frameon=False, loc="lower left", bbox_to_anchor=(0,1), 
             ncol=2)

for ax in [axt, axgeo]: ax.tick_params(left=False); ax.grid(True)

axgeo.set(ylabel="RMS geodesic (°)", ylim=(None,None), 
          xlabel=r"$N_{grains}$",  xlim=(4,1e3), xscale="log",) 

axt.set(ylabel="run time (ms)", yscale="log", ylim=(min_run, max_run))

fig.savefig(folder + "scaling" + post, bbox_inches='tight', dpi=400)



