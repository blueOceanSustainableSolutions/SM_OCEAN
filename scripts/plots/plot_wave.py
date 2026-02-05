# -*- coding: utf-8 -*-
"""
Created on Tue Feb  3 16:01:26 2026

@author: GiacomoDieci
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from netCDF4 import Dataset, num2date
from datetime import datetime
from matplotlib.animation import FuncAnimation

plt.style.use('classic')
plt.rcParams['font.size'] = 16
plt.rcParams['font.family'] = 'Serif'
plt.rcParams['axes.facecolor'] = 'white'  # White background for the plot area
plt.rcParams['figure.facecolor'] = 'white'  # White background outside the plot area
plt.rcParams['savefig.facecolor'] = 'white'  # White background when saving figures
plt.close('all')

#%%

target = '../data/wave_era5_new.nc'
df = Dataset(target, mode='r')

try:
    lons = df.variables['longitude'][:]
    lats = df.variables['latitude'][:]
    
    hs = df.variables['swh'][:]
except:
    lons = df.variables['lon'][:]
    lats = df.variables['lat'][:]
    
    hs = df.variables['hs'][:]

print("Variables in the dataset:")
for var_name in df.variables:
    print(var_name)
    

try:
    time_var = df.variables['valid_time']
except:
    time_var = df.variables['time']
   
print(f"\nDetails of time variable:")
print(f"Dimensions: {time_var.dimensions}")
print(f"Shape: {time_var.shape}")
print(f"Attributes: {time_var.ncattrs()}")
for attr in time_var.ncattrs():
    print(f" - {attr}: {getattr(time_var, attr)}")

# Get raw time values
time_values = time_var[:]
print(f"\nRaw time values: {time_values[:10]} (showing first 10)")

# Decode time values to human-readable dates if a 'units' attribute exists
if 'units' in time_var.ncattrs():
    time_units = time_var.units
    print(f"\nTime units: {time_units}")
    
    # Convert to human-readable dates using num2date
    time_dates = num2date(time_values, units=time_units)
    print(f"Decoded time values: {time_dates[:10]} (showing first 10)")
    
lon_grid, lat_grid = np.meshgrid(lons, lats)

target = '../data/bathy_era5_grid.nc'
df = Dataset(target, mode='r')

print("Variables in the dataset:")
for var_name in df.variables:
    print(var_name)
    
lonsbat = df.variables['longitude'][:]
latsbat = df.variables['latitude'][:]

depth = df.variables['depth'][:]

lonbat_grid, latbat_grid = np.meshgrid(lonsbat, latsbat)
depth_masked = depth # np.ma.masked_where(elevation > 0, elevation)
####
time_index = 0
hs_ini = hs[time_index, :, :]  

fig, ax = plt.subplots(figsize=(10, 6))

cmap = ax.pcolormesh(
    lon_grid, lat_grid, hs_ini, shading='auto', cmap='coolwarm'
)
# TODO plot contour
contour = ax.contour(
    lonbat_grid, latbat_grid, depth, levels=[0], colors='black', linewidths=0.8
)
cb = fig.colorbar(cmap, ax=ax, orientation='vertical', label='Hs (m)')

ax.set_xlabel('Longitude ($^{\circ}$)')
ax.set_ylabel('Latitude ($^{\circ}$)')
title = ax.set_title(f'Wind vector field at {time_dates[0]}')
print(f"{time_dates}")
ax.grid(True)

# def update(frame):
#     cmap = ax.pcolormesh(
#         lon_grid, lat_grid, hs[:,:,frame], shading='auto', cmap='coolwarm'
#     )
#     title.set_text(f"Wave field at {time_dates[frame]}")  # Update title
#     return cmap, title

# frames = len(time_dates)

# # Create the animation
# anim = FuncAnimation(fig, update, frames=frames, interval=200, blit=False)
# # anim.save('results/Hs_animation.mp4', fps=4, extra_args=['-vcodec', 'libx264'])

# Show the animation
plt.show()

df.close()