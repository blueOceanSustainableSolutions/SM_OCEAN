"""
Created on Tue Jan 14 15:34:55 2025

@author: gdieci
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from netCDF4 import Dataset, num2date
from datetime import datetime

from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

print(np.__version__)

plt.style.use('classic')
plt.rcParams['font.size'] = 22
plt.rcParams['font.family'] = 'Serif'
plt.rcParams['axes.facecolor'] = 'white'  # White background for the plot area
plt.rcParams['figure.facecolor'] = 'white'  # White background outside the plot area
plt.rcParams['savefig.facecolor'] = 'white'  # White background when saving figures
plt.close('all')


#%%

target = '../data/bathy_era5_grid.nc'
df = Dataset(target, mode='r')

print("Variables in the dataset:")
for var_name in df.variables:
    print(var_name)
    
lons = df.variables['longitude'][:]
lats = df.variables['latitude'][:]

depth = df.variables['depth'][:]

lon_grid, lat_grid = np.meshgrid(lons, lats)

depth_masked = depth #np.ma.masked_where(depth < 0, depth)

fig, ax = plt.subplots(figsize=(10, 6))

cmap = ax.pcolormesh(
    lon_grid, lat_grid, -depth_masked, shading='auto', cmap='viridis', alpha=0.4
)
contour = ax.contour(
    lon_grid, lat_grid, -depth_masked, levels=[0], colors='black', linewidths=0.8
)
cb = fig.colorbar(cmap, ax=ax, orientation='vertical', label='Depth (m)', alpha=0.4)


ax.set_aspect('equal')

ax.set_xlabel('Longitude ($^{\circ}$)')
ax.set_ylabel('Latitude ($^{\circ}$)')
ax.grid(True)

#########


