# -*- coding: utf-8 -*-
"""
Created on Tue Feb  3 15:54:31 2026

@author: GiacomoDieci
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from netCDF4 import Dataset, num2date
from datetime import datetime
from matplotlib.animation import FuncAnimation

plt.close('all')

target = '../data/wind_era5.nc'
df = Dataset(target, mode='r')

lons = df.variables['longitude'][:]
lats = df.variables['latitude'][:]

u_wind = df.variables['u10'][:]
v_wind = df.variables['v10'][:]

print("Variables in the dataset:")
for var_name in df.variables:
    print(var_name)
    
time_var_name = 'valid_time'  
if time_var_name in df.variables:
    time_var = df.variables[time_var_name]
    print(f"\nDetails of time variable '{time_var_name}':")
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
else:
    print(f"Time variable '{time_var_name}' not found in the dataset.")
    
lon_grid, lat_grid = np.meshgrid(lons, lats)
# TODO check time indexing correspondance with dataset  
year = '2025'
month = '12'
days = [
    '01'
]
times = [
    '00:00', '01:00', '02:00',
    '03:00', '04:00', '05:00',
    '06:00', '07:00', '08:00',
    '09:00', '10:00', '11:00',
    '12:00', '13:00', '14:00',
    '15:00', '16:00', '17:00',
    '18:00', '19:00', '20:00',
    '21:00', '22:00', '23:00'
]

day = '01'
time = '00:00'

target_datetime = datetime.strptime(f"{year}-{month}-{day} {time}", "%Y-%m-%d %H:%M")
print(f"Target datetime: {target_datetime}")

if 'units' in time_var.ncattrs():
    time_units = time_var.units
    time_calendar = time_var.calendar if 'calendar' in time_var.ncattrs() else 'standard'
    time_dates = num2date(time_values, units=time_units, calendar=time_calendar)

    # Find the index of the target datetime
    try:
        time_index = np.where(np.array(time_dates) == target_datetime)[0][0]
        print(f"Time index for {target_datetime}: {time_index}")
    except IndexError:
        print(f"Target datetime {target_datetime} not found in the dataset.")
else:
    print("Time variable does not have 'units' attribute. Cannot decode time.")

time_index = 0
u = u_wind[time_index, :, :]  
v = v_wind[time_index, :, :]

u_mag = np.sqrt( u_wind[:, :, :]**2 + v_wind[:, :, :]**2 )

####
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

fig, ax = plt.subplots(figsize=(10, 6))

cmap = ax.pcolormesh(
    lonbat_grid, latbat_grid, depth_masked, shading='auto', cmap='viridis'
)
contour = ax.contour(
    lonbat_grid, latbat_grid, depth, levels=[0], colors='black', linewidths=0.8
)
cb = fig.colorbar(cmap, ax=ax, orientation='vertical', label='Depth (m)')

quiver = ax.quiver(lon_grid, lat_grid, u, v, scale=200, color='black',alpha=0.8)
ax.set_xlabel('Longitude ($^{\circ}$)')
ax.set_ylabel('Latitude ($^{\circ}$)')
ax.set_xlim(min(lonsbat), max(lonsbat))
ax.set_ylim(min(latsbat), max(latsbat))
title = ax.set_title(f'Wind vector field at {time_dates[0]} UTC')
print(f"{time_dates}")
ax.grid(True)
ax.set_aspect('equal')

# def update(frame):
#     quiver.set_UVC(u_wind[frame, :, :], v_wind[frame, :, :])  # Update U and V components
#     title.set_text(f"Wind vector field at {time_dates[frame]}")  # Update title
#     return cmap, quiver, title

# # Create the animation
# anim = FuncAnimation(fig, update, frames=24, interval=200, blit=False)
# # anim.save('data/wind_animation.mp4', fps=4, extra_args=['-vcodec', 'libx264'])

# Show the animation
plt.show()

df.close()