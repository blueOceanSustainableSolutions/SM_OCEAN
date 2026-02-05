# -*- coding: utf-8 -*-
"""
Created on Tue Feb  3 14:54:07 2026

@author: GiacomoDieci
"""

import xarray as xr
import os

print(os.path.getsize("data/era5.nc"))

for engine in ["netcdf4", "h5netcdf", "scipy", "cfgrib"]:
    try:
        xr.open_dataset("file.nc", engine=engine)
        print(f"Opened with {engine}")
    except Exception as e:
        print(f"{engine}: {type(e).__name__}")
        
fp = "data/era5.nc"

with open(fp, "rb") as f:
    head = f.read(16)

print(head)