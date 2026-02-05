from pathlib import Path

import xarray as xr
import numpy as np


def prepare_bathymetry(
    era5_path: str = "data/wave_era5.nc",
    raw_bathy_path: str = "elevation.nc",
    output_path: str = "data/bathy_era5_grid.nc",
) -> None:
    """Cut and interpolate bathymetry onto the ERA5 grid.

    Parameters
    ----------
    era5_path : str
        Path to the ERA5 NetCDF file downloaded with download_era5_wave.py.
    raw_bathy_path : str
        Path to the original bathymetry NetCDF (elevation.nc).
    output_path : str
        Path where the processed bathymetry (and mask) on the ERA5 grid will be saved.
    """

    era5_ds = xr.open_dataset(era5_path, engine="h5netcdf")
    bathy_ds = xr.open_dataset(raw_bathy_path, engine="h5netcdf")

    # Infer bathymetry variable name (depth). Adjust here if your file uses a different name.
    # Common names: "depth", "bathymetry".
    if "elevation" in bathy_ds.data_vars:
        depth = -bathy_ds["elevation"]
    else:
        raise KeyError("Could not find a 'elevation' variable in elevation.nc")

    # For safety, work on a copy of the variable with standard names
    depth = depth.rename({list(depth.dims)[-2]: "latitude", list(depth.dims)[-1]: "longitude"})

    # Restrict bathymetry to at least the ERA5 bounding box.
    # NOTE: ERA5 latitude is usually stored from North to South (decreasing),
    # and many bathymetry products are also N->S. In that case we slice
    # latitude from lat_max to lat_min. Longitude is usually increasing.
    lat_min = float(era5_ds["latitude"].min())
    lat_max = float(era5_ds["latitude"].max())
    lon_min = float(era5_ds["longitude"].min())
    lon_max = float(era5_ds["longitude"].max())

    depth_sub = depth.sel(
        latitude=slice(lat_min, lat_max),
        longitude=slice(lon_min, lon_max),
    )

    # We keep the bathymetry grid as-is (no interpolation to ERA5 grid).
    # Build a simple sea mask: sea where depth > 0 (after flipping sign above).
    depth_values = depth_sub.values
    # Try both conventions: positive depth or negative depth. Use magnitude.
    depth_abs = np.abs(depth_values)
    mask = np.where(np.isfinite(depth_values) & (depth_abs > 0), 1.0, 0.0).astype("float32")

    out_ds = xr.Dataset(
        {
            "depth": (("latitude", "longitude"), depth_values.astype("float32")),
            "mask": (("latitude", "longitude"), mask),
        },
        coords={
            "latitude": depth_sub["latitude"],
            "longitude": depth_sub["longitude"],
        },
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_ds.to_netcdf(out_path)


if __name__ == "__main__":
    prepare_bathymetry()
