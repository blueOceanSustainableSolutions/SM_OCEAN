from pathlib import Path

import xarray as xr


def regrid_era5_to_bathy(
    era5_path: str = "data/wind_era5.nc",
    bathy_path: str = "data/bathy_era5_grid.nc",
    output_path: str = "data/wind_era5_new.nc",
) -> None:
    """Interpolate ERA5 wind/wave fields to the bathymetry grid using nearest-neighbor.

    Parameters
    ----------
    era5_path : str
        Path to the ERA5 NetCDF file (original ERA5 grid).
    bathy_path : str
        Path to the bathymetry file produced by prepare_bathymetry.py
        (defines the target grid: latitude/longitude).
    output_path : str
        Path where the regridded ERA5 dataset will be saved.
    """

    era5_ds = xr.open_dataset(era5_path, engine="h5netcdf")
    bathy_ds = xr.open_dataset(bathy_path, engine="h5netcdf")

    # Target coordinates: bathymetry grid
    lat_b = bathy_ds["latitude"]
    lon_b = bathy_ds["longitude"]

    # Interpolate all variables that have latitude/longitude dims
    # using nearest-neighbor (cheap and conservative for regridding).
    era5_on_bathy = era5_ds.interp(
        latitude=lat_b,
        longitude=lon_b,
        method="nearest",
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    era5_on_bathy.to_netcdf(out_path)


if __name__ == "__main__":
    regrid_era5_to_bathy()
