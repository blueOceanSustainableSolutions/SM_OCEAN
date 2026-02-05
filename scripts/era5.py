import cdsapi
from pathlib import Path

def download_era5_wind(
    output_path: str = "data/wind_era5.nc",
) -> None:
    """Download ERA5 wind/wave fields for the specified region and period.

    Parameters
    ----------
    output_path : str
        Path where the NetCDF file will be saved.
    """

    c = cdsapi.Client()

    dataset = "reanalysis-era5-single-levels"
    request = {
        "product_type": ["reanalysis"],
        "variable": [
            "10m_u_component_of_wind",
            "10m_v_component_of_wind",
        ],
        "year": ["2025"],
        "month": ["12"],
        "day": [
            "01",
            "02",
            "03",
            "04",
            "05",
            "06",
            "07",
        ],
        "time": [
            "00:00",
            "01:00",
            "02:00",
            "03:00",
            "04:00",
            "05:00",
            "06:00",
            "07:00",
            "08:00",
            "09:00",
            "10:00",
            "11:00",
            "12:00",
            "13:00",
            "14:00",
            "15:00",
            "16:00",
            "17:00",
            "18:00",
            "19:00",
            "20:00",
            "21:00",
            "22:00",
            "23:00",
        ],
        "data_format": "netcdf",
        "download_format": "unarchived",
        # area: North, West, South, East
        "area": [28.69, -16.13, 27.34, -14.6],
    }

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_file = c.retrieve(dataset, request).download()
    # The CDS API returns the full path to the downloaded file; move/rename if needed.
    Path(tmp_file).replace(out_path)


def download_era5_wave(
    output_path: str = "data/wave_era5.nc",
) -> None:
    """Download ERA5 wind/wave fields for the specified region and period.

    Parameters
    ----------
    output_path : str
        Path where the NetCDF file will be saved.
    """

    c = cdsapi.Client()

    dataset = "reanalysis-era5-single-levels"
    request = {
        "product_type": ["reanalysis"],
        "variable": [
            "mean_wave_direction",
            "significant_height_of_combined_wind_waves_and_swell",
            "peak_wave_period",
        ],
        "year": ["2025"],
        "month": ["12"],
        "day": [
            "01",
            "02",
            "03",
            "04",
            "05",
            "06",
            "07",
        ],
        "time": [
            "00:00",
            "01:00",
            "02:00",
            "03:00",
            "04:00",
            "05:00",
            "06:00",
            "07:00",
            "08:00",
            "09:00",
            "10:00",
            "11:00",
            "12:00",
            "13:00",
            "14:00",
            "15:00",
            "16:00",
            "17:00",
            "18:00",
            "19:00",
            "20:00",
            "21:00",
            "22:00",
            "23:00",
        ],
        "data_format": "netcdf",
        "download_format": "unarchived",
        # area: North, West, South, East
        "area": [28.69, -16.13, 27.34, -14.6],
    }

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_file = c.retrieve(dataset, request).download()
    # The CDS API returns the full path to the downloaded file; move/rename if needed.
    Path(tmp_file).replace(out_path)


if __name__ == "__main__":
    download_era5_wave()
    download_era5_wind()

