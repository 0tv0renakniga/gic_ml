GOES_SOURCES = {
    "goes15": {
        "generation": "legacy",
        "xray": {
            "base_url": "https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/xrs/goes15/xrsf-l2-avg1m_science/",
            "mode": "yearly",
            "filename": "sci_xrsf-l2-avg1m_g15_y{year}_v2-2-1.nc",
        },
        "mag": {
            "base_url": "https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/mag/goes15/magn-l2-hires/",
            "mode": "daily_hierarchical",
            "filename": "dn_magn-l2-hires_g15_d{yyyymmdd}_v0_0_2.nc",
        },
    },
    "goes16": {
        "generation": "goes-r",
        "xray": {
            "base_url": "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes16/l2/data/xrsf-l2-avg1m_science/",
            "mode": "mission_span",
            "filename_hint": "sci_xrsf-l2-avg1m_g16_*.nc",
        },
        "mag": {
            "base_url": "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes16/l2/data/magn-l2-avg1m_science/",
            "mode": "daily_hierarchical",
            "filename": "dn_magn-l2-avg1m_g16_d{yyyymmdd}_*.nc",
        },
    },
    "goes17": {
        "generation": "goes-r",
        "xray": {
            "base_url": "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes17/l2/data/xrsf-l2-avg1m_science/",
            "mode": "mission_span",
            "filename_hint": "sci_xrsf-l2-avg1m_g17_*.nc",
        },
        "mag": {
            "base_url": "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes17/l2/data/magn-l2-avg1m_science/",
            "mode": "daily_hierarchical",
            "filename": "dn_magn-l2-avg1m_g17_d{yyyymmdd}_*.nc",
        },
    },
    "goes18": {
        "generation": "goes-r",
        "xray": {
            "base_url": "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes18/l2/data/xrsf-l2-avg1m_science/",
            "mode": "mission_span",
            "filename_hint": "sci_xrsf-l2-avg1m_g18_*.nc",
        },
        "mag": {
            "base_url": "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes18/l2/data/magn-l2-avg1m/",
            "mode": "daily_hierarchical",
            "filename": "dn_magn-l2-avg1m_g18_d{yyyymmdd}_*.nc",
        },
    },
}
