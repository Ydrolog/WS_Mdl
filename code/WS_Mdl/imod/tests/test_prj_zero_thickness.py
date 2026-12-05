import numpy as np
import xarray as xr

from imod.mf6.utilities.imod5_converter import convert_ibound_to_idomain
from WS_Mdl.imod.prj import _snap_near_zero_thickness_layers


def test_snap_roundoff_thickness_before_idomain_conversion():
    next_surface = np.nextafter(5.0, np.inf)
    next_next_surface = np.nextafter(next_surface, np.inf)
    coords = {'layer': [1, 2, 3, 4], 'y': [0.5], 'x': [0.5, 1.5]}
    top = xr.DataArray(
        [
            [[10.0, 10.0]],
            [[5.0, 5.0]],
            [[next_surface, 4.9901]],
            [[next_next_surface, 0.0]],
        ],
        dims=('layer', 'y', 'x'),
        coords=coords,
    )
    bottom = xr.DataArray(
        [
            [[5.0, 5.0]],
            [[next_surface, 4.9901]],
            [[next_next_surface, 0.0]],
            [[0.0, -10.0]],
        ],
        dims=('layer', 'y', 'x'),
        coords=coords,
    )

    top, bottom = _snap_near_zero_thickness_layers(top, bottom)
    np.testing.assert_array_equal(
        top.isel(layer=slice(1, None)).values,
        bottom.isel(layer=slice(None, -1)).values,
    )

    idomain = convert_ibound_to_idomain(
        xr.ones_like(bottom, dtype=np.int32),
        top - bottom,
    )
    assert idomain.sel(layer=2, y=0.5, x=0.5).item() == -1
    assert idomain.sel(layer=3, y=0.5, x=0.5).item() == -1
    assert idomain.sel(layer=2, y=0.5, x=1.5).item() == 1
