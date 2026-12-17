from pathlib import Path

import numpy as np
import rasterio
import xarray as xra
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds

from WS_Mdl.core.defaults import CRS
from WS_Mdl.core.style import set_verbose, sprint
from WS_Mdl.xr.convert import to_MBTIF

__all__ = ['Diff_MBTIF', 'Diff_TIF']  # , 'Diff_PoP_Par'


def Diff_TIF(Pa_TIF1, Pa_TIF2, Pa_TIF_Out=None, band_name='Diff', resampling='nearest', verbose=True):
    """Calculate ``TIF1 - TIF2`` for two single-band GeoTIFFs.

    The output covers the union of both extents and is aligned to the grid of
    the raster with the larger spatial extent. The other raster is reprojected
    onto that grid. Cells not covered by both inputs are written as NoData.

    Parameters
    ----------
    resampling : str
        A name from :class:`rasterio.enums.Resampling`. ``'nearest'`` avoids
        inventing intermediate values; ``'bilinear'`` can be useful for
        continuous surfaces such as groundwater heads.
    """
    Pa_TIF1, Pa_TIF2 = Path(Pa_TIF1), Path(Pa_TIF2)
    Pa_TIF_Out = (
        Path(Pa_TIF_Out) if Pa_TIF_Out is not None else Pa_TIF1.with_name(f'{Pa_TIF1.stem}_m_{Pa_TIF2.stem}.tif')
    )

    try:
        resampling_method = Resampling[resampling]
    except KeyError as e:
        choices = ', '.join(Resampling.__members__)
        raise ValueError(f'Unknown resampling method {resampling!r}. Choose from: {choices}') from e

    if verbose:
        sprint(f'Calculating difference: {Pa_TIF1.name} - {Pa_TIF2.name}')

    with rasterio.open(Pa_TIF1) as src1, rasterio.open(Pa_TIF2) as src2:
        if src1.count != 1 or src2.count != 1:
            raise ValueError(f'Diff_TIF requires single-band inputs; got {src1.count} and {src2.count} bands.')
        crs1 = src1.crs or CRS
        crs2 = src2.crs or CRS
        if src1.crs is None or src2.crs is None:
            sprint('Default CRS was applied to input(s) without CRS metadata.')

        bounds2 = transform_bounds(crs2, crs1, *src2.bounds, densify_pts=21)
        area1 = (src1.bounds.right - src1.bounds.left) * (src1.bounds.top - src1.bounds.bottom)
        area2 = (bounds2[2] - bounds2[0]) * (bounds2[3] - bounds2[1])
        template = src1 if area1 >= area2 else src2
        target_crs = crs1 if template is src1 else crs2

        bounds1 = transform_bounds(crs1, target_crs, *src1.bounds, densify_pts=21)
        bounds2 = transform_bounds(crs2, target_crs, *src2.bounds, densify_pts=21)
        left = min(bounds1[0], bounds2[0])
        bottom = min(bounds1[1], bounds2[1])
        right = max(bounds1[2], bounds2[2])
        top = max(bounds1[3], bounds2[3])

        xres, yres = abs(template.transform.a), abs(template.transform.e)
        anchor_x, anchor_y = template.transform.c, template.transform.f
        left = anchor_x + np.floor((left - anchor_x) / xres) * xres
        right = anchor_x + np.ceil((right - anchor_x) / xres) * xres
        top = anchor_y + np.ceil((top - anchor_y) / yres) * yres
        bottom = anchor_y + np.floor((bottom - anchor_y) / yres) * yres
        width = int(round((right - left) / xres))
        height = int(round((top - bottom) / yres))
        transform = from_origin(left, top, xres, yres)

        aligned = []
        for src in (src1, src2):
            data = np.full((height, width), np.nan, dtype=np.float32)
            reproject(
                source=rasterio.band(src, 1),
                destination=data,
                src_transform=src.transform,
                src_crs=crs1 if src is src1 else crs2,
                src_nodata=src.nodata,
                dst_transform=transform,
                dst_crs=target_crs,
                dst_nodata=np.nan,
                resampling=resampling_method,
            )
            aligned.append(data)

        diff = aligned[0] - aligned[1]
        profile = template.profile.copy()
        profile.update(
            driver='GTiff',
            height=height,
            width=width,
            count=1,
            dtype='float32',
            crs=target_crs,
            transform=transform,
            nodata=np.nan,
        )
        Pa_TIF_Out.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(Pa_TIF_Out, 'w', **profile) as dst:
            dst.write(diff, 1)
            dst.set_band_description(1, band_name)
            dst.update_tags(1, description=band_name)

    if verbose:
        sprint(f'🟢 - Difference saved to {Pa_TIF_Out}')

    return Pa_TIF_Out


def Diff_MBTIF(Pa_TIF1, Pa_TIF2, band_name=None, Pa_TIF_Out=None, verbose=True):
    """
    Calculates the difference between two Multi-band TIF files (TIF1 - TIF2).
    Aligns both files by their labelled coordinates before subtraction.
    """

    Pa_TIF1, Pa_TIF2 = Path(Pa_TIF1), Path(Pa_TIF2)

    if Pa_TIF_Out is None:
        Pa_TIF_Out = Pa_TIF1.parent / f'{Pa_TIF1.stem}_diff.tif'

    if verbose:
        sprint(f'Calculating difference: {Pa_TIF1.name} - {Pa_TIF2.name}')

    ds1 = xra.open_dataset(Pa_TIF1, engine='rasterio')
    ds2 = xra.open_dataset(Pa_TIF2, engine='rasterio')
    try:
        da1 = ds1['band_data']
        da2 = ds2['band_data']

        if set(da1.dims) != set(da2.dims):
            raise ValueError(f'Dimensions do not match: {da1.dims} vs {da2.dims}')

        da1, da2 = xra.align(da1, da2, join='inner')
        empty_dims = [dim for dim, size in da1.sizes.items() if size == 0]
        if empty_dims:
            raise ValueError(f'No overlapping coordinates for dimension(s): {empty_dims}')

        da_diff = da1 - da2

        band_name = band_name if band_name is not None else 'Diff'
        d_MtDt = {
            f'{band_name}_Band_{i + 1}': {'description': f'{band_name} Band {i + 1}'} for i in range(da_diff.shape[0])
        }

        set_verbose(False)
        try:
            to_MBTIF(da_diff, Pa_TIF_Out, d_MtDt, _print=verbose)
        finally:
            set_verbose(True)

        if verbose:
            sprint(f'🟢 - Difference saved to {Pa_TIF_Out}')
    finally:
        ds1.close()
        ds2.close()
