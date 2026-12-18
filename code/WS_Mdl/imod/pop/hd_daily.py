"""
hd_daily.py - PoP: export the DAILY heads of 1 layer per member.

Per member and calendar year 1 multi-band GeoTIFF:
    PoP/Out/<ScN>/GW_HD_Daily/L<L>/GW_HD_L<L>_daily_<year>_<member>_<ScN>.tif
        band i      head on day i of that year, int16 in cm NAP, nodata -32768
        band description = date (YYYY-MM-DD); EPSG:28992; DEFLATE compression

Use from PoP_multi.py (step 'daily_export'), or directly:
    c_HD_Daily_Export(['NBr131', 'NBr132', 'NBr133'], ScN='Hd_2050'
"""

import numpy as np

NODATA = -32768


def c_HD_Daily_Export(
    l_MdlN,
    ScN=None,
    layer=1,
    start_year='from_INI',
    end_year='from_INI',
    skip_years=0,
):
    from WS_Mdl.core.mdl import Mdl_N
    from WS_Mdl.core.style import Sep, green, sprint
    from WS_Mdl.imod.pop.hd_multi import _ScN_Pa_Dir, o_HD_Bin_Multi

    sprint('----- c_HD_Daily_Export initiated -----', style=green)
    l_MdlN = [l_MdlN] if isinstance(l_MdlN, str) else list(l_MdlN)
    M = Mdl_N(l_MdlN[0])
    ScN = M.MdlN if ScN is None else ScN
    Y0 = (M.SP_1st_DT.year if start_year == 'from_INI' else int(start_year)) + skip_years
    Y1 = M.SP_last_DT.year if end_year == 'from_INI' else int(end_year)

    sprint(f'--- Loading heads (layer {layer})...')
    DA, l_Pa_Bin = o_HD_Bin_Multi(l_MdlN, l_Ls=[layer], start_year=Y0, end_year=Y1)
    DA = DA.sel(layer=layer)
    dates = DA.time.values.astype('datetime64[D]')
    step = np.unique(np.diff(dates).astype(int))
    if step.tolist() != [1]:
        raise ValueError(f'the heads are not daily (time steps of {step.tolist()} days); the duration analysis needs '
                         'daily values')
    years = dates.astype('datetime64[Y]').astype(int) + 1970
    sprint(f'  {DA.sizes["y"]} x {DA.sizes["x"]} cells, {len(l_MdlN)} members, {Y0}-{Y1}')

    Pa_Dir = _ScN_Pa_Dir(M, ScN, 'GW_HD_Daily') / f'L{layer}'
    Pa_Dir.mkdir(parents=True, exist_ok=True)
    import rasterio
    from rasterio.transform import from_origin

    x, y = DA.x.values, DA.y.values
    flip = y[0] < y[-1]  # GeoTIFF rows run north -> south
    dx, dy = abs(x[1] - x[0]), abs(y[1] - y[0])
    transform = from_origin(x.min() - dx / 2, y.max() + dy / 2, dx, dy)
    for sim in DA.sim.values:
        for yr in np.unique(years):
            idx = np.flatnonzero(years == yr)
            h = DA.sel(sim=sim).isel(time=idx).values  # 1 year in memory
            ok = np.isfinite(h)
            if ok.any() and np.abs(h[ok]).max() >= 327:
                raise ValueError('head beyond +-327 m: does not fit int16 in cm')
            cm = np.where(ok, np.round(h * 100), NODATA).astype('int16')
            Pa = Pa_Dir / f'GW_HD_L{layer}_daily_{yr}_{sim}_{ScN}.tif'
            prof = dict(driver='GTiff', width=len(x), height=len(y), count=cm.shape[0], dtype='int16',
                        crs='EPSG:28992', transform=transform, nodata=NODATA, compress='deflate', predictor=2,
                        tiled=True, blockxsize=256, blockysize=256, BIGTIFF='IF_SAFER')
            with rasterio.open(Pa, 'w', **prof) as dst:
                dst.write(cm[:, ::-1] if flip else cm)
                dst.scales = [0.01] * cm.shape[0]
                for i, d in enumerate(dates[idx]):
                    dst.set_band_description(i + 1, str(d))
                dst.update_tags(variable='head', unit='m NAP (stored as cm, scale 0.01)', member=str(sim),
                                scenario=str(ScN), layer=str(layer), year=str(yr))
            sprint(f'  - {Pa.name} ({Pa.stat().st_size / 1e6:.0f} MB) 🟢')

    with open(Pa_Dir / 'metadata.txt', 'w') as f:
        f.write(f'scenario: {ScN}\nmodel: {", ".join(l_MdlN)}\nlayer: {layer}\n'
                f'years: {Y0}-{Y1} (skip_years={skip_years})\n'
                f'created from: {" | ".join(str(p) for p in l_Pa_Bin)}\n'
                'bands: 1 per day (description = date), int16 cm NAP, scale 0.01, nodata -32768\n')
    sprint('🟢🟢🟢')
    print(Sep)
