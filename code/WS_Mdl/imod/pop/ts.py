# %% General Imports
import datetime as DT

import pandas as pd
from WS_Mdl.core.defaults import CRS
from WS_Mdl.core.mdl import Mdl_N
from WS_Mdl.core.style import sprint


# %%
def Agg_outlet_TS(
    MdlN: str,
    Pa_clip: str,
    save: bool = True,
    overwrite: bool = False,
    start_year: str = 'from_INI',
    end_year: str = 'from_INI',
):
    """Aggregate outlet flows over inclusive years, defaulting to the INI range."""

    M = Mdl_N(MdlN)
    start_year = M.SP_1st_DT.year if start_year == 'from_INI' else int(start_year)
    end_year = M.SP_last_DT.year if end_year == 'from_INI' else int(end_year)
    start_date = max(
        pd.Timestamp(M.SP_1st_DT),
        pd.Timestamp(year=start_year, month=1, day=1),
    )
    end_date = min(
        pd.Timestamp(M.SP_last_DT - DT.timedelta(days=1)),
        pd.Timestamp(year=end_year, month=12, day=31),
    )
    if start_date > end_date:
        raise ValueError(
            f'No simulation dates overlap the requested outlet time-series years '
            f'{start_year}-{end_year}.'
        )

    # %% Create DF
    dates = pd.date_range(start=start_date, end=end_date)
    DF = pd.DataFrame({'date': dates})
    l_Fi = [i for i in M.Pa.Sim_Out.glob('*_OBS*.csv') if 'DRN' in i.name or 'RIV' in i.name]

    def read_outlet_csv(Pa_CSV, value_column=None):
        selected = []
        for chunk in pd.read_csv(Pa_CSV, chunksize=1000):
            obs_dates = M.SP_1st_DT + pd.to_timedelta(chunk.pop('time') - 1, unit='D')
            in_range = obs_dates.between(start_date, end_date)
            chunk = chunk.loc[in_range]
            values = (
                chunk[value_column] * -1
                if value_column is not None
                else chunk.sum(axis=1) * -1
            )
            selected.append(pd.Series(values.to_numpy(), index=obs_dates.loc[in_range]))
        if not selected:
            return pd.Series(index=dates, dtype='float64')
        return pd.concat(selected).reindex(dates)

    # %% RIV & DRN
    for F in l_Fi[:]:
        sprint(f'Aggregating {F.stem} ... ', end='', set_time=True)
        DF[F.stem] = read_outlet_csv(F).to_numpy()
        sprint('🟢', print_time=True)

    # %% SFR
    Pa_SFR = next(iter(M.Pa.Sim_Out.glob('*SFR*.csv')), None)
    if Pa_SFR:
        DF['SFR_outlet'] = read_outlet_csv(Pa_SFR, 'OUTLET_DOWNSTREAM-FLOW').to_numpy()

    # MSW qrun
    import geopandas as gpd

    GDF_CB = gpd.read_file(Pa_clip)

    if (GDF_CB.crs != CRS) or (GDF_CB.crs is None):  # Set default CRS
        GDF_CB = GDF_CB.set_crs(CRS, allow_override=True)

    # qrun
    try:
        # Load qrun IDFs to xarray
        import imod

        A = imod.idf.open(M.Pa.MSW / 'bdgqrun/area_L1.IDF')  # Area array
        DA_qrun = imod.idf.open(M.Pa.MSW / 'bdgqrun/bdgqrun_*_L*.IDF')
        DA_qrun = DA_qrun.sel(time=slice(start_date, end_date))
        DA_qrun = DA_qrun * A * (-1)

        # Expose X/Y as spatial dimensions for rioxarray; this is needed for clipping.
        DA_Qrun_Rio = DA_qrun.rio.set_spatial_dims(x_dim='x', y_dim='y', inplace=False)

        # Ensure CRS compatibility # If CRS metadata is missing, use default
        if DA_Qrun_Rio.rio.crs != CRS:
            DA_Qrun_Rio.rio.write_crs(CRS, inplace=True)

        # Clip while preserving the original x/y grid shape; outside the polygon becomes NaN.
        DA_qrun_clip = DA_Qrun_Rio.rio.clip(GDF_CB.geometry, CRS, drop=False)

        # Sum and append
        DA_qrun_clip_sum = DA_qrun_clip.sum(dim=('layer', 'x', 'y'))
        qrun = pd.Series(
            DA_qrun_clip_sum.values,
            index=pd.DatetimeIndex(DA_qrun_clip_sum.time.values),
        )
        DF['qrun'] = qrun.reindex(dates).to_numpy()
        sprint(f'  🟢 - Sucessfully appended {MdlN} MSW qrun')
    except Exception as e:
        sprint(f'  🔴 - Failed to read {MdlN} MSW qrun. Error:\n{e}')

    if save:
        Pa_Out = M.Pa.PoP_Out_MdlN / f'outlet_TS_{MdlN}.csv'
        Pa_Out.parent.mkdir(parents=True, exist_ok=True)
        DF.to_csv(Pa_Out, index=False)

    return DF
