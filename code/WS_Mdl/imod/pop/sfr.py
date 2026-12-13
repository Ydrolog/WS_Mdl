# %% Default imports
# import importlib as IL
import warnings

import numpy as np
import pandas as pd
import rioxarray  # Noqa: F401
import WS_Mdl.core.df  # noqa: F401
import xarray as xra
from WS_Mdl.core.mdl import Mdl_N
from WS_Mdl.core.runtime import timed_Exe
from WS_Mdl.core.style import Sep, Sep_2, green, set_verbose, sprint, style_reset

# %% End of default imports

__all__ = [
    'SFR_Bin_Par_to_TIF',
    'SFR_Bin_to_DS',
    'SFR_CBC_Par_to_TIF',
    'SFR_CBC_to_DS',
    'c_Stg_AVGs',
]


def c_Stg_Pctl(MdlN: str, Pctls: list = [5, 10, 50, 90, 95]):  # 666 Finish it off and add to Smk procedure
    """Prepare SFR stage observations for percentile calculations.

    Reads the SFR observation CSV and derives date and month columns. The
    percentile calculation and raster export are not currently implemented;
    ``Pctls`` is therefore unused.
    """
    # %% Prep
    M = Mdl_N(MdlN)

    # %% Load + Prep DF
    Pa_SFR_Out = M.Pa.Sim_Out / f'{M.MdlN}.SFR6.obs.output.csv'
    DF_ = pd.read_csv(Pa_SFR_Out)

    date = M.SP_1st_DT + pd.to_timedelta(DF_['time'] - 1, unit='D')

    DF = pd.concat(
        [
            pd.DataFrame({'date': date, 'month': date.dt.month}, index=DF_.index),
            DF_.filter(like='STAGE_L'),
        ],
        axis=1,
    )

    # %% Calc Pctls
    # Cols = [c for c in DF.columns if c.startswith('STAGE_L')]
    # DF_AVG = pd.DataFrame(
    #     {
    #         'AVG_Stg_summer': DF.loc[(DF['month'] > 3) & (DF['month'] < 10)].copy()[Cols].mean(axis='index'),
    #         'AVG_Stg_winter': DF.loc[(DF['month'] >= 10) | (DF['month'] <= 3)].copy()[Cols].mean(axis='index'),
    #     }
    # )
    # DF_AVG['AVG_Stg_winter_m_summer'] = DF_AVG['AVG_Stg_winter'] - DF_AVG['AVG_Stg_summer']

    # # %% Calc XY
    # DF_AVG[['L', 'R', 'C']] = DF_AVG.index.to_series().str.extract(r'L(\d+)_R(\d+)_C(\d+)').astype(int)
    # DF_AVG = DF_AVG.ws.Calc_XY(M.Xmin, M.Ymax, M.cellsize)

    # # %% Convert to DA
    # DA = DF_AVG.set_index(['y', 'x'])[['AVG_Stg_summer', 'AVG_Stg_winter', 'AVG_Stg_winter_m_summer']].to_xarray()

    # # %% Save stage .IDFs
    # (M.Pa.PoP_Out_MdlN / 'SFR/Stg').mkdir(parents=True, exist_ok=True)
    # for Par in DA.data_vars:
    #     DA_ = DA[Par].rio.write_crs('EPSG:28992')
    #     DA_.rio.to_raster(M.Pa.PoP_Out_MdlN / f'SFR/Stg/SFR_{Par}_{M.MdlN}.TIF')

    # return DA


def _SFR_Bin_Stg_AVGs(DS: xra.Dataset, start_year: int, end_year: int) -> xra.Dataset:
    """Calculate seasonal and full-period stage averages from SFR binary observations."""
    if 'stage_sfr' not in DS:
        raise ValueError(f"SFR binary dataset has no 'stage_sfr' variable: {list(DS.data_vars)}.")

    stage = DS['stage_sfr']
    in_range = (stage.time.dt.year >= start_year) & (stage.time.dt.year <= end_year)
    stage = stage.where(in_range, drop=True)
    summer = (stage.time.dt.month > 3) & (stage.time.dt.month < 10)
    summer_avg = stage.where(summer, drop=True).mean(dim=['time', 'layer'])
    winter_avg = stage.where(~summer, drop=True).mean(dim=['time', 'layer'])

    return xra.Dataset(
        {
            'Stg_summer_AVG': summer_avg,
            'Stg_winter_AVG': winter_avg,
            'Stg_AVG': stage.mean(dim=['time', 'layer']),
            'Stg_winter_m_summer_AVG': winter_avg - summer_avg,
        }
    )


def c_Stg_AVGs(
    MdlN,
    start_year: str = 'from_INI',
    end_year: str = 'from_INI',
):
    """
    Calculate SFR stage and depth averages and save them as GeoTIFFs.

    Seasonal and full-period averages are calculated for the inclusive year
    range. A ``from_INI`` bound uses the corresponding simulation date in the
    model INI file. Per-reach binary stage observations are preferred, with
    legacy CSV output used when the binary file is unavailable.
    """
    sprint(Sep)
    sprint(f'----- SFR stage & depth AVGs - {MdlN} -----\n', style=green)
    # Imports
    sprint('--- Importing ... ', end='', set_time=True)
    from WS_Mdl.imod.sfr.export import Par_to_Rst

    sprint('🟢', print_time=True)

    # %% Prep
    sprint('--- Loading SFR stage output ... ', end='', set_time=True)
    M = Mdl_N(MdlN)
    start_year = M.SP_1st_DT.year if start_year == 'from_INI' else int(start_year)
    end_year = M.SP_last_DT.year if end_year == 'from_INI' else int(end_year)

    # %% Load + calculate stage averages
    Pa_Stage_Bin = M.Pa.Sim_Out / f'stage_{M.MdlN}.SFR6.bin'
    if Pa_Stage_Bin.is_file():
        sprint(f'binary observations: {Pa_Stage_Bin} ... ', end='')
        DA = _SFR_Bin_Stg_AVGs(SFR_Bin_to_DS(MdlN), start_year, end_year)
    else:
        Pa_SFR_Out = M.Pa.Sim_Out / f'{M.MdlN}.SFR6.obs.output.csv'
        if not Pa_SFR_Out.is_file():
            raise FileNotFoundError(
                f'SFR stage observations not found in binary or CSV format: '
                f'{Pa_Stage_Bin}, {Pa_SFR_Out}'
            )
        sprint(f'CSV: {Pa_SFR_Out} ... ', end='')
        DF_ = pd.read_csv(Pa_SFR_Out)

        date = M.SP_1st_DT + pd.to_timedelta(DF_['time'] - 1, unit='D')
        DF = pd.concat(
            [
                pd.DataFrame({'date': date, 'month': date.dt.month}, index=DF_.index),
                DF_.filter(like='STAGE_L'),
            ],
            axis=1,
        )
        DF = DF.loc[(DF.date.dt.year <= end_year) & (DF.date.dt.year >= start_year)]

        Cols = [c for c in DF.columns if c.startswith('STAGE_L')]
        if not Cols:
            raise ValueError(
                f'No SFR stage data found in {Pa_SFR_Out}, and binary observations are missing at {Pa_Stage_Bin}.'
            )

        DF_AVG = pd.DataFrame(
            {
                'Stg_summer_AVG': DF.loc[(DF['month'] > 3) & (DF['month'] < 10), Cols].mean(axis='index'),
                'Stg_winter_AVG': DF.loc[(DF['month'] >= 10) | (DF['month'] <= 3), Cols].mean(axis='index'),
                'Stg_AVG': DF[Cols].mean(axis='index'),
            }
        )
        DF_AVG['Stg_winter_m_summer_AVG'] = DF_AVG['Stg_winter_AVG'] - DF_AVG['Stg_summer_AVG']

        DF_AVG[['L', 'R', 'C']] = DF_AVG.index.to_series().str.extract(r'L(\d+)_R(\d+)_C(\d+)').astype(int)
        DF_AVG = DF_AVG.ws.Calc_XY(M.Xmin, M.Ymax, M.cellsize)

        Rmin, Rmax = DF_AVG['R'].min(), DF_AVG['R'].max()
        Cmin, Cmax = DF_AVG['C'].min(), DF_AVG['C'].max()
        DA = DF_AVG.set_index(['y', 'x'])[
            ['Stg_summer_AVG', 'Stg_winter_AVG', 'Stg_winter_m_summer_AVG', 'Stg_AVG']
        ].to_xarray()

        # Restore missing rows and columns so the output has regular model-cell spacing.
        x = M.Xmin + (np.arange(Cmin, Cmax + 1) - 0.5) * M.cellsize
        y = M.Ymax - (np.arange(Rmin, Rmax + 1) - 0.5) * M.cellsize
        DA = DA.reindex(x=x, y=y)
    sprint('🟢', print_time=True)

    # %% Load rtp (for depth Calcs)
    sprint('--- Loading rtp ... ', end='', set_time=True)
    A_rtp = Par_to_Rst(M.MdlN, 'rtp', verbose=False)
    set_verbose(True)
    DA_rtp = xra.DataArray(
        A_rtp,
        dims=('y', 'x'),
        coords={
            'x': M.Xmin + (np.arange(A_rtp.shape[1]) + 0.5) * M.cellsize,
            'y': M.Ymax - (np.arange(A_rtp.shape[0]) + 0.5) * M.cellsize,
        },
    ).rio.write_crs('EPSG:28992')
    sprint('🟢', print_time=True)

    # %% Save stage TIFs, then depth TIFs
    sprint('--- Saving stage TIFs ... ', set_time=True)
    (M.Pa.PoP_Out_MdlN / 'SFR/Stg').mkdir(parents=True, exist_ok=True)
    (M.Pa.PoP_Out_MdlN / 'SFR/depth').mkdir(parents=True, exist_ok=True)
    for Par in DA.data_vars:
        print(f'  - {Par} ... ', end='', flush=True)
        DA_ = DA[Par].rio.write_crs('EPSG:28992')
        DA_.rio.to_raster(M.Pa.PoP_Out_MdlN / f'SFR/Stg/SFR_{Par}_{M.MdlN}.TIF')
        if '_m_' not in Par:  # depth winter_m_summer is the same as Stg, thus unnecessary.
            DA_, DA_rtp_ = xra.align(DA_, DA_rtp, join='left')
            DA_depth = DA_ - DA_rtp_
            DA_depth.name = Par.replace('Stg', 'depth')
            DA_depth.rio.to_raster(M.Pa.PoP_Out_MdlN / f'SFR/depth/SFR_{DA_depth.name}_{M.MdlN}.TIF')
        sprint('🟢', print_time=True)

    sprint(Sep)

    # 666 Change function to 1st convert whole DF into DA (not just AVGs) and return that DA so other things (e.g. AVG stage per year) can be calculated from that DA.


# %%
def stage_TS(
    MdlN: str,
    MdlN_RIV: str,
    N_system_RIV: int = None,
    N_system_DRN: int = None,
    min_date: str = None,
    max_date: str = None,
    load_HD: bool = True,
    load_HD_RIV: bool = True,
    load_P: bool = True,
    SFR_Out_Col_prefix: str = 'STAGE_',
    extra_verbose=False,
):
    """
    Generate interactive SFR stage time-series plots for selected reaches.

    Loads SFR, river, drain, head, and optional precipitation data, then prompts
    for reaches or cells and writes an HTML plot for each selection. Optional
    model-system numbers are prompted for when omitted.

    Parameters
    ----------
    MdlN : str
        Model providing SFR and related groundwater data.
    MdlN_RIV : str
        Model providing river-stage and head data.
    N_system_RIV, N_system_DRN : int, optional
        One-based river and drain system numbers to plot.
    min_date, max_date : str, optional
        Inclusive date limits for the time series.
    load_HD, load_HD_RIV, load_P : bool
        Whether to load main-model heads, river-model heads, and precipitation.
    SFR_Out_Col_prefix : str
        Prefix for stage columns in the SFR observation CSV.
    extra_verbose : bool
        Enable additional progress output.

    Returns
    -------
    None
    """

    # %% Inputs for testing
    # MdlN = 'NBr100'
    # MdlN_RIV = 'NBr102'
    # N_system_RIV: int = 3
    # N_system_DRN: int = 1
    # min_date = None
    # max_date = '2001-12-31'
    # load_HD: bool = True
    # load_HD_RIV: bool = True
    # load_P: bool = True
    # SFR_Out_Col_prefix: str = 'STAGE_'

    # %% Extra imports
    sprint(Sep)
    sprint(
        f'----- Generating SFR stage TS plots for: {MdlN} (SFR) & {MdlN_RIV} (RIV). RIV & DRN systems: {N_system_RIV} & {N_system_DRN} -----\n'
    )
    sprint('--- Extra imports ... ', end='', set_time=True)
    import re
    from datetime import datetime as DT

    import plotly.graph_objects as go
    from imod import idf
    from tqdm.dask import TqdmCallback
    from WS_Mdl.imod import ini, prj
    from WS_Mdl.imod.mf6.obs import o_HD_OBS_L_Bin
    from WS_Mdl.imod.msw.mete_grid import to_DF
    from WS_Mdl.imod.msw.meteo import to_XA
    from WS_Mdl.imod.prj import r_with_OBS
    from WS_Mdl.imod.sfr.info import SFR_PkgD_to_DF, get_SFR_OBS_Out_Pas
    from WS_Mdl.imod.xr import clip_Mdl_area
    from WS_Mdl.viz.ts import SFR_reach_TS
    from WS_Mdl.xr.spatial import get_value

    sprint('🟢', print_time=True)

    # region ----- Load data -------------------------------------------------------
    sprint('--- Loading data ... ')

    # %% Load PRJ data
    sprint(' -- Loading PRJ data ... ', end='', set_time=True)
    M = Mdl_N(MdlN)
    M_RIV = Mdl_N(MdlN_RIV)
    Pa = M.Pa
    Pa_RIV = M_RIV.Pa

    d_INI = ini.as_d(Pa.INI)
    Xmin, Ymin, Xmax, Ymax, cellsize, N_R, N_C = ini.Mdl_Dmns(Pa.INI)
    SP_date_1st = DT.strftime(DT.strptime(d_INI['SDATE'], '%Y%m%d'), '%Y-%m-%d')
    dx = dy = float(d_INI['CELLSIZE'])

    d_INI_RIV = ini.as_d(Pa_RIV.INI)
    SP_date_1st_RIV = DT.strftime(DT.strptime(d_INI_RIV['SDATE'], '%Y%m%d'), '%Y-%m-%d')

    # Check that model dimensions are the same
    if (Xmin, Ymin, Xmax, Ymax, cellsize, N_R, N_C) != ini.Mdl_Dmns(Pa_RIV.INI):
        print('Warning: Model dimensions for RIV model differ from main model.')

    PRJ, PRJ_OBS = r_with_OBS(Pa.PRJ)
    sprint('🟢', print_time=True)

    # %% Load SFR data
    sprint(' -- Loading SFR data ... ', end='', set_time=True, verbose_out=extra_verbose)
    DF_ = pd.read_csv(get_SFR_OBS_Out_Pas(MdlN))  # 666 replace 1. This needs to be standardized.
    DF = DF_[[i for i in DF_.columns if i == 'time' or 'L' in i]].copy()
    DF['time'] = pd.to_datetime(SP_date_1st) + pd.to_timedelta(DF['time'] - 1, unit='D')
    if min_date is not None:
        DF = DF.loc[DF['time'] >= pd.to_datetime(min_date)]
    if max_date is not None:
        DF = DF.loc[DF['time'] <= pd.to_datetime(max_date)]
    DF = DF.reset_index(drop=True)

    GDF_SFR = SFR_PkgD_to_DF(MdlN)
    reach_col = 'rno' if 'rno' in GDF_SFR.columns else 'reach'
    sfr_by_reach = GDF_SFR.set_index(reach_col, drop=False)
    sfr_by_cell = GDF_SFR.set_index(['k', 'i', 'j'], drop=False)

    def _first_sfr_row(row):
        """Return the first row when a cell lookup matches multiple reaches."""
        return row.iloc[0] if isinstance(row, pd.DataFrame) else row

    sprint('🟢', print_time=True, verbose_in=True)

    # %% Load RIV data
    sprint(' -- Loading RIV data ... ', end='', set_time=True, verbose_out=extra_verbose)
    RIV_params = ['conductance', 'stage', 'bottom_elevation', 'infiltration_factor']
    PRJ_RIV, PRJ_OBS_RIV = prj.r_with_OBS(Pa_RIV.PRJ)

    l_N_system_RIV_print = []
    for i in range(PRJ_RIV['(riv)']['n_system']):
        l_N_system_RIV_print.append(f'System {i + 1}:')
        for j in RIV_params:
            if 'path' in PRJ_RIV['(riv)'][j][i]:
                l_N_system_RIV_print.append(f'    {j:<20}: {PRJ_RIV["(riv)"][j][i]["path"].name}')
            elif 'constant' in PRJ_RIV['(riv)'][j][i]:
                l_N_system_RIV_print.append(f'    {j:<20}: {PRJ_RIV["(riv)"][j][i]["constant"]}')
            else:
                l_N_system_RIV_print.append(f'    {j:<20}: N/A')

    str_N_system_RIV_print = '\n'.join(l_N_system_RIV_print)

    if N_system_RIV is None:
        print(
            f'  - You need to choose one of {PRJ_RIV["(riv)"]["n_system"]} river systems.\nHere is some information about the RIV systems:\n{str_N_system_RIV_print}\n'
        )
        N_system_RIV = int(input('Select the number of the RIV system you want to plot (1-indexed).'))
    elif N_system_RIV < 1 or N_system_RIV > PRJ_RIV['(riv)']['n_system']:
        print(f'Invalid system number. It should be >= 1 & <= {PRJ_RIV["(riv)"]["n_system"]}.')
        # return

    A_RIV_Stg_winter = clip_Mdl_area(idf.open(PRJ_RIV['(riv)']['stage'][N_system_RIV - 1]['path']), MdlN=MdlN)
    A_RIV_Stg_summer = clip_Mdl_area(
        idf.open(PRJ_RIV['(riv)']['stage'][PRJ_RIV['(riv)']['n_system'] + N_system_RIV - 1]['path']), MdlN=MdlN
    )
    # A_RIV_Btm = clip_Mdl_area(idf.open(PRJ_RIV['(riv)']['bottom_elevation'][N_system_RIV - 1]['path']), MdlN=MdlN)

    sprint('🟢', print_time=True, verbose_in=True)
    # if A_RIV_Btm.notnull().sum().values == (A_RIV_Btm == A_RIV_Stg_winter).sum().values:
    #     sprint('    All river bottom elevations are equal to stage elevations.')

    # %% Load DRN data
    sprint(' -- Loading DRN data ... ', end='', set_time=True, verbose_out=extra_verbose)
    DRN_params = ['conductance', 'elevation', 'n_system', 'active']
    l_N_system_DRN_print = []
    for i in range(PRJ['(drn)']['n_system']):
        l_N_system_DRN_print.append(f'System {i + 1}:')
        if i in PRJ['(drn)'][i]:
            for j in DRN_params:
                if 'path' in PRJ['(drn)'][j][i]:
                    l_N_system_DRN_print.append(f'    {j:<20}: {PRJ["(drn)"][j][i]["path"].name}')
                elif 'constant' in PRJ['(drn)'][j][i]:
                    l_N_system_DRN_print.append(f'    {j:<20}: {PRJ["(drn)"][j][i]["constant"]}')
                else:
                    l_N_system_DRN_print.append(f'    {j:<20}: N/A')

    str_N_system_DRN_print = '\n'.join(l_N_system_DRN_print)

    if N_system_DRN is None:
        print(
            f'  - You need to choose one of {PRJ["(drn)"]["n_system"]} river systems.\nHere is some information about the DRN systems:\n{str_N_system_DRN_print}\n'
        )
        N_system_DRN = int(input('Select the number of the DRN system you want to plot (1-indexed).'))
    elif N_system_DRN < 1 or N_system_DRN > PRJ['(drn)']['n_system']:
        print(f'Invalid system number. It should be >= 1 & <= {PRJ["(drn)"]["n_system"]}.')
        # return

    A_DRN_Elv = clip_Mdl_area(idf.open(PRJ['(drn)']['elevation'][N_system_DRN - 1]['path']), MdlN=MdlN)
    sprint('🟢', print_time=True, verbose_in=True)

    # %% Load TOP and BOT data
    sprint(' -- Loading TOP BOT data ... ', end='', set_time=True, verbose_out=extra_verbose)
    l_Pa_TOP = [i['path'] for i in PRJ['(top)']['top']]
    A_TOP = clip_Mdl_area(
        idf.open(l_Pa_TOP, pattern=r'TOP_L{layer}_{name}'), MdlN=MdlN
    )  # We're just doing this to avoid errors - using {name} to capture the model number part - idf will use it for the DataArray name.
    l_Pa_BOT = [i['path'] for i in PRJ['(bot)']['bottom']]
    A_BOT = clip_Mdl_area(idf.open(l_Pa_BOT, pattern=r'BOT_L{layer}_{name}'), MdlN=MdlN)

    # Get layers relevant for SFR (HDS output can be too big to load to memory, and it's also efficient to just save the relevant layers)
    DF_ = pd.DataFrame({'L': GDF_SFR.k.value_counts().index, 'count': GDF_SFR.k.value_counts()})
    DF_['percentage'] = (GDF_SFR.k.value_counts(normalize=True) * 100).apply(lambda x: round(x, 2))
    l_SFR_Ls = [int(i) for i in sorted(DF_.loc[DF_['percentage'] >= 1, 'L'].unique())]
    sprint(
        f'  - Only layers containing >=1% of SFR reaches were loaded: {l_SFR_Ls}.\n     You can still request for a TS from the other layers, but it may take a while to load the data if you do.'
    )
    sprint('🟢', print_time=True, verbose_in=True)

    # %% meteo
    DF_meteo = timed_Exe(to_DF, PRJ, pre=' -- Listing P files in a DF ... ', post='🟢')

    set_verbose(True)

    # %% Load HD data
    sprint(f' -- Reading {MdlN} HD data ... ', end='', set_time=True)
    if load_HD:
        try:
            A_HD_ = o_HD_OBS_L_Bin(
                MdlN,
                l_L=l_SFR_Ls,
                min_date=DF['time'].min(),
                max_date=DF['time'].max(),
            ).astype('float32')
        except Exception as e:
            print(f'🔴🔴🔴 - An error occurred while loading HD data: {e}')
    sprint('🟢', print_time=True, verbose_in=True)

    sprint(f' -- Reading {MdlN_RIV} HD data ... ', end='', set_time=True)
    if load_HD_RIV:
        try:
            A_HD_RIV_ = o_HD_OBS_L_Bin(
                MdlN_RIV,
                l_L=l_SFR_Ls,
                min_date=DF['time'].min(),
                max_date=DF['time'].max(),
            ).astype('float32')
        except Exception as e:
            print(f'🔴🔴🔴 - An error occurred while loading HD data: {e}')
    sprint('🟢', print_time=True, verbose_in=True)
    sprint()
    # endregion ---------- Load data ----------

    # %% Iteration loop
    while True:
        In1 = input(
            f'    Start date is {DF["time"].min()} to {DF["time"].max()} for model {MdlN}.\n\n    Press any key except Y and E to continue using this temporal extent.\n    Press Y to set another temporal extent.\n    Press E to exit.\n    {green}'
        )
        if In1.upper() == 'E':
            sprint('🟢🟢🟢 - Finished SFR stage TS plotting.')
            sprint(Sep)
            break
        sprint(style_reset)

        start_date = (
            pd.to_datetime(input(f'    Enter start date (YYYY-MM-DD):\n    {green}'))
            if In1.upper() == 'Y'
            else DF['time'].min()
        )
        sprint(style_reset)
        end_date = (
            pd.to_datetime(input(f'    Enter end date (YYYY-MM-DD):\n    {green}'))
            if In1.upper() == 'Y'
            else DF['time'].max()
        )
        sprint(style_reset)

        DF_trim = (
            DF.copy().loc[(DF['time'] >= start_date) & (DF['time'] <= end_date)].reset_index(drop=True)
            if In1.upper() == 'Y'
            else DF.copy()
        )
        X_axis = DF_trim['time'].to_numpy(copy=False)
        month = DF_trim['time'].dt.month.to_numpy(copy=False)
        n_times = len(DF_trim)

        if load_P:
            DF_meteo_DT_trim = DF_meteo.loc[(DF_meteo['DT'] >= start_date) & (DF_meteo['DT'] <= end_date)].copy()
            A_P = to_XA(DF_meteo_DT_trim, 'P', MdlN, clip=True)
            print('\n')

        with TqdmCallback(desc=' -- Loading HD data for SFR-relevant layers and specified time range ... '):
            if load_HD:
                l_union = [i for i in l_SFR_Ls if i in A_HD_.layer.values]
                A_HD = A_HD_.sel(layer=l_union).sel(time=slice(start_date, end_date)).compute()
            if load_HD_RIV:
                l_union = [i for i in l_SFR_Ls if i in A_HD_RIV_.layer.values]
                A_HD_RIV = A_HD_RIV_.sel(layer=l_union).sel(time=slice(start_date, end_date)).compute()
            sprint(' 🟢')

        while True:
            try:
                In2 = input(
                    f"    Provide a cell ID (L R C) (with spaces or commas as separators) or a reach number. If you're providing a reach number, prefix it with 'R' (e.g., R15). Type 'E' to quit:\n    {green}"
                )
                sprint(style_reset)

                # IL.reload(plot_SFR) # Relic. For development so it doesn't need to reload big files.
                # Re-bind the function from the reloaded module
                plot_SFR_reach_TS = SFR_reach_TS

                sprint('  - Loading data for specified reach/cell ... ', verbose_out=extra_verbose)

                if In2.upper() == 'E':
                    break

                elif In2.upper().startswith('R'):
                    reach = int(In2.upper().replace('R', ''))
                    sfr_row = _first_sfr_row(sfr_by_reach.loc[reach])
                    L, R, C = int(sfr_row.k), int(sfr_row.i), int(sfr_row.j)
                else:
                    parts = re.split(r'[,\s]+', In2.strip())  # Split by commas and/or whitespace
                    L, R, C = [int(j) for j in parts]
                    sfr_row = _first_sfr_row(sfr_by_cell.loc[(L, R, C)])
                    reach = int(sfr_row[reach_col])
                X, Y = float(sfr_row.x), float(sfr_row.y)
                rtp = float(sfr_row.rtp)

                if load_P:
                    P_ts = get_value(A_P, X, Y, dx, dy)

                # Extract head time series at this location (compute to load from Dask)
                if load_HD:
                    try:
                        HD_ts = get_value(A_HD.sel(time=slice(start_date, end_date)), X, Y, dx, dy, L=L)
                    except Exception as e:
                        print(
                            f"    L {L} probably contains less than 1% of the SFR reaches, so its HD wasn't loaded.\nAn error occurred while extracting head time series: {e}"
                        )
                        print('    Attempting to load full head data for the specified layer ... ')
                        A_HD_L = A_HD_.sel(layer=L)
                        HD_ts = get_value(A_HD_L.sel(time=slice(start_date, end_date)), X, Y, dx, dy)
                    HD_values = HD_ts.values

                if load_HD_RIV:
                    try:
                        HD_ts_RIV = get_value(A_HD_RIV.sel(time=slice(start_date, end_date)), X, Y, dx, dy, L=L)
                    except Exception as e:
                        print(
                            f"    L {L} probably contains less than 1% of the SFR reaches, so its HD wasn't loaded.\nAn error occurred while extracting head time series: {e}"
                        )
                        print('    Attempting to load full head data for the specified layer ... ')
                        A_HD_L_RIV = A_HD_RIV_.sel(layer=L)
                        HD_ts_RIV = get_value(A_HD_L_RIV.sel(time=slice(start_date, end_date)), X, Y, dx, dy)
                    HD_RIV_values = HD_ts_RIV.values

                    # required keys: plot_type, y. Rest are kwargs for the plot type (e.g., line dict for scatter, marker dict for bar, etc.)

                # region - Design dictionary for plotting. Mandatory keys: plot_type, y. Rest are kwargs for the plot type (e.g., line dict for scatter, marker dict for bar, etc.)
                d_plot = {}

                load_P and d_plot.update(
                    {
                        f'{"Precipitation":<17}': {
                            'plot_type': go.Bar,
                            'y': P_ts.values if hasattr(P_ts, 'values') else P_ts,
                            'kwargs': {
                                'marker': dict(color='#919cd5', line=dict(color='#919cd5', width=3)),
                                'hovertemplate': '%{y:8.1f} mm',
                                'yaxis': 'y2',
                            },
                        }
                    }
                )

                load_HD and d_plot.update(
                    {
                        f'{"Head " + MdlN:<17}': {
                            'plot_type': go.Scatter,
                            'y': HD_values,
                            'kwargs': {
                                'mode': 'lines',
                                'line': dict(color='#b63a3a', width=3),
                                'hovertemplate': '%{y:3.3f} mNAP',
                            },
                        }
                    }
                )

                load_HD_RIV and d_plot.update(
                    {
                        f'{"Head " + MdlN_RIV:<17}': {
                            'plot_type': go.Scatter,
                            'y': HD_RIV_values,
                            'kwargs': {
                                'mode': 'lines',
                                'line': dict(color='#3a7fb8', width=3),
                                'hovertemplate': '%{y:3.3f} mNAP',
                            },
                        }
                    }
                )

                d_plot.update(
                    {
                        f'{"SFR stage":<17}': {
                            'plot_type': go.Scatter,
                            'y': DF_trim[f'{SFR_Out_Col_prefix}L{L}_R{R}_C{C}'].to_numpy(copy=False),
                            'kwargs': {
                                'mode': 'lines',
                                'line': dict(color='#ff0000', width=3),
                                'hovertemplate': '%{y:3.3f} mNAP',
                                # showlegend=True
                            },
                        }
                    }
                )

                d_plot.update(
                    {
                        f'{"SFR riverbet top":<17}': {
                            'plot_type': go.Scatter,
                            'y': np.full(n_times, rtp),
                            'kwargs': {
                                'mode': 'lines',
                                'line': dict(color='#ff0000', width=2, dash='dash'),
                                'hovertemplate': '%{y:3.3f} mNAP',
                            },
                        }
                    }
                )

                RIV_Stg_winter = round(float(get_value(A_RIV_Stg_winter, X, Y, dx, dy)), 3)
                RIV_Stg_summer = round(float(get_value(A_RIV_Stg_summer, X, Y, dx, dy)), 3)
                RIV_Stg = np.where(np.isin(month, [10, 11, 12, 1, 2, 3]), RIV_Stg_winter, RIV_Stg_summer)

                d_plot.update(
                    {
                        f'{"RIV stage":<17}': {
                            'plot_type': go.Scatter,
                            'y': RIV_Stg,
                            'kwargs': {
                                'mode': 'lines',
                                'line': dict(color='#0000ff', width=3),
                                'hovertemplate': '%{y:3.3f} mNAP',
                            },
                        }
                    }
                )
                # d_plot.update(
                #     {
                #         f'{"RIV bottom":<17}': {
                #             'plot_type': go.Scatter,
                #             'y': [round(float(get_value(A_RIV_Btm, X, Y, dx, dy)), 3)] * len(DF_trim),
                #             'kwargs': {
                #                 'mode': 'lines',
                #                 'line': dict(color='#0000ff', width=2, dash='dash'),
                #                 'hovertemplate': '%{y:3.3f} mNAP',
                #             },
                #         }
                #     }
                # )
                d_plot.update(
                    {
                        f'{"DRN elevation":<17}': {
                            'plot_type': go.Scatter,
                            'y': np.full(n_times, round(float(get_value(A_DRN_Elv, X, Y, dx, dy)), 3)),
                            'kwargs': {
                                'mode': 'lines',
                                'line': dict(color='#d000ff', width=2, dash='dot'),
                                'hovertemplate': '%{y:3.3f} mNAP',
                            },
                        }
                    }
                )

                d_plot.update(
                    {
                        f'{"top":<17}': {
                            'plot_type': go.Scatter,
                            'y': np.full(n_times, round(float(get_value(A_TOP, X, Y, dx, dy, L=L)), 3)),
                            'kwargs': {
                                'mode': 'lines',
                                'line': dict(color='#a47300', width=2, dash='dash'),
                                'hovertemplate': '%{y:3.3f} mNAP',
                            },
                        }
                    }
                )

                d_plot.update(
                    {
                        f'{"bottom":<17}': {
                            'plot_type': go.Scatter,
                            'y': np.full(n_times, round(float(get_value(A_BOT, X, Y, dx, dy, L=L)), 3)),
                            'kwargs': {
                                'mode': 'lines',
                                'line': dict(color='#a47300', width=2, dash='dash'),
                                'hovertemplate': '%{y:3.3f} mNAP',
                            },
                        }
                    }
                )
                # endregion

                r_info = f'reach: {reach}, L: {L}, R: {R}, C: {C}, X: {X}, Y: {Y}, MdlN: {MdlN}, MdlN_RIV: {MdlN_RIV}'

                sprint('  - Plotting ... ', end='', set_time=True, verbose_in=True)

                Pa_Out = Pa.PoP_Out_MdlN / f'SFR/Stg/TS/r{reach}.html'
                Pa_Out.parent.mkdir(parents=True, exist_ok=True)

                plot_SFR_reach_TS(sub_title=r_info, X_axis=X_axis, d_plot=d_plot, Pa_Out=Pa_Out)
                sprint('  🟢', print_time=True)
                sprint(f'\n {Sep_2}')
            except Exception as e:  # probably redundant to plot that much
                err_lines = [f' 🔴🔴 - Error type: {type(e).__name__}', f' - Details: {e}']

                if isinstance(e, KeyError):
                    missing_key = str(e).strip('\'"')
                    err_lines.append(f' - Missing key/column: {missing_key}')

                    if re.match(r'^L\d+_R\d+_C\d+$', missing_key):
                        obs_cols = [
                            c
                            for c in DF_trim.columns
                            if isinstance(c, str) and c.startswith('L') and '_R' in c and '_C' in c
                        ]
                        err_lines.append(
                            ' - This usually means the SFR OBS CSV has no stage column for the selected cell (or a different naming/indexing convention is used).'
                        )
                        if len(obs_cols) > 0:
                            err_lines.append(
                                f' - Example available SFR columns: {", ".join(obs_cols[:5])}{" ..." if len(obs_cols) > 5 else ""}'
                            )
                        if 'reach' in locals():
                            err_lines.append(
                                f' - Requested selection resolved to reach {reach} at L{L}_R{R}_C{C}. Verify this cell exists in the OBS output and rerun the model if needed.'
                            )

                elif isinstance(e, ValueError):
                    err_lines.append(
                        " - Input format should be either: 'R<reach>' (e.g., R15) or three integers 'L R C' (e.g., 11 51 50)."
                    )

                sprint('\n'.join(err_lines))
                sprint('    Please try again.')


def _read_SFR_CBC_timestep(
    Pa_CBC,
    header,
    dtype,
    shape,
    reach_to_cell,
    downstream_pair_codes=None,
    pair_stride=None,
):  # vibe-coded
    """Read one IMETH=6 SFR budget record and aggregate its values by cell.

    When downstream connection codes are provided, retain only those pairs and
    reverse their sign before aggregation.
    """
    from imod.mf6.out.cbc import read_imeth6_budgets

    table = read_imeth6_budgets(Pa_CBC, header.nlist, dtype, header.pos)
    reach = table['id1'].astype(np.int64, copy=False)
    valid = (reach >= 0) & (reach < reach_to_cell.size)
    values = table['budget']
    if downstream_pair_codes is not None:
        pair_codes = reach * pair_stride + table['id2']
        valid &= np.isin(pair_codes, downstream_pair_codes)
        values = -values

    indices = np.full(reach.shape, -1, dtype=np.int64)
    indices[valid] = reach_to_cell[reach[valid]]
    valid &= indices >= 0

    out = np.full(np.prod(shape), np.nan, dtype=np.float64)
    indices = indices[valid]
    out[np.unique(indices)] = 0.0
    np.add.at(out, indices, values[valid])
    return out.reshape(shape)


def _read_SFR_Bin_timestep(Pa_Bin, row, n_time, n_obs, value_dtype, data_offset, cell_indices, shape):
    """Read one observation record and aggregate its values onto the model grid."""
    data = np.memmap(
        Pa_Bin,
        dtype=value_dtype,
        mode='r',
        offset=data_offset,
        shape=(n_time, n_obs + 1),
    )
    values = data[row, 1:]
    out = np.full(np.prod(shape), np.nan, dtype=np.float64)
    out[np.unique(cell_indices)] = 0.0
    np.add.at(out, cell_indices, values)
    return out.reshape(shape)


def SFR_CBC_to_DS(MdlN: str, Pa_CBC: str = None) -> xra.Dataset:
    """
    Lazily read all SFR CBC parameters into a model-grid Dataset.

    Values are summed when multiple reaches or connections occur in one cell.
    For ``flow-ja-face``, each connection is assigned to its source reach cell.
    CBC elapsed times are converted to dates relative to the model start date.

    Parameters
    ----------
    MdlN : str
        Model whose SFR package data and grid define the output.
    Pa_CBC : str or path-like, optional
        CBC file to read. Defaults to the model's ``<MdlN>.SFR6.cbc`` output.

    Returns
    -------
    xarray.Dataset
        Lazily loaded SFR budget variables on the model grid.
    """
    import dask.array as dsa
    from dask import delayed
    from imod.mf6.out.cbc import Imeth6Header, read_cbc_headers
    from WS_Mdl.imod.sfr.info import SFR_ConnD_to_DF, SFR_PkgD_to_DF

    M = Mdl_N(MdlN)
    Pa_CBC = M.Pa.Sim_Out / f'{M.MdlN}.SFR6.cbc' if Pa_CBC is None else Pa_CBC
    headers = read_cbc_headers(Pa_CBC)

    DF_SFR = SFR_PkgD_to_DF(MdlN, Calc_Cond=False)
    cell_data = DF_SFR[['rno', 'k', 'i', 'j']].dropna().astype(np.int64)
    shape = (M.N_L, M.N_R, M.N_C)
    reach_to_cell = np.full(int(DF_SFR['rno'].max()) + 1, -1, dtype=np.int64)
    reach_to_cell[cell_data['rno']] = (
        (cell_data['k'] - 1) * M.N_R * M.N_C + (cell_data['i'] - 1) * M.N_C + cell_data['j'] - 1
    )

    pair_stride = reach_to_cell.size
    DF_Conn = SFR_ConnD_to_DF(MdlN)
    downstream_pair_codes = np.array(
        [
            reach * pair_stride - connection
            for reach, connections in DF_Conn[['reach_N', 'connections']].itertuples(index=False)
            for connection in connections
            if connection < 0
        ],
        dtype=np.int64,
    )

    data_vars = {}
    time = None
    for Par, header_list in headers.items():
        if not all(isinstance(header, Imeth6Header) for header in header_list):
            continue

        Par_time = np.array([header.totim for header in header_list])
        if time is None:
            time = Par_time
        elif not np.array_equal(time, Par_time):
            raise ValueError(f'Time coordinates differ for SFR CBC parameter {Par!r}.')

        dtype = np.dtype(
            [('id1', np.int32), ('id2', np.int32), ('budget', np.float64)]
            + [(name, np.float64) for name in header_list[0].auxtxt]
        )
        data_vars[Par] = (
            ('time', 'layer', 'y', 'x'),
            dsa.stack(
                [
                    dsa.from_delayed(
                        delayed(_read_SFR_CBC_timestep)(str(Pa_CBC), header, dtype, shape, reach_to_cell),
                        shape=shape,
                        dtype=np.float64,
                    )
                    for header in header_list
                ]
            ),
        )
        if Par == 'flow-ja-face_sfr':
            data_vars['downstream-flow_sfr'] = (
                ('time', 'layer', 'y', 'x'),
                dsa.stack(
                    [
                        dsa.from_delayed(
                            delayed(_read_SFR_CBC_timestep)(
                                str(Pa_CBC),
                                header,
                                dtype,
                                shape,
                                reach_to_cell,
                                downstream_pair_codes,
                                pair_stride,
                            ),
                            shape=shape,
                            dtype=np.float64,
                        )
                        for header in header_list
                    ]
                ),
            )

    if not data_vars:
        raise ValueError(f'No IMETH=6 SFR budget parameters found in {Pa_CBC}.')

    time = M.SP_1st_DT + pd.to_timedelta(time - 1, unit='D')
    return xra.Dataset(
        data_vars,
        coords={
            'time': time,
            'layer': np.arange(1, M.N_L + 1),
            'y': M.Ys,
            'x': M.Xs,
        },
        attrs={
            'source': str(Pa_CBC),
            'aggregation': 'sum per model cell; flow-ja-face assigned by source reach',
        },
    ).rio.write_crs('EPSG:28992')


def SFR_Bin_to_DS(MdlN: str, allow_partial: bool = False) -> xra.Dataset:
    """
    Lazily read SFR continuous binary observation files into a model-grid Dataset.

    Each ``<parameter>_<model>.SFR6.bin`` file becomes one data variable. Values
    from multiple observations in one model cell are summed. When ``allow_partial``
    is true, incomplete trailing records are ignored and all variables are
    truncated to their common time-coordinate prefix, allowing reads during a
    running simulation.

    Parameters
    ----------
    MdlN : str
        Model whose SFR observation files and grid define the output.
    allow_partial : bool, default False
        Whether to ignore incomplete trailing records and use only the shared
        complete time-coordinate prefix across files.

    Returns
    -------
    xarray.Dataset
        Lazily loaded observation variables on the model grid, with elapsed
        times converted to dates from the model start date.
    """
    import dask.array as dsa
    from dask import delayed

    M = Mdl_N(MdlN)
    Pa_Bins = sorted(M.Pa.Sim_Out.glob(f'*_{M.MdlN}.SFR6.bin'))
    if not Pa_Bins:
        raise FileNotFoundError(f'No SFR binary observation files found in {M.Pa.Sim_Out}.')

    shape = (M.N_L, M.N_R, M.N_C)
    suffix = f'_{M.MdlN}.SFR6.bin'
    data_vars = {}
    time_values = None
    record_counts = {}
    incomplete_records = []

    for Pa_Bin in Pa_Bins:
        with Pa_Bin.open('rb') as f:
            descriptor = f.read(100).decode('ascii', errors='strict').strip().lower()
            descriptor_parts = descriptor.split()
            if len(descriptor_parts) != 3 or descriptor_parts[0] != 'cont':
                raise ValueError(f'{Pa_Bin} is not an MF6 continuous binary observation file.')

            precision, name_width_text = descriptor_parts[1:]
            if precision == 'double':
                value_dtype = np.dtype('<f8')
            elif precision == 'single':
                value_dtype = np.dtype('<f4')
            else:
                raise ValueError(f'Unsupported precision {precision!r} in {Pa_Bin}.')

            name_width = int(name_width_text)
            if name_width <= 0:
                raise ValueError(f'Invalid observation-name width {name_width} in {Pa_Bin}.')

            n_obs_bytes = f.read(4)
            if len(n_obs_bytes) != 4:
                raise ValueError(f'{Pa_Bin} has an incomplete binary observation header.')
            n_obs = int(np.frombuffer(n_obs_bytes, dtype='<i4', count=1)[0])
            if n_obs <= 0:
                raise ValueError(f'{Pa_Bin} contains no observations.')

            raw_names = f.read(n_obs * name_width)
            if len(raw_names) != n_obs * name_width:
                raise ValueError(f'{Pa_Bin} has an incomplete binary observation-name table.')
            obs_names = [
                name.decode('ascii').strip() for name in np.frombuffer(raw_names, dtype=f'S{name_width}', count=n_obs)
            ]
            data_offset = 104 + n_obs * name_width

        lrc = pd.Series(obs_names).str.extract(r'^L(\d+)_R(\d+)_C(\d+)$')
        if lrc.isna().to_numpy().any():
            invalid_names = [name for name, valid in zip(obs_names, lrc.notna().all(axis=1)) if not valid]
            raise ValueError(f'{Pa_Bin} contains observation names that are not SFR cell names: {invalid_names[:5]}.')
        lrc = lrc.astype(np.int64)
        layer = lrc[0].to_numpy()
        row = lrc[1].to_numpy()
        column = lrc[2].to_numpy()
        if (
            (layer < 1).any()
            or (layer > M.N_L).any()
            or (row < 1).any()
            or (row > M.N_R).any()
            or (column < 1).any()
            or (column > M.N_C).any()
        ):
            raise ValueError(f'{Pa_Bin} contains SFR observation cells outside the model grid.')
        cell_indices = (layer - 1) * M.N_R * M.N_C + (row - 1) * M.N_C + column - 1

        row_size = (n_obs + 1) * value_dtype.itemsize
        payload_size = Pa_Bin.stat().st_size - data_offset
        if payload_size < 0:
            raise ValueError(f'{Pa_Bin} has an incomplete binary observation payload.')
        remainder = payload_size % row_size
        if remainder and not allow_partial:
            raise ValueError(f'{Pa_Bin} has an incomplete binary observation payload.')
        if remainder:
            incomplete_records.append(Pa_Bin.name)
        n_time = payload_size // row_size
        if n_time == 0:
            raise ValueError(f'{Pa_Bin} contains no complete binary observation records.')
        record_counts[Pa_Bin.name] = n_time

        data = np.memmap(
            Pa_Bin,
            dtype=value_dtype,
            mode='r',
            offset=data_offset,
            shape=(n_time, n_obs + 1),
        )
        Par_time = np.asarray(data[:, 0]).copy()
        if time_values is None:
            time_values = Par_time
        else:
            shared_count = min(len(time_values), len(Par_time))
            differing_times = np.flatnonzero(time_values[:shared_count] != Par_time[:shared_count])
            if differing_times.size:
                row = int(differing_times[0])
                raise ValueError(
                    f'Time coordinates differ between SFR binary file {Pa_Bin} and other parameters '
                    f'at record {row}: {Par_time[row]} != {time_values[row]}.'
                )
            if not allow_partial and len(time_values) != len(Par_time):
                raise ValueError(
                    f'Time coordinates differ between SFR binary file {Pa_Bin} and other parameters '
                    f'(record counts {len(time_values)} and {len(Par_time)}).'
                )

        Par = Pa_Bin.name[: -len(suffix)].lower()
        data_vars[f'{Par}_sfr'] = (
            ('time', 'layer', 'y', 'x'),
            dsa.stack(
                [
                    dsa.from_delayed(
                        delayed(_read_SFR_Bin_timestep)(
                            str(Pa_Bin), i, n_time, n_obs, value_dtype, data_offset, cell_indices, shape
                        ),
                        shape=shape,
                        dtype=np.float64,
                    )
                    for i in range(n_time)
                ]
            ),
        )

    common_count = min(record_counts.values())
    unequal_counts = len(set(record_counts.values())) > 1
    if allow_partial and (unequal_counts or incomplete_records):
        details = ', '.join(f'{name}: {count}' for name, count in record_counts.items())
        if incomplete_records:
            details += f'; ignoring incomplete trailing record bytes in {", ".join(incomplete_records)}'
        warnings.warn(
            f'SFR binary files are being read as a partial snapshot with {common_count} shared records '
            f'({details}).',
            RuntimeWarning,
            stacklevel=2,
        )
    for variable, (dims, values) in data_vars.items():
        data_vars[variable] = (dims, values[:common_count])
    time_values = time_values[:common_count]

    time = M.SP_1st_DT + pd.to_timedelta(time_values - 1, unit='D')
    return xra.Dataset(
        data_vars,
        coords={
            'time': time,
            'layer': np.arange(1, M.N_L + 1),
            'y': M.Ys,
            'x': M.Xs,
        },
        attrs={
            'source': '; '.join(str(Pa_Bin) for Pa_Bin in Pa_Bins),
            'aggregation': 'sum per model cell from SFR continuous binary observations',
        },
    ).rio.write_crs('EPSG:28992')


def _SFR_DS_Par_to_TIF(MdlN, DS, Par, source):
    """Write selected SFR dataset variables as seasonal and full-period GeoTIFFs.

    ``Par`` may be ``'all'``, one variable name, or an iterable of variable
    names. ``source`` identifies the input format in progress messages.
    """
    M = Mdl_N(MdlN)
    if isinstance(Par, str):
        if Par.lower() == 'all':
            l_Par = list(DS.data_vars)
        else:
            if Par not in DS.data_vars:
                sprint('🔴', print_time=True)
                raise ValueError(f"'{Par}' not in DS data vars: {list(DS.data_vars)}. Cannot proceed.")
            l_Par = [Par]
    else:
        l_Par = list(Par)
        for Par in l_Par:
            if Par not in DS.data_vars:
                sprint('🔴', print_time=True)
                raise ValueError(f"'{Par}' (in {l_Par}) not in DS data vars: {list(DS.data_vars)}. Cannot proceed.")

    summer = (3 < DS.time.dt.month) & (DS.time.dt.month < 10)
    winter = ~summer
    sprint('🟢', print_time=True, verbose_in=True)

    sprint(f'--- Exporting SFR {source} parameters to TIFs ... ', set_time2=True)
    for V in DS.data_vars:
        if (
            DS[V].isel(time=0, layer=0).min().values != DS[V].isel(time=0, layer=0).max().values
        ) and V in l_Par:  # Assumes As with no meaningful values are constant across time and layer (min==0.0==max)
            sprint(f'  - Exporting {V: >20} to TIF ... ', end='', set_time=True)
            Par = V.split('_')[0]
            Pa_Out = M.Pa.PoP_Out_MdlN / f'SFR/{Par}'
            Pa_Out.mkdir(parents=True, exist_ok=True)

            DS[V].sel(time=summer).mean(dim=['time', 'layer']).rio.to_raster(Pa_Out / f'{Par}_summer_AVG_{MdlN}.tif')
            DS[V].sel(time=winter).mean(dim=['time', 'layer']).rio.to_raster(Pa_Out / f'{Par}_winter_AVG_{MdlN}.tif')
            DS[V].mean(dim=['time', 'layer']).rio.to_raster(Pa_Out / f'{Par}_AVG_{MdlN}.tif')

            # 666 quantiles can be added

            sprint('🟢', print_time=True)

    sprint('--- 🟢🟢🟢', print_time2=True)
    sprint(Sep)


def SFR_CBC_Par_to_TIF(MdlN, Par='all'):
    """Export selected SFR parameters from a CBC file to GeoTIFF averages.

    ``Par`` may be ``'all'``, one dataset variable name, or an iterable of
    variable names.
    """
    sprint(Sep)
    sprint('----- Exporting SFR CBC parameters to TIFs -----', style=green)
    sprint(f'--- Reading {MdlN} CBC DS ... ', end='', set_time=True, verbose_out=False)
    DS = SFR_CBC_to_DS(MdlN)
    _SFR_DS_Par_to_TIF(MdlN, DS, Par, 'CBC')


def SFR_Bin_Par_to_TIF(
    MdlN,
    Par='all',
    start_year: str = 'from_INI',
    end_year: str = 'from_INI',
    allow_partial: bool = True,
):
    """Export selected SFR parameters from binary observation files to GeoTIFFs.

    ``Par`` may be ``'all'``, one dataset variable name, or an iterable of
    variable names. ``start_year`` and ``end_year`` are inclusive; ``from_INI``
    uses the corresponding simulation year from the model INI file. By default,
    a running simulation is supported by using only complete records shared by
    all binary files.
    ``allow_partial=False`` requires complete files with matching time axes.
    """
    sprint(Sep)
    sprint('----- Exporting SFR binary parameters to TIFs -----', style=green)
    sprint(f'--- Reading {MdlN} SFR binary DS ... ', end='', set_time=True, verbose_out=False)
    M = Mdl_N(MdlN)
    start_year = M.SP_1st_DT.year if start_year == 'from_INI' else int(start_year)
    end_year = M.SP_last_DT.year if end_year == 'from_INI' else int(end_year)
    DS = SFR_Bin_to_DS(MdlN, allow_partial=allow_partial)
    DS = DS.sel(time=slice(f'{start_year}-01-01', f'{end_year}-12-31'))
    if DS.sizes['time'] == 0:
        raise ValueError(f'No SFR binary observations found from {start_year} through {end_year}.')
    _SFR_DS_Par_to_TIF(MdlN, DS, Par, 'binary')
