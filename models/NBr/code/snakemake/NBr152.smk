## --- Imports ---
from WS_Mdl.core.mdl import Mdl_N
from WS_Mdl.core.log import Up_log
from WS_Mdl.io.sim import get_elapsed_time_str

from snakemake.io import temp
from datetime import datetime as DT
from pathlib import Path
import subprocess as sp
import os
import shutil as sh
import sys
sys.stdout.reconfigure(encoding='utf-8', line_buffering=True, write_through=True)    # Set stdout encoding to UTF-8
sys.stderr.reconfigure(encoding='utf-8', line_buffering=True, write_through=True)    # Set stderr encoding to UTF-8
os.environ["PYTHONUNBUFFERED"] = "1"        # Set Python to unbuffered mode (output is written immediately)

# --- Variables ---

## Options
MdlN            =   'NBr152'
MdlN_B_PoP      =   'NBr151'
MdlN_SFR_GPkg   =   'NBr165'
MdlN_MM_B       =   'NBr151'

## Paths
M                   =   Mdl_N(MdlN)
workdir:                M.Pa.Mdl
M.Pa.coupler_Exe    =   (M.Pa.MdlN / M.INI.COUPLER).resolve()
M.Pa.MF6_DLL        =   M.Pa.coupler_Exe.parent / './modflow6/libmf6.dll'
M.Pa.MSW_DLL        =   M.Pa.coupler_Exe.parent / './metaswap/MetaSWAP.dll'

# MF6 Options
M.Sim.Bin_Ins       =   False
M.Sim.save_head     =   None # We use OBS instead, which reduces Out size significantly.
M.Sim.save_budget	= 	['2002-01-01', '2005-01-01']

# SFR Options
Pa_SFR_GPkg             =   M.Pa.In / f'SFR/{MdlN_SFR_GPkg}/WBD_detail_SW_NW_cleaned_{MdlN_SFR_GPkg}.gpkg'
Pa_SW_Cond_A            =   M.Pa.WS / r"models\NBr\In\RIV\RIV_Cond_DETAILWATERGANGEN_NBr1.IDF"
Pa_SW_Cond_B            =   M.Pa.WS / r"models\NBr\In\RIV\RIV_Cond_DRN_NBr1.IDF"
Pa_SFR_OBS_In           =   M.Pa.In / 'OBS/SFR/NBr73/NBr73_SFR_OBS_Pnt.csv'
SFR_connect_Pkgs        =   ('DRN', 'RIV')
Pa_Shp_catchment        =   M.Pa.PoP / r'common\Pgn\Chaamse_beek\catchment_chaamsebeek_ulvenhout.shp'
SFR_OBS_all             =   ['sfr', 'downstream-flow', 'inflow', 'stage', 'from-mvr']
SFR_options             =   [f'OBS6 FILEIN {M.Pa.Sim_In / (MdlN + ".SFR6.obs")}', 
                             f'BUDGET FILEOUT Out/{MdlN}.SFR6.cbc', # 666 Remove this if it doesn't contain any useful info
                             # 'AUXILIARY line_id',
                             # f'STAGE FILEOUT SFR_Stg_{MdlN}.bin', # unnecessary because we have OBS for all reaches
                             f'PACKAGE_CONVERGENCE FILEOUT Out/SFR_convergence_{MdlN}.CSV',
                             'SAVE_FLOWS',
                             'STORAGE']
SFR_one_reach_per_cell: bool = True
# Pa_SFR_Stg_Init = M.Pa.In / f'SFR/Stg_Init/{MdlN}/Stg_Init_{MdlN}.csv'

# OBS Options
MdlN_HD_OBS             =   'NBr107'
Pa_HD_OBS_Src           =   M.Pa.In / f'OBS/HD/{MdlN_HD_OBS}/HD_{MdlN_HD_OBS}.OBS'
Pa_HD_OBS_Dst           =   M.Pa.Sim_In / f'HD_{MdlN}.OBS'

# SFR PoP
l_SFR_Par_to_Rst        =   ['k', 'rwid', 'rgrd', 'rtp', 'rbth', 'rhk', 'man', 'ncon', 'cond']
Pa_p_SFR_In             =   M.Pa.PoP / f'In/SFR/{MdlN}/SFR_{MdlN}.gpkg' # Last file produced by that rule -> shows rule finshed 
MdlN_RIV_Vs             =   'NBr145'
Pa_RIV_Stg_Vs_winter    =   Path(r'G:/models/NBr/In/RIV/NBr49/RIV_Stg_main_winter_NBr49.IDF')
Pa_RIV_Stg_Vs_summer    =   Path(r'G:/models/NBr/In/RIV/NBr49/RIV_Stg_main_summer_NBr49.IDF')

l_Diff_PoP_Par          =   ['SFR/stage', 'SFR/from-mvr', 'SFR/downstream-flow', 'SFR/sfr', 'GW_HD_AVGs/L1']

Pa_MSW_area_fix         =   r"g:\code\Jupyter\PoP\compare_Ins\area_svat_NBr61.inp"

## Temp files - for completion validation. To re-run a rule, delete the coresponding temp file.
Pa_temp                 =   M.Pa.Smk.parent / 'temp'
log_Init                =   Pa_temp / f"Log_init_{MdlN}"
log_RIV_OBS             =   Pa_temp / f"Log_RIV_OBS_{MdlN}"
log_DRN_OBS             =   Pa_temp / f"Log_DRN_OBS_{MdlN}"
log_fix_MSW_area        =   Pa_temp / f"Log_fix_MSW_area_{MdlN}"
log_no_LST_Out          =   Pa_temp / f"log_no_LST_Out_{MdlN}"
log_add_SFR_OBS         =   Pa_temp / f"Log_add_SFR_OBS_all_reaches_{MdlN}"
log_Sim                 =   Pa_temp / f"Log_Sim_{MdlN}"
log_PRJ_to_TIF          =   Pa_temp / f"Log_PRJ_to_TIF_{MdlN}"
log_SFR_Bin             =   Pa_temp / f"Log_SFR_Bin_{MdlN}"
log_SFR_Stg             =   Pa_temp / f"Log_SFR_Stg_{MdlN}"
log_HD_AVGs             =   Pa_temp / f"Log_HD_AVGs_{MdlN}"
log_GXG                 =   Pa_temp / f"Log_GXG_{MdlN}"
log_HD_Pctls            =   Pa_temp / f"Log_HD_Pctls_{MdlN}"
log_Outlet_TS           =   Pa_temp / f"Log_Outlet_TS_{MdlN}"
log_Diff                =   Pa_temp / f"Log_Diff_PoP_Par_{MdlN}"
log_WB                  =   Pa_temp / f"Log_WB_{MdlN}"
log_upload              =   Pa_temp / f"Log_upload_{MdlN}"

# --- Rules ---

onerror:
    Up_log(
        MdlN,
        {
            "Sim end DT": DT.now().strftime("%Y-%m-%d %H:%M:%S"),
            "End Status": "Failed",
        },
    )

rule all: # Final rule
    input:
        log_upload

## -- PrP --
rule log_Init: # Sets status to running, and writes other Sim info. Has to complete before anything else.
    output:
        touch(log_Init)
    run:
        import socket
        device = socket.gethostname()
        Up_log(MdlN, {  'End Status'        :   'Running',
                        'PrP start DT'      :   DT.now().strftime("%Y-%m-%d %H:%M:%S"),
                        'Sim device name'   :   device,
                        'Sim Dir'           :   M.Pa.MdlN,
                        '1st SP date'       :   DT.strptime(M.INI.SDATE, "%Y%m%d").strftime("%Y-%m-%d"),
                        'last SP date'      :   DT.strptime(M.INI.EDATE, "%Y%m%d").strftime("%Y-%m-%d")})

rule Mdl_Prep: # Prepares Sim Ins (from Ins) via BAT file.
    input:
        log_Init,
        BAT = M.Pa.BAT,
        INI = M.Pa.INI,
        PRJ = M.Pa.PRJ
    output:
        M.Pa.NAM_Sim
    run:
        from imod.mf6.ims import SolutionPresetComplex
        M.IMS_settings = SolutionPresetComplex(['imported_model']) # Set the IMS settings to a preset.
        from WS_Mdl.imod.sfr.prsimp import SFR_settings
        from WS_Mdl.imod.prep import Sim
        SFR_Cfg = SFR_settings( Pa_Cond_A           = Pa_SW_Cond_A,
                                Pa_Cond_B           = Pa_SW_Cond_B,
                                Pa_Gpkg             = Pa_SFR_GPkg,
                                Pa_OBS_In           = Pa_SFR_OBS_In,
                                connect_Pkgs        = SFR_connect_Pkgs,
                                Pa_Shp_connect_Pkgs = Pa_Shp_catchment,
                                OBS_all             = [],
                                options             = SFR_options,
                                one_reach_per_cell  = SFR_one_reach_per_cell,
                                # Stg_Init            = Pa_SFR_Stg_Init
                                )
        Sim(M, SFR=SFR_Cfg)

## -- PrSimP --
rule add_RIV_OBS:
    input:
        M.Pa.NAM_Sim,
    output:
        log_RIV_OBS
    run:
        from WS_Mdl.imod.mf6.obs import add_within_polygon
        add_within_polygon(Pa_Shp =  r'G:\models\NBr\PoP\common\Pgn\Chaamse_beek\catchment_chaamsebeek_ulvenhout.shp',
            MdlN = MdlN,
            Pkg = 'RIV',
            Opt = """BEGIN OPTIONS\n  DIGITS 4\n  PRINT_INPUT\nEND OPTIONS\n\n""")
        Path(output[0]).touch() # Create the file to mark the rule as done.

rule add_DRN_OBS:
    input:
        M.Pa.NAM_Sim
    output:
        log_DRN_OBS
    run:
        from WS_Mdl.imod.mf6.obs import add_within_polygon
        add_within_polygon(Pa_Shp = r'G:\models\NBr\PoP\common\Pgn\Chaamse_beek\catchment_chaamsebeek_ulvenhout.shp',
            MdlN = MdlN,
            Pkg = 'DRN',
            Opt = """BEGIN OPTIONS\n DIGITS 4\n  PRINT_INPUT\nEND OPTIONS\n\n""")
        Path(output[0]).touch() # Create the file to mark the rule as done.

rule add_HD_OBS_copy: # Copying so I can manually make a file that contains OBS for both OBS Pnts and whole layers.
    input:
        M.Pa.NAM_Sim
    output:
        Pa_HD_OBS_Dst
    run:
        from WS_Mdl.imod.mf6.nam import add_Pkg
        sh.copy2(Pa_HD_OBS_Src, Pa_HD_OBS_Dst) # Copy the file to create a new one with the same content.
        add_Pkg(MdlN, fr'  OBS6 .\imported_model\HD_{MdlN}.OBS HD_OBS')  # Add to NAM

rule add_SFR_OBS_all_reaches: # Add OBS for all reaches to the NAM file. This should evntually be moved inside Sim
    input:
        M.Pa.NAM_Sim
    output:
        touch(log_add_SFR_OBS)
    run:
        from WS_Mdl.imod.sfr.info import SFR_PkgD_to_DF
        import pandas as pd
        DF_SFR_PkgD = SFR_PkgD_to_DF(MdlN) # Load PkgD DF 

        for Par in SFR_OBS_all:
            DF_SFR_PkgD_w = pd.DataFrame({  'obsname': DF_SFR_PkgD.apply(lambda x: f"L{int(x['k'])}_R{int(x['i'])}_C{int(x['j'])}", axis=1),
                                            'obstype': Par, 
                                            'rno': DF_SFR_PkgD['rno']}) # Prepare for writing to OBS file's CONTINUOUTS FILOUT BLOCK

            with open(list(M.Pa.Sim_In.glob('*sfr*obs'))[0], 'a') as f: # Append to the OBS file (assumes 1)
                f.write(f"\nBEGIN CONTINUOUS FILEOUT ./Out/{Par}_{MdlN}.SFR6.bin BINARY")
                f.write('\n# --- Added by Snakemake ---\n')
                f.write(DF_SFR_PkgD_w.ws.to_MF_block())
                f.write('END CONTINUOUS\n')

rule fix_MSW_area:
    input:
        M.Pa.NAM_Sim
    output:
        touch(log_fix_MSW_area)
    run:
        sh.copy2(Pa_MSW_area_fix, M.Pa.MSW / "area_svat.inp")

rule no_LST_Out:
    input:
        M.Pa.NAM_Sim
    output:
        touch(log_no_LST_Out)
    run:
        with open(next(M.Pa.Sim_In.glob('*.oc')), 'r') as f1:
            OC = f1.read()
            OC1 = OC.lower().split('end options')[0] + 'end options'
            OC2 = OC.lower().split('end options')[1]
            f1.close()
        with open(next(M.Pa.Sim_In.glob('*.oc')), 'w') as f2:
            f2.write(OC1)
            f2.write('\nBEGIN PERIOD 1\nEND PERIOD\n')
            f2.write(OC2)
            f2.close()

## -- Sim ---
rule Sim: # Runs the simulation via BAT file.
    input:
        log_RIV_OBS,
        log_DRN_OBS,
        Pa_HD_OBS_Dst,
        log_fix_MSW_area,
        log_add_SFR_OBS,
        log_no_LST_Out
    output:
        touch(log_Sim)
    run:
        os.chdir(M.Pa.MdlN) # Change directory to the model folder.
        DT_Sim_Start = DT.now()
        Up_log(MdlN, {  'Sim start DT'  :   DT_Sim_Start.strftime("%Y-%m-%d %H:%M:%S")})
        M.Pa.Sim_Out.mkdir(parents=True, exist_ok=True) # Create Out folder
        sp.run([M.Pa.coupler_Exe, M.Pa.TOML], shell=True, check=True)
        Up_log(MdlN, {  'Sim end DT'    :   DT.now().strftime("%Y-%m-%d %H:%M:%S"),
                        'Sim Dur'       :   get_elapsed_time_str(DT_Sim_Start),
                        'End Status'    :   'Completed'})

# -- PoP ---
rule PRJ_to_TIF:
    input:
        log_Sim
    output:
        touch(log_PRJ_to_TIF)
    run:
        from WS_Mdl.imod.prj import to_TIF as PRJ_to_TIF
        PRJ_to_TIF(MdlN) # Convert PRJ to TIFs
        Up_log(MdlN, {  'PRJ_to_TIF':   1})

rule p_SFR_In:
    input:
        log_Sim
    output:
        Pa_p_SFR_In
    run:
        from WS_Mdl.imod.sfr.export import Par_to_Rst, SFR_to_GPkg
        Par_to_Rst(MdlN, l_SFR_Par_to_Rst)
        SFR_to_GPkg(MdlN)

rule p_SFR_Bin:
    input:
        Pa_p_SFR_In
    output:
        touch(log_SFR_Bin)
    run:
        from WS_Mdl.imod.pop.sfr import SFR_Bin_Par_to_TIF
        SFR_Bin_Par_to_TIF(MdlN)

rule p_SFR_Stg:
    input:
        Pa_p_SFR_In
    output:
        touch(log_SFR_Stg)
    run:
        # calcyulate Stg_AVGs & depth AVGs
        from WS_Mdl.imod.pop.sfr import c_Stg_AVGs
        c_Stg_AVGs(MdlN)

        # calculate Diff Vs RIV
        import imod
        from WS_Mdl.xr.spatial import clip_Mdl_area

        ## Load RIV
        RIV_summer = clip_Mdl_area(imod.idf.open(Pa_RIV_Stg_Vs_summer), MdlN)
        RIV_winter = clip_Mdl_area(imod.idf.open(Pa_RIV_Stg_Vs_winter), MdlN)
        RIV_AVG = (RIV_summer + RIV_winter) / 2

        ## Load SFR
        import rioxarray as rxr
        SFR_summer = rxr.open_rasterio(M.Pa.PoP_Out_MdlN / f'SFR/Stg/SFR_Stg_summer_AVG_{MdlN}.tif', masked=True)
        SFR_winter = rxr.open_rasterio(M.Pa.PoP_Out_MdlN / f'SFR/Stg/SFR_Stg_winter_AVG_{MdlN}.tif', masked=True)
        SFR_AVG = rxr.open_rasterio(M.Pa.PoP_Out_MdlN / f'SFR/Stg/SFR_Stg_AVG_{MdlN}.tif', masked=True)

        ## Diff & Save
        Pa_Diff = M.Pa.PoP_Out_MdlN / f'SFR/Stg/Diff'
        Pa_Diff.mkdir(parents=True, exist_ok=True)
        (SFR_summer - RIV_summer).rio.to_raster(Pa_Diff / f'SFR_Stg_summer_AVG_{MdlN}_m_{Pa_RIV_Stg_Vs_summer.stem}.tif')
        (SFR_winter - RIV_winter).rio.to_raster(Pa_Diff / f'SFR_Stg_winter_AVG_{MdlN}_m_{Pa_RIV_Stg_Vs_winter.stem}.tif')
        (SFR_AVG - RIV_AVG).rio.to_raster(Pa_Diff / f'SFR_Stg_AVG_{MdlN}_m_RIV_Stg_AVG_{Pa_RIV_Stg_Vs_winter.stem.split('_')[-1]}.tif')

rule p_HD_AVGs: # Process HD OBS Out Bin data into TIF files with AVG heads. Then Calc Diff to B
    input:
        log_Sim
    output:
        touch(log_HD_AVGs)
    run:
        from WS_Mdl.imod.pop.hd import c_HD_Bin_AVGs
        c_HD_Bin_AVGs(MdlN)
        Up_log(MdlN, {'p_HD_AVGs' :   1})

rule p_HD_OBS_TS:
    input:
        log_Sim
    output:
        touch(M.Pa.PoP_Out_MdlN / f'GW_HD_OBS/metadata.txt')
    run:
        from WS_Mdl.imod.pop.hd import p_HD_OBS_TS
        p_HD_OBS_TS(MdlN, MdlN_B_PoP)
        Up_log(MdlN, {'p_HD_OBS_TS' :   1})

rule GXG:
    input:
        log_Sim
    output:
        touch(log_GXG)
    run:
        GXG_start = max(DT(M.SP_1st_DT.year, 4, 1), M.SP_1st_DT)
        GXG_end = min(DT(M.SP_last_DT.year, 4, 1), M.SP_last_DT)
        if (GXG_end - GXG_start).days > 365:
            from WS_Mdl.imod.pop.hd import c_HD_Bin_GXGs
            c_HD_Bin_GXGs(MdlN) # Calculate GXG and save as TIFs
            Up_log(MdlN, {  'GXG':   1})
        else:
            print('Not enough days to calculate GXG')
rule p_HD_Pctls:
    input:
        log_Sim
    output:
        touch(log_HD_Pctls)
    run:
        from WS_Mdl.imod.pop.hd import c_HD_Bin_Pctls
        c_HD_Bin_Pctls(MdlN)
        Up_log(MdlN, {  'HD_Pctls':   1})

rule Diff_PoP_Par:
    input:
        log_SFR_Stg,
        log_SFR_Bin,
        log_HD_AVGs
    output:
        touch(log_Diff)
    run:
        from WS_Mdl.imod.pop.diff import Diff_PoP_Par
        for P in l_Diff_PoP_Par:
            Diff_PoP_Par(MdlN, MdlN_B_PoP, P)
        Up_log(MdlN, {'Diff_PoP_Par' :   ", ".join(l_Diff_PoP_Par)})

rule Outlet_TS:
    input:
        log_Sim
    output:
        touch(log_Outlet_TS)
    run:
        from WS_Mdl.imod.pop.ts import Agg_outlet_TS
        Agg_outlet_TS(MdlN, Pa_Shp_catchment)
        Up_log(MdlN, {'Agg_outlet_TS' :   1})

rule Up_MM:
    input:
        log_PRJ_to_TIF,
        log_HD_AVGs,
        M.Pa.PoP_Out_MdlN / f'GW_HD_OBS/metadata.txt',
        log_GXG,
        log_HD_Pctls,
        log_Diff,
        log_Outlet_TS
    output:
        M.Pa.MM
    run:
        from WS_Mdl.io.qgis import Up_MM
        Up_MM(MdlN, MdlN_MM_B=MdlN_MM_B)      # Update MM 
        Up_log(MdlN, {  'PoP end DT':   DT.now().strftime("%Y-%m-%d %H:%M:%S"),
                        'End Status':   'PoPed',
                        'Up_MM'     :   1}) # Update log

rule WB:
    input:
        log_Sim
    output:
        touch(log_WB)
    run:
        from WS_Mdl.imod.pop.wb import Diff_to_xlsx
        Diff_to_xlsx(MdlN, MdlN_B_PoP)

rule Upl: # Uploads the PoP Out files to iBridges. This is the final step of the workflow.
    input:
        M.Pa.MM,
        log_WB
    output:
        touch(log_upload)
    run:
        from WS_Mdl.io.ibridges import Upl_Sim_Out
        Upl_Sim_Out(MdlN)