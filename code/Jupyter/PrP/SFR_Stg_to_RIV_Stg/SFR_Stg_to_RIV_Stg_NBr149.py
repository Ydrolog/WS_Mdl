# %% Imports
import imod

# from WS_Mdl.imod.pop.sfr import SFR_Bin_to_DS
import rioxarray as rxr
from WS_Mdl.core import *

# %% Prep
MdlN = 'NBr149'
MdlN_B = 'NBr146'
M = Mdl_N(MdlN)
MB = Mdl_N(MdlN_B)  # B just for stages.

# %% Load DS
DS = rxr.open_rasterio(MB.Pa.PoP_Out_MdlN / f'SFR/stage/stage_winter_AVG_{MdlN_B}.TIF', masked=True).squeeze()

# %% Save SFR+RIV stage .IDFs
# We need to do this cause the SFR only has values inside the catchment.
# ## Load RIV
import xarray as xra
from WS_Mdl.xr.spatial import clip_Mdl_area

RIV_Stg = clip_Mdl_area(imod.idf.open(M.Pa.In / r'RIV\RIV_Stg_Detailwatergangen_NBr1.IDF'), M.MdlN)

# %% Align Coordinates, Join, Save
RIV_Stg, SFR_Stg = xra.align(RIV_Stg, DS, join='outer')

imod.idf.save(
    M.Pa.In / f'RIV/{MdlN}/RIV_Stg_Detail_{M.MdlN}.IDF',
    xra.where(SFR_Stg.notnull(), SFR_Stg, RIV_Stg),
)
