"""Interactive, cell-by-cell version of the NBr165 Mdl_Prep SFR workflow."""

# %% [markdown] 0. Imports
import os
from pathlib import Path

import geopandas as gpd
import imod
import numpy as np
import pandas as pd
import sfrmaker as sfr
import WS_Mdl.core.df  # noqa: F401
from imod.mf6.ims import SolutionPresetComplex
from shapely import box
from WS_Mdl.core.defaults import CRS
from WS_Mdl.core.mdl import Mdl_N
from WS_Mdl.imod.prep import Sim
from WS_Mdl.imod.sfr.prsimp import (
    Pkgs_to_SFR_via_MVR,
    SFR_settings,
    _assign_layers_from_elevations,
    _fill_missing_elevations_from_raster,
    _fill_missing_network_elevations,
)

# %% [markdown] 1. Options and paths
MdlN = "NBr165"
MdlN_SFR_Gpkg = "NBr143"

M = Mdl_N(MdlN)
workdir = M.Pa.Mdl
os.chdir(workdir)
M.Pa.coupler_Exe = (M.Pa.MdlN / M.INI.COUPLER).resolve()
M.Pa.MF6_DLL = M.Pa.coupler_Exe.parent / "modflow6" / "libmf6.dll"
M.Pa.MSW_DLL = M.Pa.coupler_Exe.parent / "metaswap" / "MetaSWAP.dll"

M.Sim.Bin_Ins = False
M.Sim.save_head = None
M.Sim.save_budget = False

Pa_SFR_Gpkg = (
    M.Pa.In / f"SFR/{MdlN_SFR_Gpkg}/WBD_detail_SW_NW_cleaned_{MdlN_SFR_Gpkg}.gpkg"
)
Pa_Cond_A = M.Pa.WS / r"models\NBr\In\RIV\RIV_Cond_DETAILWATERGANGEN_NBr1.IDF"
Pa_Cond_B = M.Pa.WS / r"models\NBr\In\RIV\RIV_Cond_DRN_NBr1.IDF"
Pa_SFR_OBS_In = M.Pa.In / "OBS/SFR/NBr73/NBr73_SFR_OBS_Pnt.csv"
Pa_Shp_connect_Pkgs = (
    M.Pa.PoP / r"common\Pgn\Chaamse_beek\catchment_chaamsebeek_ulvenhout.shp"
)
Pa_Elev_TIF = M.Pa.In / f"SFR/{MdlN}/SFR_rtp_fill_values_{MdlN}.tif"

SFR_connect_Pkgs = ("DRN", "RIV")
SFR_OBS_all = []
SFR_one_reach_per_cell = True
correct_elevations = False
Write_SFR_Package = (
    True  # Set False to inspect the prepared objects without writing SFR/MVR files.
)

SFR_options = [
    f"OBS6 FILEIN {M.Pa.Sim_In / (MdlN + '.SFR6.obs')}",
    f"BUDGET FILEOUT Out/{MdlN}.SFR6.cbc",
    f"PACKAGE_CONVERGENCE FILEOUT Out/SFR_convergence_{MdlN}.CSV",
    "SAVE_FLOWS",
    "STORAGE",
]

SFR = SFR_settings(
    Pa_Gpkg=Pa_SFR_Gpkg,
    Pa_Cond_A=Pa_Cond_A,
    Pa_Cond_B=Pa_Cond_B,
    Pa_OBS_In=Pa_SFR_OBS_In,
    connect_Pkgs=SFR_connect_Pkgs,
    Pa_Shp_connect_Pkgs=Pa_Shp_connect_Pkgs,
    OBS_all=SFR_OBS_all,
    options=SFR_options,
    one_reach_per_cell=SFR_one_reach_per_cell,
    Pa_Elev_TIF=Pa_Elev_TIF,
    correct_elevations=correct_elevations,
)

# %% [markdown] 2. imod preprocessing
# Kept as one call, matching WS_Mdl.imod.prep.Sim's preprocessing stage.
M.IMS_settings = SolutionPresetComplex(["imported_model"])
Sim(M, SFR=False)

# %% [markdown] 3. SFR settings on the model
M.Pa_SFR_OBS_In = Path(SFR.Pa_OBS_In) if SFR.Pa_OBS_In is not None else None
M.Pa_Cond_A = Path(SFR.Pa_Cond_A)
M.Pa_Cond_B = Path(SFR.Pa_Cond_B) if SFR.Pa_Cond_B is not None else None
M.Pa_SFR_Elev_TIF = Path(SFR.Pa_Elev_TIF) if SFR.Pa_Elev_TIF is not None else None
M.SFR_OBS_all = SFR.OBS_all
M.SFR_options = SFR.options
M.SFR_minimum_reach_length = SFR.minimum_reach_length
M.SFR_one_reach_per_cell = SFR.one_reach_per_cell
M.SFR_consolidate_conductance = SFR.consolidate_conductance
M.SFR_Stg_Init = SFR.Stg_Init

# %% [markdown] 4. Load SFR GeoPackage and inspect source elevations
GDF = gpd.read_file(SFR.Pa_Gpkg)
GDF.head()
GDF[["ID", "Elv_UStr", "Elv_DStr", "DStr_ID"]].describe(include="all")

# %% [markdown] 5. Fill missing GeoPackage line elevations from the TIFF
if SFR.Pa_Elev_TIF is not None:
    GDF_raster_points = [
        geometry.interpolate(0.5, normalized=True) for geometry in GDF.geometry
    ]
    GDF_raster_coords = [(point.x, point.y) for point in GDF_raster_points]
    GDF_raster_elevations = {}
    for elevation_column in ("Elv_UStr", "Elv_DStr"):
        elevations = pd.to_numeric(
            GDF[elevation_column], errors="coerce"
        ).to_numpy(dtype=float)
        elevations, GDF_raster_elevations[elevation_column] = (
            _fill_missing_elevations_from_raster(
                elevations,
                GDF_raster_coords,
                SFR.Pa_Elev_TIF,
                GDF.crs,
            )
        )
        GDF[elevation_column] = _fill_missing_network_elevations(
            elevations,
            GDF["ID"].tolist(),
            GDF["DStr_ID"].tolist(),
        )

NaN_count_UStr = GDF["Elv_UStr"].isna().sum()
NaN_count_DStr = GDF["Elv_DStr"].isna().sum()
if NaN_count_UStr > 0 or NaN_count_DStr > 0:
    raise ValueError(
        f"Found {NaN_count_UStr} missing upstream and {NaN_count_DStr} missing downstream "
        "elevations after optional raster processing."
    )

GDF[["ID", "Elv_UStr", "Elv_DStr", "DStr_ID"]].describe(include="all")

# %% [markdown] 6. Inspect slope counts and set up elevation correction
GDF_Elv = GDF[["ID", "Elv_UStr", "Elv_DStr", "DStr_code", "DStr_ID"]].copy()
GDF_Elv["Diff"] = GDF_Elv["Elv_UStr"] - GDF_Elv["Elv_DStr"]

N_UStr_LT_DStr = int((GDF_Elv["Diff"] < 0).sum())
N_UStr_Eq_DStr = int((GDF_Elv["Diff"] == 0).sum())
N_UStr_GT_DStr = int((GDF_Elv["Diff"] > 0).sum())
print(
    f"Elv_UStr < Elv_DStr: {N_UStr_LT_DStr:,}\n"
    f"Elv_UStr = Elv_DStr: {N_UStr_Eq_DStr:,}\n"
    f"Elv_UStr > Elv_DStr: {N_UStr_GT_DStr:,}\n"
    f"Total segments: {len(GDF_Elv):,}"
)

GDF_Elv = GDF_Elv.merge(
    GDF[["ID", "Elv_UStr", "Elv_DStr"]],
    left_on="DStr_ID",
    right_on="ID",
    suffixes=("", "_DStrSeg"),
    how="left",
)
GDF_Elv[["A", "B"]] = GDF_Elv[["Elv_DStr_DStrSeg", "Elv_UStr_DStrSeg"]].copy()
GDF_Elv[["C", "D"]] = GDF_Elv[["Elv_DStr", "Elv_UStr"]].copy()


def adjust_elevations(row):
    """Apply the same downstream-slope correction used by create_SFR_lines."""
    if row["C"] <= row["D"]:
        return row["B"], row["C"]
    if pd.isna(row["B"]):
        return pd.NA, row["D"]
    if row["B"] <= row["D"]:
        return row["B"], row["D"]
    return row["D"], row["D"]


if SFR.correct_elevations:
    GDF_Elv[["B_", "C_"]] = GDF_Elv.apply(
        adjust_elevations, axis=1, result_type="expand"
    )
else:
    GDF_Elv[["B_", "C_"]] = GDF_Elv[["B", "C"]]

GDF_Elv[["ID", "DStr_ID", "A", "B", "B_", "C", "C_", "D"]].head(20)

# %% [markdown] 7. Build the inspectable SFRmaker lines object
GDF = GDF.merge(GDF_Elv[["ID", "C_", "D"]], on="ID", how="left")
GDF["width2"] = GDF["width"].copy()

lines = sfr.Lines.from_dataframe(
    df=GDF.copy(),
    id_column="ID",
    routing_column="DStr_ID",
    width1_column="width",
    width2_column="width2",
    dn_elevation_column="C_",
    up_elevation_column="D",
    name_column="CODE",
    width_units="m",
    height_units="m",
    crs=GDF.crs,
)

bad_ids = [line_id for line_id, path in lines.paths.items() if int(path[-1]) != 0]
lines.df = lines.df[~lines.df["id"].isin(bad_ids)].copy()
M.lines = lines
M.lines.df.head()

# %% [markdown] 8. Build the MF6 grid and TOP/BOT arrays
DS = M.Sim_MF6["imported_model"]["dis"].dataset
model_crs = DS.rio.crs if DS.rio.crs is not None else CRS
N_L, N_R, N_C = DS.dims["layer"], DS.dims["y"], DS.dims["x"]
dx, dy = abs(float(DS.coords["dx"].values)), abs(float(DS.coords["dy"].values))
Xs, Ys = DS.coords["x"].values, DS.coords["y"].values
X_Ogn, Y_Ogn = Xs[0] - dx / 2, Ys[0] + dy / 2

TOPs = np.zeros((N_L, N_R, N_C))
TOPs[0] = DS["top"].values
TOPs[1:] = DS["bottom"].sel(layer=range(1, N_L))
BOTs = DS["bottom"].values

k, i, j = np.meshgrid(range(N_L), range(N_R), range(N_C), indexing="ij")
GDF_grid = gpd.GeoDataFrame(
    {
        "k": k.ravel(),
        "i": i.ravel(),
        "j": j.ravel(),
        "node": range(N_L * N_R * N_C),
        "isfr": 1,
        "top": TOPs.ravel(),
        "bottom": BOTs.ravel(),
    }
)

layer_0_mask = GDF_grid["k"].eq(0)
grid_rows = GDF_grid.loc[layer_0_mask, "i"].to_numpy()
grid_cols = GDF_grid.loc[layer_0_mask, "j"].to_numpy()
xmin = X_Ogn + grid_cols * dx
xmax = X_Ogn + (grid_cols + 1) * dx
ymin = Y_Ogn - (grid_rows + 1) * dy
ymax = Y_Ogn - grid_rows * dy
layer_0_geometries = [
    box(x0, y0, x1, y1) for x0, y0, x1, y1 in zip(xmin, ymin, xmax, ymax)
]
for layer in GDF_grid["k"].unique():
    GDF_grid.loc[GDF_grid["k"] == layer, "geometry"] = layer_0_geometries
GDF_grid = GDF_grid.set_geometry("geometry", crs=model_crs)

if SFR.Pa_Elev_TIF is not None:
    SFR_deepest_L = N_L
else:
    for layer in range(BOTs.shape[0]):
        if BOTs[layer].min() > M.lines.df["elevdn"].min():
            SFR_deepest_L = layer + 1

SFR_grid = sfr.StructuredGrid(
    GDF_grid.loc[GDF_grid["k"] <= SFR_deepest_L - 1],
    crs=model_crs,
)
SFR_grid_L1 = sfr.StructuredGrid(GDF_grid.loc[GDF_grid["k"] == 0], crs=model_crs)
SFR_grid
SFR_grid_L1

# %% [markdown] 9. Generate reaches and inspect the raw SFRdata
M.lines._routing = None
M.lines._paths = None
M.lines._current_df_routing = None

SFR_data = M.lines.to_sfr(
    grid=SFR_grid_L1,
    one_reach_per_cell=M.SFR_one_reach_per_cell,
    minimum_reach_length=M.SFR_minimum_reach_length,
    consolidate_conductance=M.SFR_consolidate_conductance,
)
DF_reach = SFR_data.reach_data.copy()
DF_reach[["k", "i", "j"]] = DF_reach[["k", "i", "j"]] + 1
DF_reach.head()
DF_reach.describe(include="all")

# %% [markdown] 10. Preserve reach elevations, fill gaps from TIFF, then assign layers
# Rebuild from SFR_data so this section can be rerun without decrementing i/j again.
DF_reach = SFR_data.reach_data.copy()
DF_reach[["k", "i", "j"]] = DF_reach[["k", "i", "j"]] + 1
DF_reach["strthick"] = 0.1
DF_reach["strhc1"] = 0.1
DF_reach[["k", "i", "j"]] = DF_reach[["k", "i", "j"]] - 1

if SFR.Pa_Elev_TIF is not None:
    reach_raster_coords = [
        (float(Xs[int(col)]), float(Ys[int(row)]))
        for row, col in zip(DF_reach["i"], DF_reach["j"])
    ]
    reach_gpkg_elevations = pd.to_numeric(
        DF_reach["strtop"], errors="coerce"
    ).to_numpy(dtype=float)
    reach_elevations, reach_tif_elevations = _fill_missing_elevations_from_raster(
        reach_gpkg_elevations,
        reach_raster_coords,
        SFR.Pa_Elev_TIF,
        model_crs,
    )
    missing_raster_positions = np.flatnonzero(~np.isfinite(reach_elevations))
    if len(missing_raster_positions):
        available_elevation_by_rno = pd.Series(reach_elevations, index=DF_reach["rno"])
        upstream_samples_by_rno = {}
        for upstream_rno, downstream_rno, elevation in zip(
            DF_reach["rno"],
            DF_reach["outreach"],
            reach_elevations,
        ):
            if pd.notna(downstream_rno) and np.isfinite(elevation):
                upstream_samples_by_rno.setdefault(downstream_rno, []).append(
                    (upstream_rno, float(elevation))
                )

        missing_reach_samples = DF_reach.iloc[missing_raster_positions][
            ["rno", "outreach", "i", "j"]
        ].copy()
        missing_reach_samples.insert(0, "reach_index", missing_raster_positions)
        missing_reach_samples["x"] = [
            reach_raster_coords[position][0] for position in missing_raster_positions
        ]
        missing_reach_samples["y"] = [
            reach_raster_coords[position][1] for position in missing_raster_positions
        ]
        missing_reach_samples["z_gpkg"] = reach_gpkg_elevations[
            missing_raster_positions
        ]
        missing_reach_samples["z_tif"] = reach_tif_elevations[
            missing_raster_positions
        ]
        missing_reach_samples["downstream_available_elevation"] = missing_reach_samples[
            "outreach"
        ].map(available_elevation_by_rno)
        missing_reach_samples["upstream_available_elevations"] = [
            upstream_samples_by_rno.get(rno, []) for rno in missing_reach_samples["rno"]
        ]
        print(
            f"{len(missing_raster_positions):,} reaches have no GeoPackage elevation "
            "and no TIFF value. Inspect missing_reach_samples for neighboring values."
        )
        print(missing_reach_samples.head(20).to_string(index=False))
    else:
        missing_reach_samples = pd.DataFrame()

    reach_elevations = _fill_missing_network_elevations(
        reach_elevations,
        DF_reach["rno"].tolist(),
        DF_reach["outreach"].tolist(),
    )
    reach_elevation_sources = np.where(
        np.isfinite(reach_gpkg_elevations),
        "GeoPackage",
        np.where(np.isfinite(reach_tif_elevations), "TIFF", "Network"),
    )
    reach_layers = _assign_layers_from_elevations(
        reach_elevations,
        DF_reach["i"].to_numpy(dtype=int),
        DF_reach["j"].to_numpy(dtype=int),
        TOPs,
        BOTs,
        DF_reach["strthick"].to_numpy(dtype=float),
    )
    DF_reach["strtop"] = reach_elevations
    reach_rows = DF_reach["i"].to_numpy(dtype=int)
    reach_cols = DF_reach["j"].to_numpy(dtype=int)
    reach_tops_by_layer = TOPs[:, reach_rows, reach_cols].T
    reach_bottoms_by_layer = BOTs[:, reach_rows, reach_cols].T
    reach_positive_thickness = (
        np.isfinite(reach_tops_by_layer)
        & np.isfinite(reach_bottoms_by_layer)
        & (reach_tops_by_layer > reach_bottoms_by_layer)
    )
    reach_layer_matches = (
        reach_positive_thickness
        & (reach_tops_by_layer >= reach_elevations[:, None])
        & (reach_bottoms_by_layer <= reach_elevations[:, None])
    )
    nominal_layers = np.full(len(DF_reach), -1, dtype=int)
    has_nominal_layer = reach_layer_matches.any(axis=1)
    nominal_layers[has_nominal_layer] = reach_layer_matches[has_nominal_layer].argmax(
        axis=1
    )
    first_positive_layers = reach_positive_thickness.argmax(axis=1)
    first_positive_tops = reach_tops_by_layer[
        np.arange(len(DF_reach)), first_positive_layers
    ]
    reach_layer_check = pd.DataFrame(
        {
            "reach_index": np.arange(len(DF_reach)),
            "rno": DF_reach["rno"].to_numpy(),
            "outreach": DF_reach["outreach"].to_numpy(),
            "i": reach_rows,
            "j": reach_cols,
            "z_gpkg": reach_gpkg_elevations,
            "z_tif": reach_tif_elevations,
            "elevation_source": reach_elevation_sources,
            "strtop": reach_elevations,
            "rbth": DF_reach["strthick"].to_numpy(),
            "bed_bottom": reach_elevations - DF_reach["strthick"].to_numpy(),
            "first_positive_layer": first_positive_layers + 1,
            "first_positive_top": first_positive_tops,
            "nominal_layer": np.where(has_nominal_layer, nominal_layers + 1, np.nan),
            "assigned_layer": reach_layers + 1,
            "assigned_layer_bot": reach_bottoms_by_layer[
                np.arange(len(DF_reach)), reach_layers
            ],
            "above_top": reach_elevations > first_positive_tops,
            "bed_bottom_above_assigned_bot": (
                reach_elevations - DF_reach["strthick"].to_numpy()
                > reach_bottoms_by_layer[np.arange(len(DF_reach)), reach_layers]
            ),
        }
    )
    reach_layer_fallbacks = reach_layer_check.loc[
        (nominal_layers < 0) | (reach_layers > nominal_layers)
    ].copy()
else:
    reach_layer_matches = None
    reach_layer_fallbacks = pd.DataFrame()

# %% [markdown] 10a. Inspect above-top and deeper-layer assignments
if SFR.Pa_Elev_TIF is not None:
    review_positions = reach_layer_fallbacks["reach_index"].to_numpy(dtype=int)
    layer_numbers = np.tile(np.arange(1, N_L + 1), len(review_positions))
    reach_positions = np.repeat(review_positions, N_L)
    assigned_layers = np.repeat(
        reach_layers[review_positions] + 1,
        N_L,
    )
    streambed_bottoms = np.repeat(
        reach_elevations[review_positions]
        - DF_reach["strthick"].to_numpy()[review_positions],
        N_L,
    )
    reach_layer_table = pd.DataFrame(
        {
            "reach_index": reach_positions,
            "rno": DF_reach["rno"].to_numpy()[reach_positions],
            "outreach": DF_reach["outreach"].to_numpy()[reach_positions],
            "i": reach_rows[reach_positions] + 1,
            "j": reach_cols[reach_positions] + 1,
            "z_gpkg": reach_gpkg_elevations[reach_positions],
            "z_tif": reach_tif_elevations[reach_positions],
            "elevation_source": reach_elevation_sources[reach_positions],
            "rtp": reach_elevations[reach_positions],
            "rbth": np.repeat(
                DF_reach["strthick"].to_numpy()[review_positions],
                N_L,
            ),
            "streambed_bottom": streambed_bottoms,
            "layer": layer_numbers,
            "assigned_layer": assigned_layers,
            "top": reach_tops_by_layer[reach_positions, layer_numbers - 1],
            "bottom": reach_bottoms_by_layer[reach_positions, layer_numbers - 1],
            "assigned": layer_numbers == assigned_layers,
            "bed_bottom_above_bot": (
                streambed_bottoms
                > reach_bottoms_by_layer[reach_positions, layer_numbers - 1]
            ),
        }
    )
    reach_layer_table["above_top"] = (
        reach_layer_table["z_tif"] > reach_layer_table["top"]
    )
    reach_layer_table["below_bottom"] = (
        reach_layer_table["z_tif"] < reach_layer_table["bottom"]
    )
else:
    reach_layer_table = pd.DataFrame()

reach_layer_table

# %% [markdown] 10b. Apply assigned model layers
if SFR.Pa_Elev_TIF is None:
    reach_layers, strtops = sfr.utils.assign_layers(
        reach_data=DF_reach,
        botm_array=BOTs,
        pad=0,
    )

DF_reach["k"] = reach_layers
DF_reach[["rno", "outreach", "k", "i", "j", "strtop"]].head(30)
DF_reach[["strtop", "k"]].describe()

# %% [markdown] 11. Calculate and apply RIV conductance
DF_RC = DF_reach[
    [
        "rno",
        "name",
        "k",
        "i",
        "j",
        "iseg",
        "outseg",
        "rchlen",
        "width",
        "strtop",
        "strthick",
        "strhc1",
        "asum",
    ]
].copy()
DF_RC["Cond"] = DF_RC["width"] * DF_RC["rchlen"] * DF_RC["strhc1"] / DF_RC["strthick"]

A = imod.idf.open(M.Pa_Cond_A).sel(x=slice(M.Xmin, M.Xmax), y=slice(M.Ymax, M.Ymin))
B = imod.idf.open(M.Pa_Cond_B).sel(x=slice(M.Xmin, M.Xmax), y=slice(M.Ymax, M.Ymin))
C = B.where(B > 0, A)

DF_RC["RIV_Cond"] = DF_RC["Cond"].copy()
cond_values = C.values[DF_RC["i"].values, DF_RC["j"].values]
valid_cond_mask = ~np.isnan(cond_values)
DF_RC.loc[valid_cond_mask, "RIV_Cond"] = cond_values[valid_cond_mask]
DF_RC["K_RIV"] = (
    DF_RC["RIV_Cond"] * DF_RC["strthick"] / (DF_RC["width"] * DF_RC["rchlen"])
)
DF_RC["Cond_Diff"] = DF_RC["RIV_Cond"] - DF_RC["Cond"]
DF_reach["strhc1"] = DF_RC["K_RIV"]

DF_RC[["rno", "Cond", "RIV_Cond", "K_RIV", "Cond_Diff"]].head()
DF_RC[["Cond", "RIV_Cond", "K_RIV", "Cond_Diff"]].describe()

# %% [markdown] 12. Add observations and run SFR diagnostics
if M.Pa_SFR_OBS_In:
    DF_SFR_OBS = pd.read_csv(M.Pa_SFR_OBS_In)
    for _, row in DF_SFR_OBS.iterrows():
        SFR_data.add_observations(
            pd.DataFrame(row).T,
            x_location_column="x",
            y_location_column="y",
            obstype_column="obstype",
            obsname_column="site_no",
        )

for parameter in M.SFR_OBS_all:
    DF_OBS = pd.DataFrame({"rno": DF_reach["rno"]})
    DF_OBS["name"] = (
        f"{parameter}_L"
        + (DF_reach["k"] + 1).astype(str)
        + "_R"
        + (DF_reach["i"] + 1).astype(str)
        + "_C"
        + (DF_reach["j"] + 1).astype(str)
    )
    DF_OBS["type"] = parameter
    SFR_data.add_observations(
        DF_OBS,
        rno_column="rno",
        obstype_column="type",
        obsname_column="name",
    )

SFR_data.run_diagnostics(
    verbose=True,
    checkfile=str(M.Pa.Sim_In / f"{M.MdlN}.SFR.chk"),
)
SFR_data.reach_data = DF_reach

# %% [markdown] 13. Write SFR package and add it to the NAM file
if Write_SFR_Package:
    print(f"SFR options: {M.SFR_options}")
    SFR_data.write_package(
        str(M.Pa.SFR),
        version="mf6",
        options=M.SFR_options,
        run_diagnostics=False,
    )

    if len(SFR_data.observations) > 0:
        SFR_data.write_mf6_sfr_obsfile(
            sfr_output_filename=M.Pa.Sim_Out / f"{M.MdlN}.SFR6.obs.output.csv"
        )

    if M.SFR_Stg_Init is not None:
        DF_Stg_Init = pd.read_csv(M.SFR_Stg_Init)
        with open(M.Pa.SFR, "a") as sfr_file:
            sfr_file.write("\nBEGIN INITIALSTAGES\n")
            sfr_file.write(DF_Stg_Init.ws.to_MF_block(Max_decimals=3))
            sfr_file.write("END INITIALSTAGES\n")

    from WS_Mdl.imod.mf6.nam import add_Pkg

    add_Pkg(M.MdlN, f"  sfr6 imported_model/{M.Pa.SFR.name} sfr")

# %% [markdown] 14. Optionally connect DRN/RIV packages to SFR with MVR
M.DF_reach = DF_reach
if Write_SFR_Package and SFR.connect_Pkgs:
    Pkgs_to_SFR_via_MVR(
        M,
        Pkgs=SFR.connect_Pkgs,
        Pa_Shp=SFR.Pa_Shp_connect_Pkgs,
    )
