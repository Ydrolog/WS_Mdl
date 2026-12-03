import sys
from dataclasses import dataclass, field
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import WS_Mdl.core.df  # noqa: F401
from WS_Mdl.core.defaults import CRS
from WS_Mdl.core.mdl import Mdl_N
from WS_Mdl.core.style import sprint
from WS_Mdl.imod.mf6.bin import to_DF


@dataclass
class SFR_settings:
    Pa_Gpkg: str | Path  # Main SFR geopackage. # 666 details about required columns need to be written.
    Pa_Cond_A: str | Path  # Primary conductance file for SFR. This is required.
    Pa_Cond_B: str | Path | None = (
        None  # Optional secondary conductance file for SFR. If not specified, only the primary conductance file will be used.
    )
    Pa_OBS_In: str | Path | None = None  # OBS for SFR (CSV file). Example: g:\code\WS_Mdl\Auxi\examples\SFR_OBS_Pnt_CSV
    connect_Pkgs: tuple = ()  # Option to connect DRN to SFR via MVR.
    Pa_Shp_connect_Pkgs: str | Path | None = (
        None  # Shapefile containing the outer boundaries of the DRN package cells to be connected to the nearest SFR cells.
    )
    OBS_all: list = field(
        default_factory=list
    )  # Pars to report for all reaches as OBS. E.g. 'stage', 'downstream-flow'. Search for "Observation type" in MF6 I/O guide for other options.
    options: list[str] = None
    minimum_reach_length: float = 5.0
    one_reach_per_cell: bool = False
    consolidate_conductance: bool = False  # cIf True, the conductance of multiple reaches in the same cell will be consolidated into a single reach.
    Pa_Elev_TIF: str | Path | None = None  # Optional raster used for final reach elevations and layer selection.
    correct_elevations: bool = True  # Correct reaches whose upstream elevation is below their downstream elevation.
    Stg_Init: Path | None = (
        None  # Optional CSV file containing initial stage values for SFR. If not specified, the initial stage are set to the top of the streambed by MF6 by default.
    )


def _sample_elevation_raster(Pa_TIF: str | Path, coords: list[tuple[float, float]], source_crs) -> np.ndarray:
    """Sample band 1 of an elevation raster at coordinates in ``source_crs``.

    Coordinates are transformed to the raster CRS when needed. NoData and
    non-finite samples are returned as ``NaN`` for later network filling.
    """
    import rasterio
    from rasterio.warp import transform

    if not coords:
        return np.array([], dtype=float)

    with rasterio.open(Pa_TIF) as raster:
        if raster.crs is None:
            raise ValueError(f'Elevation raster has no CRS: {Pa_TIF}')
        if source_crs is None:
            raise ValueError('Cannot sample elevation raster because the source data has no CRS.')

        xs, ys = zip(*coords)
        if str(source_crs) != str(raster.crs):
            xs, ys = transform(source_crs, raster.crs, xs, ys)
        samples = raster.sample(zip(xs, ys), indexes=1, masked=True)
        values = []
        for sample in samples:
            value = sample[0]
            values.append(np.nan if np.ma.is_masked(value) or not np.isfinite(value) else float(value))
    return np.asarray(values, dtype=float)


def _fill_missing_elevations_from_raster(
    values: np.ndarray,
    coords: list[tuple[float, float]],
    Pa_TIF: str | Path,
    source_crs,
) -> tuple[np.ndarray, np.ndarray]:
    """Use TIFF samples only where the supplied elevations are missing.

    Returns the merged elevations and a parallel array of raw TIFF samples.
    TIFF sampling is skipped entirely when all supplied elevations are finite.
    """
    values = np.asarray(values, dtype=float).copy()
    if len(coords) != len(values):
        raise ValueError('Coordinates and elevations must have equal lengths.')

    raster_values = np.full(len(values), np.nan, dtype=float)
    missing_positions = np.flatnonzero(~np.isfinite(values))
    if len(missing_positions):
        missing_coords = [coords[position] for position in missing_positions]
        missing_raster_values = _sample_elevation_raster(
            Pa_TIF,
            missing_coords,
            source_crs,
        )
        raster_values[missing_positions] = missing_raster_values
        valid_raster_positions = np.isfinite(missing_raster_values)
        values[missing_positions[valid_raster_positions]] = missing_raster_values[valid_raster_positions]
    return values, raster_values


def _fill_missing_network_elevations(
    values: np.ndarray,
    ids: list,
    downstream_ids: list,
) -> np.ndarray:
    """Fill missing elevations from the nearest available downstream reach.

    Search each missing reach's downstream chain for the first reach with an
    original elevation before falling back to an upstream reach. This ensures
    a farther downstream sample takes precedence over an available upstream
    sample. Repeat upstream propagation through consecutive gaps and raise
    ``ValueError`` if any gaps remain unfillable.
    """
    values = np.asarray(values, dtype=float).copy()
    id_to_index = {feature_id: index for index, feature_id in enumerate(ids)}
    upstream_indices = {feature_id: [] for feature_id in ids}
    for index, downstream_id in enumerate(downstream_ids):
        if pd.notna(downstream_id) and downstream_id in upstream_indices:
            upstream_indices[downstream_id].append(index)

    original_values = values.copy()
    unresolved = object()
    no_downstream_sample = object()
    downstream_samples = [unresolved] * len(values)
    for start_index in np.flatnonzero(np.isnan(values)):
        if downstream_samples[start_index] is not unresolved:
            continue

        path = []
        path_indices = set()
        current_index = start_index
        while True:
            if np.isfinite(original_values[current_index]):
                sample_index = current_index
                break
            cached_sample = downstream_samples[current_index]
            if cached_sample is not unresolved:
                sample_index = cached_sample
                break
            if current_index in path_indices:
                sample_index = no_downstream_sample
                break

            path.append(current_index)
            path_indices.add(current_index)
            downstream_id = downstream_ids[current_index]
            if pd.isna(downstream_id) or downstream_id not in id_to_index:
                sample_index = no_downstream_sample
                break
            current_index = id_to_index[downstream_id]

        for index in reversed(path):
            downstream_samples[index] = sample_index
            if sample_index is not no_downstream_sample:
                values[index] = original_values[sample_index]

    for _ in range(len(values)):
        missing_indices = np.flatnonzero(np.isnan(values))
        if len(missing_indices) == 0:
            return values
        previous_values = values.copy()
        for index in missing_indices:
            downstream_id = downstream_ids[index]
            downstream_index = id_to_index.get(downstream_id) if pd.notna(downstream_id) else None
            if downstream_index is not None and np.isfinite(previous_values[downstream_index]):
                values[index] = previous_values[downstream_index]
                continue
            for upstream_index in upstream_indices[ids[index]]:
                if np.isfinite(previous_values[upstream_index]):
                    values[index] = previous_values[upstream_index]
                    break

    missing_ids = [ids[index] for index in np.flatnonzero(np.isnan(values))]
    if missing_ids:
        raise ValueError(f'Could not fill missing elevation raster values from connected reaches: {missing_ids[:10]}')
    return values


def _assign_layers_from_elevations(
    elevations: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    tops: np.ndarray,
    bottoms: np.ndarray,
    bed_thicknesses: np.ndarray,
) -> np.ndarray:
    """Assign reaches to the highest layer that can contain the streambed bottom.

    Reaches above the first positive-thickness layer are assigned to that layer
    when ``RTP - RBTH`` is above its BOT; otherwise, the next-highest eligible
    layer is used. For elevations within the model, retain the matching layer
    unless its BOT is too high for the streambed bottom, in which case search
    deeper. Raise ``ValueError`` when no positive-thickness layer satisfies the
    MODFLOW 6 streambed-bottom check.
    """
    elevations = np.asarray(elevations, dtype=float)
    bed_thicknesses = np.asarray(bed_thicknesses, dtype=float)
    if bed_thicknesses.ndim == 0:
        bed_thicknesses = np.full(len(elevations), bed_thicknesses.item())
    if bed_thicknesses.ndim != 1 or len(bed_thicknesses) != len(elevations):
        raise ValueError('Each reach must have one streambed thickness.')

    layers = np.full(len(elevations), -1, dtype=int)
    above_top_count = 0
    deeper_layer_count = 0
    for index, (elevation, row, col) in enumerate(zip(elevations, rows, cols)):
        cell_tops = tops[:, row, col]
        cell_bottoms = bottoms[:, row, col]
        positive_thickness = np.isfinite(cell_tops) & np.isfinite(cell_bottoms) & (cell_tops > cell_bottoms)
        positive_layers = np.flatnonzero(positive_thickness)
        if not len(positive_layers):
            continue

        first_positive_layer = positive_layers[0]
        is_above_top = elevation > cell_tops[first_positive_layer]
        if is_above_top:
            above_top_count += 1

        layer_matches = np.flatnonzero(positive_thickness & (cell_tops >= elevation) & (cell_bottoms <= elevation))
        bed_bottom = elevation - bed_thicknesses[index]
        valid_bed_layers = positive_layers[cell_bottoms[positive_layers] < bed_bottom]
        if not len(valid_bed_layers):
            continue

        if is_above_top:
            layers[index] = valid_bed_layers[0]
            if layers[index] > first_positive_layer:
                deeper_layer_count += 1
            continue

        if len(layer_matches):
            matching_layer = layer_matches[0]
            if cell_bottoms[matching_layer] < bed_bottom:
                layers[index] = matching_layer
            else:
                deeper_candidates = valid_bed_layers[valid_bed_layers > matching_layer]
                if len(deeper_candidates):
                    layers[index] = deeper_candidates[0]
                    deeper_layer_count += 1

    total_reaches = len(elevations)
    percentage = 100.0 * above_top_count / total_reaches if total_reaches else 0.0
    deeper_percentage = 100.0 * deeper_layer_count / total_reaches if total_reaches else 0.0
    print(
        f'Above-top reaches assigned using the bed-bottom rule: '
        f'{above_top_count:,} of {total_reaches:,} ({percentage:.2f}%); '
        f'{deeper_layer_count:,} of {total_reaches:,} ({deeper_percentage:.2f}%) '
        'assigned deeper to keep RTP - RBTH above BOT.'
    )

    invalid = np.flatnonzero(layers < 0)
    if len(invalid):
        examples = []
        for index in invalid[:10]:
            row, col = int(rows[index]), int(cols[index])
            bed_bottom = elevations[index] - bed_thicknesses[index]
            examples.append(
                {
                    'reach_index': int(index),
                    'elevation': float(elevations[index]),
                    'bed_bottom': float(bed_bottom),
                    'bed_thickness': float(bed_thicknesses[index]),
                    'row': row,
                    'col': col,
                    'tops_by_layer': tops[:, row, col].tolist(),
                    'bottoms_by_layer': bottoms[:, row, col].tolist(),
                }
            )
        raise ValueError(
            'Could not assign an SFR reach to a positive-thickness layer where '
            'RTP - RBTH is above BOT. '
            f'Reach cell data (layer lists are ordered from top to bottom): {examples}'
        )
    return layers


def create_SFR_lines(
    Pa_GPkg: str | Path,
    verbose: bool,
    debug_sfr: bool = True,
    correct_elevations: bool = True,
    Pa_Elev_TIF: str | Path | None = None,
):
    """Create SFRmaker lines from a GeoPackage.

    If ``Pa_Elev_TIF`` is provided, midpoint samples fill missing GeoPackage
    elevations without replacing existing values. Set ``correct_elevations`` to
    disable the upstream/downstream slope correction.
    """
    import sfrmaker as sfr

    Pa_GPkg = Path(Pa_GPkg)

    # %% Load GPkg
    sprint(' -- Create SFR lines.', verbose_in=True, verbose_out=verbose)
    GDF = gpd.read_file(Pa_GPkg)

    # %% Fill missing GeoPackage line elevations from the raster.
    if Pa_Elev_TIF is not None:
        raster_points = [geometry.interpolate(0.5, normalized=True) for geometry in GDF.geometry]
        raster_coords = [(point.x, point.y) for point in raster_points]
        for elevation_column in ('Elv_UStr', 'Elv_DStr'):
            elevations = pd.to_numeric(GDF[elevation_column], errors='coerce').to_numpy(dtype=float)
            elevations, _ = _fill_missing_elevations_from_raster(
                elevations,
                raster_coords,
                Pa_Elev_TIF,
                GDF.crs,
            )
            GDF[elevation_column] = _fill_missing_network_elevations(
                elevations,
                GDF['ID'].tolist(),
                GDF['DStr_ID'].tolist(),
            )

    # %% Ensure slope
    sprint('  - Ensure slope.', verbose_in=True, verbose_out=verbose, set_time=True)
    if debug_sfr:
        from tabulate import tabulate

        sprint(
            tabulate(
                GDF[['ID', 'Elv_UStr', 'Elv_DStr']].describe(include='all'),
                headers='keys',
                tablefmt='grid',
                showindex=True,
            ),
            verbose_in=True,
            verbose_out=verbose,
            indent=0,
        )

    # %% Check NaN counts
    NaN_count_UStr = GDF['Elv_UStr'].isna().sum()
    NaN_count_DStr = GDF['Elv_DStr'].isna().sum()
    if NaN_count_UStr > 0 or NaN_count_DStr > 0:
        sys.exit(
            f'ERROR: There are {NaN_count_UStr} NaN values in Elv_UStr and {NaN_count_DStr} NaN values in Elv_DStr. Please fill these values before proceeding.'
        )

    # %% Enumerate segments by slope
    GDF_Elv = GDF[['ID', 'Elv_UStr', 'Elv_DStr', 'DStr_code', 'DStr_ID']].copy()
    GDF_Elv['Diff'] = GDF_Elv['Elv_UStr'] - GDF_Elv['Elv_DStr']

    N_UStr_LT_DStr = int((GDF_Elv['Diff'] < 0).sum())
    N_UStr_Eq_DStr = int((GDF_Elv['Diff'] == 0).sum())
    N_UStr_GT_DStr = int((GDF_Elv['Diff'] > 0).sum())

    sprint(
        f'    There are:\n\t{N_UStr_LT_DStr:6} segments where Elv_UStr < Elv_DStr\n\t{N_UStr_Eq_DStr:6} segments where Elv_UStr = Elv_DStr\n\t{N_UStr_GT_DStr:6} segments where Elv_UStr > Elv_DStr\n\t{GDF.shape[0]:6} segments in total.',
        verbose_in=True,
        verbose_out=verbose,
    )

    # %% Identify problematic Elv segments
    sprint(
        "It's assumed SFRmaker works where Elv_UStr >= Elv_DStr. Only segments where Elv_UStr < Elv_DStr will be adjusted.",
        verbose_in=True,
        verbose_out=verbose,
        indent=3,
    )

    if debug_sfr:
        sprint('\tIncline segments:', indent=3, verbose_in=True, verbose_out=verbose)
        sprint(
            tabulate(GDF_Elv.loc[GDF_Elv['Diff'] < 0].head(), headers='keys', tablefmt='grid', showindex=False),
            verbose_in=True,
            verbose_out=verbose,
        )

        sprint('\tHorizontal segments:', indent=3, verbose_in=True, verbose_out=verbose)
        sprint(
            tabulate(GDF_Elv.loc[GDF_Elv['Diff'] == 0].head(), headers='keys', tablefmt='grid', showindex=False),
            verbose_in=True,
            verbose_out=verbose,
        )

    # %% Check if problematic segments have multiple UStr segments
    if debug_sfr:
        l_Incl = GDF_Elv.loc[GDF_Elv['Diff'] < 0, 'ID'].tolist()
        if len(l_Incl) > 0:
            l_Incl_multiple_UStr = []
            for S in l_Incl:
                sum = (GDF['DStr_ID'] == S).sum()
                if sum > 1:
                    l_Incl_multiple_UStr.append((S, sum))
            if len(l_Incl_multiple_UStr) > 0:
                sprint(
                    '\tSegments with Elv_UStr < Elv_DStr that have multiple UStr segments (complicates adjustment):',
                    indent=3,
                    verbose_in=True,
                    verbose_out=verbose,
                )
                sprint(
                    tabulate(
                        l_Incl_multiple_UStr,
                        headers=['ID', 'Number of UStr segments'],
                        tablefmt='grid',
                        showindex=False,
                    ),
                    verbose_in=True,
                    verbose_out=verbose,
                )

    # %%
    """
    Elv correction algorithm:
    To fix segments with Elv_UStr < Elv_DStr. Segments with Elv_UStr = Elv_DStr will be fixed by SFR itself (hopefully). The following abbreviations are useful for explaining the concept:
    - A: DStr Elv of DStr segment
    - B: UStr Elv of DStr segment
    - C: DStr Elv of current segment
    - D: UStr Elv of current segment
    - F: DStr Elv of UStr segment(s)

    Here is the idea behind the algorithm:
    1. If C > D & B <= D :-> Set C = D
    2. If C > D & B > D :-> Set C = D. Set B = D
    3. If C <= D :-> No action.

    Repeat till there are no segments with C < D.

    When there is no downstream segment, we apply the logic used in case 1.

    When there is only 1 UStr segment, the DStr Elv of the UStr segment can be modified to allow the UStr Elv of the current segmet to be increased as well, but if there are multiple, this becomes more complicated.
    """

    sprint(
        'Applying elevation correction algorithm to segments where Elv_UStr < Elv_DStr.'
        if correct_elevations
        else 'Elevation correction is disabled.',
        verbose_in=True,
        verbose_out=verbose,
        indent=3,
        set_time=True,
        end='',
    )
    GDF_Elv = GDF_Elv.merge(
        GDF[['ID', 'Elv_UStr', 'Elv_DStr']], left_on='DStr_ID', right_on='ID', suffixes=('', '_DStrSeg'), how='left'
    )
    GDF_Elv[['A', 'B']] = GDF_Elv[['Elv_DStr_DStrSeg', 'Elv_UStr_DStrSeg']].copy()
    GDF_Elv[['C', 'D']] = GDF_Elv[['Elv_DStr', 'Elv_UStr']].copy()
    # GDF_Elv[GDF_Elv['B'].isna()]

    def adjust_elevations(row):
        if row['C'] <= row['D']:  # If UStr Elv <= DStr Elv, no adjustment needed
            return row['B'], row['C']
        elif (row['C'] > row['D']) and (
            pd.isna(row['B'])
        ):  # If UStr Elv <= DStr Elv but DStr Elv is missing (OuFl segment)
            return pd.NA, row['D']
        elif (row['C'] > row['D']) and (row['B'] <= row['D']):
            return row['B'], row['D']
        elif (row['C'] > row['D']) and (row['B'] > row['D']):
            return row['D'], row['D']
        else:
            # Default case - should not happen, but ensures function always returns a tuple
            return row['B'], row['C']

    if correct_elevations:
        GDF_Elv[['B_', 'C_']] = GDF_Elv.apply(adjust_elevations, axis=1, result_type='expand')
    else:
        GDF_Elv[['B_', 'C_']] = GDF_Elv[['B', 'C']]
    sprint('🟢', verbose_in=True, verbose_out=verbose, print_time=True)

    # %% Print problematic segments after optional correction
    # I'm worried consequtive segments might be problematic. Let's check if there are any.
    if debug_sfr:
        GDF_Elv_unfixed = GDF_Elv[(GDF_Elv['Diff'] < 0)]
        consequtive = GDF_Elv_unfixed.loc[GDF_Elv_unfixed['DStr_ID'].isin(GDF_Elv_unfixed['ID']), 'DStr_ID']
        sprint(
            "Segments where Elv_UStr < Elv_DStr that are consequtive (i.e. one segment's DStr_ID is another segment's ID). Those might cause problems later.:",
            verbose_in=True,
            verbose_out=verbose,
            indent=3,
        )
        sprint(
            tabulate(
                GDF_Elv_unfixed.loc[
                    (GDF_Elv_unfixed['ID'].isin(consequtive)) | (GDF_Elv_unfixed['DStr_ID'].isin(consequtive)),
                    ['ID', 'DStr_ID', 'A', 'B', 'B_', 'C', 'C_', 'D'],
                ]
                .sort_values(by='D')
                .reset_index(drop=True),
                headers='keys',
                tablefmt='grid',
                showindex=False,
            ),
            verbose_in=True,
            verbose_out=verbose,
        )

        GDF_Elv['segment_drop'] = GDF_Elv['D'] - GDF_Elv['C_']
        GDF_Elv['DStr_drop'] = GDF_Elv['C_'] - GDF_Elv['B']
        sprint(
            (
                'Segments where the adjusted DStr Elv (C_) is still smaller than the UStr Elv of the DStr segment (B). '
                'Those might cause problems later:'
                if correct_elevations
                else 'Segments where the uncorrected DStr Elv (C_) is smaller than the UStr Elv of the DStr segment (B):'
            ),
            verbose_in=True,
            verbose_out=verbose,
            indent=3,
        )
        sprint(
            tabulate(
                GDF_Elv.loc[
                    GDF_Elv['C_'] - GDF_Elv['B_'] < 0,
                    ['ID', 'DStr_ID', 'A', 'B', 'B_', 'C', 'C_', 'D', 'segment_drop', 'DStr_drop'],
                ]
                .sort_values(by='DStr_drop')
                .reset_index(drop=True),
                headers='keys',
                tablefmt='grid',
                showindex=False,
            ),
            verbose_in=True,
            verbose_out=verbose,
        )

    # %% Merge adjusted elevations back to GDF
    GDF = GDF.merge(GDF_Elv[['ID', 'C_', 'D']], on='ID', how='left')

    # %% Generate SFRmaker lines

    GDF['width2'] = GDF['width'].copy()  # sfr.Lines.from_dataframe requires width 2 Col
    lines = sfr.Lines.from_dataframe(
        df=GDF.copy(),  # .copy() to avoid GDF columns being renamed by function (this feels like a bug to me)
        id_column='ID',
        routing_column='DStr_ID',
        width1_column='width',
        width2_column='width2',
        dn_elevation_column='C_',
        up_elevation_column='D',
        name_column='CODE',
        width_units='m',
        height_units='m',
        crs=GDF.crs,
        #    shapefile=Pa_GPkg_1ry_SHP_SFR,
    )

    # %% Remove IDs that cause loops.
    bad_ids = [i for i, p in lines.paths.items() if int(p[-1]) != 0]
    lines.df = lines.df[~lines.df['id'].isin(bad_ids)].copy()

    # %% Return lines
    return lines


def connect_SFR_lines_to_MF6(M: Mdl_N, debug_sfr: bool = True):
    """
    Creates SFR file for MF6 Sim from SFR lines and connects it to the MF6 NAM file.
    Takes in Mdl_N instance as an argument. It needs to have following extra attributes (extra: attributes not created on __init__):
    - lines: sfrmaker.lines object. (Can be created by create_SFR_lines function in this module.)
    - Sim_MF6: imod.mf6.Modflow6Simulation instance. (Can be created by WS_Mdl.imod.prj.PrSimP function.)
    - verbose: bool, for printing progress and info.
    - Pa_Cond_A: Path to primary conductance IDF file.
    - Pa_Cond_B: Path to secondary conductance IDF file. Used wherever primary Cond file has no values.
    - Pa_SFR_OBS_In: Path to SFR OBS csv file, used for adding SFR OBS to the model.
    - Pa_SFR_Elev_TIF: Optional elevation raster used only where reach elevations are missing; TOP/BOT select the matching layer.
    - Stg_Init: Path to CSV file containing initial stage values for SFR.
    """  # 666 fill with more info

    import imod
    import sfrmaker as sfr
    from shapely import box
    from WS_Mdl.imod.mf6.nam import add_Pkg

    Pa_Elev_TIF = getattr(M, 'Pa_SFR_Elev_TIF', None)

    # %% Connect SFR to MF6 model
    sprint(' -- SFRmaker - Connecting SFR lines to MF6 model.', verbose_in=True, verbose_out=M.Sim.verbose)
    sprint('  - Creating SFR_grid item.', verbose_in=True, verbose_out=M.Sim.verbose, set_time=True, end='')
    # Create sfr.StructuredGrid directly from MF6_DIS (DataFrame approach) #666 This cell and the cells below it can be combined into a function to read in a MF6_DIS (imod) object, and return a DF (GDF_grid) with the grid and geometry.
    DS = M.Sim_MF6['imported_model']['dis'].dataset
    model_crs = DS.rio.crs if DS.rio.crs is not None else CRS
    N_L, N_R, N_C = DS.dims['layer'], DS.dims['y'], DS.dims['x']
    dx, dy = abs(float(DS.coords['dx'].values)), abs(float(DS.coords['dy'].values))
    Xs, Ys = DS.coords['x'].values, DS.coords['y'].values
    X_Ogn, Y_Ogn = Xs[0] - dx / 2, Ys[0] + dy / 2  # Upper-left corner
    # Construct TOP, BOT. TOP array: 1st layer from DS['top'], rest from DS['bottom'][::-1] with layer+1
    TOPs = np.zeros((N_L, N_R, N_C))
    TOPs[0] = DS['top'].values
    TOPs[1:] = DS['bottom'].sel(layer=range(1, N_L))
    BOTs = DS['bottom'].values  # Shape: (N_L, N_R, N_C)
    # Create full 3D grid indices
    k, i, j = np.meshgrid(range(N_L), range(N_R), range(N_C), indexing='ij')
    k, i, j = k.ravel(), i.ravel(), j.ravel()
    ### 3.0.1 Prepare GDF
    GDF_grid = gpd.GeoDataFrame(
        {
            'k': k,
            'i': i,
            'j': j,
            'node': range(N_L * N_R * N_C),
            'isfr': 1,  # All cells can potentially have SFR # if function is made out of this, this needs to be removed and added to the DF after the function has run.
            'top': TOPs.ravel(),
            'bottom': BOTs.ravel(),
        }
    )

    mask = GDF_grid['k'].eq(0)
    i_L0 = GDF_grid.loc[mask, 'i'].to_numpy()
    j_L0 = GDF_grid.loc[mask, 'j'].to_numpy()
    xmin = X_Ogn + j_L0 * dx
    xmax = X_Ogn + (j_L0 + 1) * dx
    ymin = Y_Ogn - (i_L0 + 1) * dy
    ymax = Y_Ogn - i_L0 * dy
    L0_geom = [box(x0, y0, x1, y1) for x0, y0, x1, y1 in zip(xmin, ymin, xmax, ymax)]
    for k in GDF_grid['k'].unique():
        GDF_grid.loc[GDF_grid['k'] == k, 'geometry'] = L0_geom
    GDF_grid = GDF_grid.set_geometry('geometry', crs=model_crs)

    sprint('🟢', verbose_in=True, verbose_out=M.Sim.verbose, print_time=True)

    # %% Identify deepest SFR layer
    sprint('  - Identifying deepest SFR layer.', verbose_in=True, verbose_out=M.Sim.verbose, set_time=True)
    """The reason we're doing this is that the model has too many Ls and it takes a very long time to run the SFR functions with all of them. So we'll find the deepest L that has any part of the stream network in it, and **we'll only use up to that layer for the SFR grid.**"""
    if Pa_Elev_TIF is not None:
        SFR_deepest_L = N_L
    else:
        for L in range(BOTs.shape[0]):
            L_BOT_min = BOTs[L].min()
            L_BOT_max = BOTs[L].max()
            if debug_sfr:
                sprint(L + 1, f'|{L_BOT_min:8.2f} |', f'{L_BOT_max:8.2f} |', indent=3)
            if L_BOT_min > M.lines.df['elevdn'].min():
                SFR_deepest_L = L + 1

    ### 3.0.3 Create SFR grid(s)
    SFR_grid = sfr.StructuredGrid(
        GDF_grid.loc[GDF_grid['k'] <= SFR_deepest_L - 1], crs=model_crs
    )  # -1 cause grid k starts at 0, L at 1
    SFR_grid_L1 = sfr.StructuredGrid(GDF_grid.loc[GDF_grid['k'] == 0], crs=model_crs)  # Extract layer 1 (k=0)
    # Check what type of object and its basic info without triggering full repr
    # print(f"Type: {type(SFR_grid)}")
    # print(f"SFR_grid object created: {SFR_grid is not None}")

    # Check if it has expensive methods for representation
    # print(f"Available methods: {[method for method in dir(SFR_grid) if not method.startswith('_')][:10]}")

    # Try to get basic info without full representation
    if debug_sfr:
        print(f'Grid shape info: {hasattr(SFR_grid, "shape")}')
        if hasattr(SFR_grid, 'nlay'):
            print(f'Number of layers: {SFR_grid.nlay}')
        if hasattr(SFR_grid, 'nrow'):
            print(f'Number of rows: {SFR_grid.nrow}')
        if hasattr(SFR_grid, 'ncol'):
            print(f'Number of cols: {SFR_grid.ncol}')
    sprint('🟢', verbose_in=True, verbose_out=M.Sim.verbose, print_time=True)

    # %% Assign and Review SFRdata
    # Work around SFRmaker's routing cache returning None after it invalidates _routing.
    M.lines._routing = None
    M.lines._paths = None
    M.lines._current_df_routing = None
    SFR_data = M.lines.to_sfr(
        grid=SFR_grid_L1,
        one_reach_per_cell=M.SFR_one_reach_per_cell,
        minimum_reach_length=M.SFR_minimum_reach_length,
        consolidate_conductance=M.SFR_consolidate_conductance,
    )

    SFR_data.reach_data.sort_values(by=['i', 'j'])
    DF_reach = SFR_data.reach_data.copy()
    DF_reach[['k', 'i', 'j']] = DF_reach[['k', 'i', 'j']] + 1  # convert to 1-based indexing for reviewing
    DF_reach.describe()  # include='all')

    # %% Set default streambed thickness and hydraulic conductivity
    DF_reach['strthick'] = 0.1  # Set a default streambed thickness of 0.1 m
    DF_reach['strhc1'] = 0.1  # Set a default streambed hydraulic conductivity of 0.1 m/d

    # %% Explore width
    # DF_reach.loc[:, ['rno', 'outreach', 'iseg', 'outseg', 'node', 'k', 'i', 'j', 'name', 'rchlen', 'width', 'strtop', 'strthick', 'asum']].sort_values(by=['width', 'i', 'j'], ascending=[False, True, True])
    # I'll set all widths > 100 m to 1 m for now. #666
    # DF_reach.loc[ DF_reach['width']>100, 'width'] = 1

    # %% Assign correct layers - k.
    DF_reach[['k', 'i', 'j']] = (
        DF_reach[['k', 'i', 'j']] - 1
    )  # convert to 0-based indexing for utils_assign_layers function
    if Pa_Elev_TIF is not None:
        reach_coords = [(float(Xs[int(col)]), float(Ys[int(row)])) for row, col in zip(DF_reach['i'], DF_reach['j'])]
        elevations = pd.to_numeric(DF_reach['strtop'], errors='coerce').to_numpy(dtype=float)
        elevations, _ = _fill_missing_elevations_from_raster(
            elevations,
            reach_coords,
            Pa_Elev_TIF,
            model_crs,
        )
        elevations = _fill_missing_network_elevations(
            elevations,
            DF_reach['rno'].tolist(),
            DF_reach['outreach'].tolist(),
        )
        reach_Ls = _assign_layers_from_elevations(
            elevations,
            DF_reach['i'].to_numpy(dtype=int),
            DF_reach['j'].to_numpy(dtype=int),
            TOPs,
            BOTs,
            DF_reach['strthick'].to_numpy(dtype=float),
        )
        DF_reach['strtop'] = elevations
    else:
        reach_Ls, strtps = sfr.utils.assign_layers(reach_data=DF_reach, botm_array=BOTs, pad=0)
    DF_reach['k'] = reach_Ls

    # %% Examples to check if segments were connected to the right cells #666 needs improvement.
    if debug_sfr:
        for i, seg in enumerate(DF_reach['name'].unique()[:10]):
            print(i + 1, seg, DF_reach.loc[DF_reach['name'] == seg, 'name'].count())
        DF_reach[['k', 'i', 'j']] = DF_reach[['k', 'i', 'j']] + 1  # convert to 1-based indexing for reviewing
        DF_reach.loc[
            DF_reach['name'] == 'OVK01451',
            [
                'rno',
                'outreach',
                'iseg',
                'outseg',
                'node',
                'k',
                'i',
                'j',
                'name',
                'rchlen',
                'width',
                'strtop',
                'strthick',
                'asum',
            ],
        ].sort_values(by=['i', 'j'])
        DF_reach.loc[
            DF_reach['name'] == 'OVK02048',
            [
                'rno',
                'outreach',
                'iseg',
                'outseg',
                'node',
                'k',
                'i',
                'j',
                'name',
                'rchlen',
                'width',
                'strtop',
                'strthick',
                'asum',
            ],
        ].sort_values(by=['name', 'j', 'i'])
        DF_reach.loc[
            DF_reach['name'] == 'OVK20466',
            [
                'rno',
                'outreach',
                'iseg',
                'outseg',
                'node',
                'k',
                'i',
                'j',
                'name',
                'rchlen',
                'width',
                'strtop',
                'strthick',
                'asum',
            ],
        ].sort_values(by=['name', 'j', 'i'])
        DF_reach[['k', 'i', 'j']] = DF_reach[['k', 'i', 'j']] - 1  # convert to 0-based indexing for SFRmaker operations

    # %% Apply RIV conductance to DF_reach
    # %% Calculate Default Conductance
    DF_RC = DF_reach.copy()[
        ['rno', 'name', 'k', 'i', 'j', 'iseg', 'outseg', 'rchlen', 'width', 'strtop', 'strthick', 'strhc1', 'asum']
    ]
    DF_RC
    DF_RC['Cond'] = DF_RC['width'] * DF_RC['rchlen'] * DF_RC['strhc1'] / DF_RC['strthick']
    # DF_RC.describe()

    # %% Import RIV Cond shapefile.

    A = imod.idf.open(M.Pa_Cond_A).sel(x=slice(M.Xmin, M.Xmax), y=slice(M.Ymax, M.Ymin))
    B = imod.idf.open(M.Pa_Cond_B).sel(x=slice(M.Xmin, M.Xmax), y=slice(M.Ymax, M.Ymin))
    # A.plot.imshow()
    # B.plot.imshow()
    # # (A>0).plot(), (B>0).plot()
    # print(f"A values >0: {(A > 1).sum().compute().values.item()} / {A.size} ({(A > 1).sum().compute().values.item() / A.size:.2%}),\nB values >0: {(B > 1).sum().compute().values.item()} / {B.size} ({(B > 1).sum().compute().values.item() / B.size:.2%})")
    C = B.where(B > 0, A)
    # D = A.where(A > 0, B)
    DF_RC['RIV_Cond'] = DF_RC[
        'Cond'
    ].copy()  # Apply conductance matching to DF_RC using array A. Start with copy of existing Cond values as fallback

    C_DF_RC = C.values[
        DF_RC['i'].values, DF_RC['j'].values
    ]  # Get array values for all i,j coordinates at once (vectorized)
    # Replace only where array has valid (non-NaN) values
    valid_mask_RC = ~np.isnan(C_DF_RC)
    DF_RC.loc[valid_mask_RC, 'RIV_Cond'] = C_DF_RC[valid_mask_RC]
    sprint(
        f'Replaced {valid_mask_RC.sum()} values out of {len(DF_RC)} total rows ({valid_mask_RC.sum() / len(DF_RC) * 100:.1f}%)',
        verbose_in=True,
        verbose_out=M.Sim.verbose,
        indent=3,
    )
    sprint(
        f'Original Cond: min={DF_RC["Cond"].min():.3f}, max={DF_RC["Cond"].max():.3f}',
        verbose_in=True,
        verbose_out=M.Sim.verbose,
        indent=3,
    )
    sprint(
        f'New RIV_Cond: min={DF_RC["RIV_Cond"].min():.3f}, max={DF_RC["RIV_Cond"].max():.3f}',
        verbose_in=True,
        verbose_out=M.Sim.verbose,
        indent=3,
    )

    # %% Check how many values actually changed
    changed_values_RC = DF_RC['Cond'] != DF_RC['RIV_Cond']
    print(f'Values that changed: {changed_values_RC.sum()} out of {len(DF_RC)}')
    DF_RC['K_RIV'] = DF_RC['RIV_Cond'] * DF_RC['strthick'] / (DF_RC['width'] * DF_RC['rchlen'])
    DF_RC['Cond_Diff'] = DF_RC['RIV_Cond'] - DF_RC['Cond']
    # DF_RC.describe()
    DF_reach['strhc1'] = DF_RC['K_RIV']  # Set it back to DF_reach
    # # %% 3.2.5 Explore segments
    # DF_Sgm = SFR_data.segment_data.copy()
    # DF_Sgm.iloc[:].describe()
    # # Most columns aren't interesting. Let's plot the interesting ones.
    # DF_Sgm[["nseg", "outseg", "roughch", "elevup", "elevdn", "width1", "width2", ]]
    # (DF_Sgm['width1'] == DF_Sgm['width1']).all()
    # (DF_Sgm['elevup'] >= DF_Sgm['elevdn']).all()
    # We can see:
    # - the roughness values are all the same (default) - **OK**
    # - downstream elevation is always lower than (or equal to) upstream - **OK**
    # - the widths seem to be the ones read from the shapefile - **OK**

    # %% Add SFR OBS
    # %% OBS points from file
    if M.Pa_SFR_OBS_In:
        DF_SFR_OBS = pd.read_csv(M.Pa_SFR_OBS_In)
        for (
            i,
            row,
        ) in DF_SFR_OBS.iterrows():  # Have to add them one by one, otherwise it groups them by reach and only keeps the 1st one. This is an SFRmaker bug, I can fix that later and make a pull request. #666 it worked for stage though, so maybe I should try again.
            SFR_data.add_observations(
                pd.DataFrame(row).T,
                x_location_column='x',
                y_location_column='y',
                obstype_column='obstype',
                obsname_column='site_no',
            )
    # %% OBS for parameters where we want to print Outs for all reaches.
    for Par in M.SFR_OBS_all:
        DF_OBS = pd.DataFrame({'rno': DF_reach['rno']})  # This will add stage OBS for all points.
        DF_OBS['name'] = (
            f'{Par}_L'
            + (DF_reach['k'] + 1).astype(str)
            + '_R'
            + (DF_reach['i'] + 1).astype(str)
            + '_C'
            + (DF_reach['j'] + 1).astype(str)
        )
        DF_OBS['type'] = Par
        SFR_data.add_observations(DF_OBS, rno_column='rno', obstype_column='type', obsname_column='name')
        # SFR_data.observations # Use this to review them

    # %% Run diagnostics
    SFR_data.run_diagnostics(verbose=True, checkfile=str(M.Pa.Sim_In / f'{M.MdlN}.SFR.chk'))
    # GDF_Elv.loc[ GDF_Elv['D'] - GDF_Elv['B_'] < 0]
    # There are fewer entries in the GDF_Elv where the DStr Elv > UStr Elv, but this DF contains segments, not reaches. So this is expected.
    # %% Write file and add to NAM
    SFR_data.reach_data = DF_reach
    print(f'SFR options: {M.SFR_options}')
    print('SFR_data type:', type(SFR_data))
    SFR_data.write_package(str(M.Pa.SFR), version='mf6', options=M.SFR_options, run_diagnostics=False)

    if len(SFR_data.observations) > 0:
        SFR_data.write_mf6_sfr_obsfile(sfr_output_filename=M.Pa.Sim_Out / f'{M.MdlN}.SFR6.obs.output.csv')

    if M.SFR_Stg_Init is not None:
        DF_Stg_Init = pd.read_csv(M.SFR_Stg_Init)
        with open(M.Pa.SFR, 'a') as f:
            f.write('\nBEGIN INITIALSTAGES\n')
            f.write(DF_Stg_Init.ws.to_MF_block(Max_decimals=3))
            f.write('END INITIALSTAGES\n')

    add_Pkg(M.MdlN, f'  sfr6 imported_model/{M.Pa.SFR.name} sfr')  # Add to NAM

    return DF_reach


def Pkgs_to_SFR_via_MVR(M: Mdl_N, Pkgs: list | str, Pa_Shp: str | Path):  # 666 needs a lot of cleanup and streamlinging
    """Connects Pkg elements to the nearest SFR reach using MVR package.
    - M: Mdl_N instance.
    - Pkgs: List of package names to connect (e.g. ['DRN']). If str is provided, it will be converted to a list with one element.
    - Pa_Shp: shapefile containing the outer boundaries to clip the Pkg elements within, e.g. if only elements in a catchment need to be connected.
    """

    from scipy.spatial import cKDTree
    from shapely.geometry import LineString

    # %% Load Ins as DFs and combine them into one GDF
    if isinstance(Pkgs, str):
        Pkgs = tuple(Pkgs)

    if M.Sim.Bin_Ins:
        In_ending = '.bin'
    else:
        In_ending = '.dat'
        from WS_Mdl.imod.mf6.headers import d_Pkg_Cols

    d_DF = {}

    for Pkg in Pkgs:
        l_Pa = [
            p for p in M.Pa.Sim_In.rglob(f'*{Pkg.lower()}*') if p.suffix.lower() == In_ending
        ]  # Works with either M.Sim.Bin_Ins = False/True

        for Pa in l_Pa:
            PkgN = Pa.parent.name
            # print(Pa)
            DF = (
                to_DF(Pa, Pkg=Pkg) if M.Sim.Bin_Ins else pd.read_csv(Pa, skiprows=1, names=d_Pkg_Cols[Pkg], sep=r'\s+')
            )  # Load
            # print(DF)
            DF = DF.loc[~DF['i'].isin([1, M.N_R]) & ~DF['j'].isin([1, M.N_C]), ['k', 'i', 'j']]  # Remove boundary cells
            DF = DF.ws.Calc_XY(M.Xmin, M.Ymax, M.cellsize)
            DF['Pkg1'] = PkgN
            DF['Pvd_ID'] = DF.index + 1  # 1-based index
            d_DF[PkgN] = DF

    DF_all = pd.concat(d_DF.values(), ignore_index=True)
    GDF_all = gpd.GeoDataFrame(DF_all, geometry=gpd.points_from_xy(DF_all.x, DF_all.y), crs=CRS)

    # %% Load shapefile & perform spatial join to keep only points within the shapefile (if provided)
    if Pa_Shp is not None:
        GDF_Shp = gpd.read_file(Pa_Shp)
        GDF_Shp.crs = CRS
        sprint(f'Loaded shapefile with {len(GDF_Shp)} features', indent=2, verbose_in=True, verbose_out=M.Sim.verbose)
        sprint(f'Bounds: {GDF_Shp.bounds}', indent=2, verbose_in=True, verbose_out=M.Sim.verbose)
        GDF = gpd.sjoin(GDF_all, GDF_Shp, how='inner', predicate='within')
    else:
        GDF = GDF_all.copy()

    # %% Calculate distances and find closest reach for each DRN point
    M.DF_reach[['i', 'j']] = M.DF_reach[['i', 'j']] + 1  # Convert to 1-based indexing for distance calculation
    DF_reach = M.DF_reach[['rno', 'i', 'j']].ws.Calc_XY(M.Xmin, M.Ymax, M.cellsize)  # Calc DF_reach XYDF_

    coords = GDF[['x', 'y']].values
    reach_coords = DF_reach[['x', 'y']].values
    reach_tree = cKDTree(reach_coords)
    distances, min_indices = reach_tree.query(coords, k=1)

    # %% Add matched reach data to DRN DataFrame
    matched_reach_data = DF_reach.iloc[min_indices].reset_index(drop=True)
    DF_match = GDF.drop(columns='geometry').copy()
    DF_match['Rcv_ID'] = matched_reach_data['rno'].values
    DF_match['distance_to_match'] = distances

    sprint(
        f'Combined {len(GDF):,} points ({Pkgs}) from {len(d_DF)} DataFrames',
        indent=2,
        verbose_in=True,
        verbose_out=M.Sim.verbose,
    )
    sprint(
        f'Matched to {DF_match["Rcv_ID"].nunique()} unique reaches',
        indent=2,
        verbose_in=True,
        verbose_out=M.Sim.verbose,
    )
    sprint(
        f'Mean distance: {DF_match["distance_to_match"].mean():.0f}m',
        indent=2,
        verbose_in=True,
        verbose_out=M.Sim.verbose,
    )
    sprint(
        f'Perfect matches (same cell): {(DF_match["distance_to_match"] == 0).sum():,}',
        indent=2,
        verbose_in=True,
        verbose_out=M.Sim.verbose,
    )

    # %% Plot connections
    if M.Sim.verbose:
        DF_match_plot = DF_match.merge(DF_reach, left_on='Rcv_ID', right_on='rno', suffixes=('', '_r'))
        GDF_match = gpd.GeoDataFrame(
            DF_match,
            geometry=[LineString([(r.x, r.y), (r.x_r, r.y_r)]) for _, r in DF_match_plot.iterrows()],
            crs='EPSG:28992',
        )  # Create GDF with LineString Geom

        GDF_match = GDF_match.drop(columns=['index_right', 'CATCHMENT_', 'SUM_OPPERV', 'x', 'y']).rename(
            columns={'distance_to_match': 'distance', 'Pkg1': 'Pkg'}
        )  # Trim extra Cols + rename

        for Pkg in GDF_match['Pkg'].unique():
            GDF = GDF_match.loc[GDF_match['Pkg'] == Pkg]

            Pa = M.Pa.PoP / f'In/MVR/{M.MdlN}/{Pkg}_to_SFR_{M.MdlN}.gpkg'
            Pa.parent.mkdir(parents=True, exist_ok=True)
            GDF.to_file(Pa)

    # %% Prepare DF_w for MVR
    DF_match['Pkd2'] = 'sfr'
    DF_w = DF_match[['Pkg1', 'Pvd_ID', 'Pkd2', 'Rcv_ID']]
    DF_w['MVR_TYPE'] = 'FACTOR'
    DF_w['value'] = 1

    # %% Write MVR file
    Pa_MVR = M.Pa.Sim_In / f'{M.MdlN}.MVR'
    with open(Pa_MVR, 'w') as f:
        f.write(f"""BEGIN OPTIONS
END OPTIONS

BEGIN DIMENSIONS
MAXMVR {DF_w.shape[0]}
MAXPACKAGES {len(DF_match['Pkg1'].unique()) + 1}
END DIMENSIONS

BEGIN PACKAGES
  {'\n  '.join([k for k in DF_match['Pkg1'].unique()])}
  sfr
END PACKAGES

BEGIN PERIOD 1""")
        f.write(DF_w.ws.to_MF_block(indent=1))
        f.write('END PERIOD')

    # %% Insert MVR line to NAM
    with open(M.Pa.NAM_Mdl, 'r') as f1:
        l_Lns_NAM = f1.readlines()

    l_Lns_NAM.insert(-1, f'  MVR6 imported_model/{Pa_MVR.name} MVR\n')

    with open(M.Pa.NAM_Mdl, 'w') as f2:
        f2.writelines(l_Lns_NAM)

    # %% Add MOVER option to SFR
    with open(M.Pa.SFR, 'r') as f1:
        l_Lns_SFR = f1.readlines()

    l_Lns_SFR.insert(3, '  MOVER\n')

    with open(M.Pa.SFR, 'w') as f2:
        f2.writelines(l_Lns_SFR)

    # %% Add MOVER option to DRN files
    for i in DF_match['Pkg1'].unique():
        Pa = list(M.Pa.Sim_In.rglob(f'{i}*.{i[:3].lower()}'))[0]
        with open((Pa), 'r') as f1:
            l_Lns = f1.readlines()

        l_Lns.insert(3, '  MOVER\n')

        with open((Pa), 'w') as f2:
            f2.writelines(l_Lns)
