import os
import tarfile
import time
import warnings
from collections.abc import Callable
from fnmatch import fnmatch
from pathlib import Path
from typing import Literal, TypeVar

from ibridges import IrodsPath as iPa
from ibridges import Session, download, upload
from irods.exception import NetworkException
from tqdm import tqdm

from WS_Mdl.core.defaults import Pa_WS
from WS_Mdl.core.mdl import Mdl_N
from WS_Mdl.core.style import VERBOSE, Sep, Sep_2, blue, bold, green, sprint, style_reset, warn

__all__ = ['Dl', 'Dl_Sim_Out', 'Upl_Sim_Out', 'extract_archive', 'get_Pw']

_T = TypeVar('_T')


def _retry_network(operation: Callable[[], _T], description: str, retries: int = 3) -> _T:
    attempt = 0
    while True:
        try:
            return operation()
        except NetworkException:
            if attempt >= retries:
                raise
            delay = min(2**attempt, 30)
            sprint(f'{warn}Connection interrupted while {description}; retrying in {delay}s ({attempt + 1}/{retries})')
            time.sleep(delay)
            attempt += 1


def l_Fis_Exc(Pa: Path | str, l_exceptions=['.7z', '.aux', '.xml'], verbose: bool = True):
    Pa = Path(Pa)
    l_ = []
    if Pa.is_file():
        if Pa.name not in l_exceptions and Pa.suffix not in l_exceptions:
            l_ = [Pa]
    else:
        for root, dirs, files in Pa.walk():
            dirs[:] = [d for d in dirs if d not in l_exceptions]
            for f in files:
                if f not in l_exceptions and Path(f).suffix not in l_exceptions:
                    l_.append(Path(root) / f)
    sprint(Sep_2, indent=1, verbose_in=verbose)
    sprint(
        f'{len(l_)} files in {Pa.name} excluding exceptions:',
        *[f'{i} {j.name}' for i, j in enumerate(l_, 1)],
        sep='\n',
        end='\n',
        style=blue,
    )
    sprint(Sep_2, indent=1, verbose_out=VERBOSE)
    return l_


def get_Pw(Dir_irods=rf'C:\Users\{os.getlogin()}\.irods', Pw_txt: str = 'Pw.txt', inverse: bool = True):
    """Reads iRODS/PAM password from Pw.txt.

    Note: by default this assumes the password is stored reversed in the text file (a light obfuscation).
    If your Pw.txt contains the real password as-is, pass inverse=False.
    """
    pw_path = Path(Dir_irods) / Pw_txt
    if not pw_path.exists():
        raise FileNotFoundError(f'Password file not found: {pw_path}')
    pw = pw_path.read_text(encoding='utf-8-sig').strip()
    return pw[::-1] if inverse else pw


def _split_models_path(Pa: str | Path) -> tuple[Path, Path]:
    Pa = Path(Pa)
    try:
        i_models = next(i for i, part in enumerate(Pa.parts) if part.casefold() == 'models')
    except StopIteration as exc:
        raise ValueError(f'Expected path to contain a "models" directory: {Pa}') from exc
    return Path(*Pa.parts[:i_models]), Path(*Pa.parts[i_models:])


class iB_session(Session):
    def __init__(
        self,
        Dir_irods=rf'C:\Users\{os.getlogin()}\.irods',
        PW_txt: str = 'Pw.txt',
        inverse: bool | None = None,
    ):
        """Loads an iBridges iRODS session.

        Args:
            Dir_irods: Folder containing `irods_environment.json`.
            PW_txt: Password file name in Dir_irods.
            inverse: Whether to reverse the read password (defaults to env var override if provided).
                Env vars: `IBRIDGES_PW_INVERSE` or `IB_PW_INVERSE` (true/false, 1/0).
        """
        dir_irods = Path(Dir_irods)
        Pw = get_Pw(Dir_irods, Pw_txt=PW_txt)
        super().__init__(irods_env=dir_irods / 'irods_environment.json', password=Pw)

    def info(self):
        """Prints iBridges session info."""
        sprint(Sep_2, indent=1)
        sprint(f'{bold}iBridges session info:{style_reset}')
        sprint(f'{"username":15}:', self.username)
        sprint(f'{"zone":15}:', self.zone)
        sprint(f'{"server_version":15}:', self.server_version)
        sprint(f'{"user_info":15}:', self.get_user_info())  # lists user type and groups
        sprint(f'{"home":15}:', self.home)  # default home for iRODS /zone/home/username
        sprint(Sep_2, indent=1)


def Upl(
    F: str,
    S: iB_session,
    on_error='warn',
    l_exceptions=['.dvc', '.7z', '.aux', '.xml'],
    overwrite=False,
    subdir='research-ws-imod',
    Pa_base: str | Path = Pa_WS,
):
    """Uploads an iBridges file/folder."""

    CWD = iPa(S, '~') / subdir
    Pa_base = Path(Pa_base)
    Pa_Loc = Pa_base / Path(F)
    l_Fi_data = l_Fis_Exc(Pa_Loc, l_exceptions=l_exceptions)

    print(f'Uploading from: {Pa_Loc}')
    if Pa_Loc.is_file():
        if l_Fi_data:
            Target = CWD / Pa_Loc.relative_to(Pa_base)
            print(f'Uploading to:   {Target}')
            if not Target.parent.exists():
                Target.parent.create_collection()
            print('1/1', Target)
            upload(l_Fi_data[0], Target, on_error=on_error, overwrite=overwrite)
            sprint(Sep_2, indent=1)
    else:
        CWD_Fo = CWD / F
        print(f'Uploading to:   {CWD_Fo}')
        if not CWD_Fo.exists():
            CWD_Fo.create_collection()
        for i, Pa in enumerate(l_Fi_data, 1):
            Rel = Pa.relative_to(Pa_Loc)
            Target = CWD_Fo / Rel
            if not Target.parent.exists():
                Target.parent.create_collection()
            print(f'{i}/{len(l_Fi_data)}', Target)
            upload(Pa, Target, on_error=on_error, overwrite=overwrite)
            sprint(Sep_2, indent=1)


def extract_archive(file_path, overwrite=False, on_error='warn'):
    """Retain successful archives; only mark extraction complete after all members finish."""
    file_path = Path(file_path)
    marker = file_path.with_name(file_path.name + '.extracted')
    signature = f'{file_path.stat().st_size}:{file_path.stat().st_mtime_ns}'
    if not overwrite and marker.is_file() and marker.read_text() == signature:
        print(f'Skipping already extracted archive: {file_path}')
        return

    print(f'Decompressing {file_path}...')
    skipped = 0
    try:
        marker.unlink(missing_ok=True)
        with tarfile.open(file_path, 'r:gz') as tar:
            members = tar.getmembers()
            with tqdm(total=len(members), desc=f'Extracting {file_path.name}', unit='file') as pbar:
                for member in members:
                    # Validate even skipped members before resolving their destination.
                    safe_member = tarfile.data_filter(member, str(file_path.parent))
                    if safe_member is None:
                        raise ValueError(f'Archive member rejected: {member.name}')
                    target = file_path.parent / safe_member.name
                    if not overwrite and target.exists():
                        if not (
                            (member.isdir() and target.is_dir())
                            or (
                                member.isfile()
                                and target.is_file()
                                and not target.is_symlink()
                                and target.stat().st_size == member.size
                            )
                        ):
                            raise FileExistsError(f'Existing archive destination conflicts: {target}')
                        skipped += 1
                    else:
                        existed = target.exists()
                        try:
                            tar.extract(member, path=file_path.parent, filter='data')
                        except Exception:
                            # Do not leave a new, incomplete file that blocks a retry.
                            if not existed and member.isfile() and target.is_file():
                                target.unlink()
                            raise
                    pbar.update(1)
        marker.write_text(signature)
        print(f'Extraction complete: {file_path} ({skipped} existing entries skipped)')
    except Exception as exc:
        cleanup_errors = []
        for path in (marker, file_path):
            try:
                path.unlink(missing_ok=True)
            except OSError as cleanup_exc:
                cleanup_errors.append(f'Could not remove {path}: {cleanup_exc}')
        message = f'Failed to decompress {file_path}: {exc}. '
        message += (
            ' '.join(cleanup_errors) if cleanup_errors else 'Archive removed so the next run can download it again.'
        )
        if on_error == 'raise':
            raise RuntimeError(message) from exc
        warnings.warn(message, RuntimeWarning, stacklevel=2)


def Dl(
    F: str,
    S: iB_session,
    on_error='warn',
    overwrite=False,
    subdir='research-ws-imod',
    decompress: bool = True,
    Pa_base: str | Path = Path('G:/'),
    retries: int = 3,
):
    """
    Downloads an iBridges file/folder, e.g.: Dl('models/NBr/code/snakemake/log', S, overwrite=True)

    Successful archives are retained with a .extracted completion marker. With
    overwrite=False, existing downloads and completed extractions are skipped.
    Failed extraction removes the archive for retry on the next download.
    Transient iRODS network errors are retried up to `retries` times with exponential backoff.
    """

    Pa_Rmt = iPa(S, '~') / subdir / F
    Pa_Loc = Path(Pa_base) / F

    if _retry_network(Pa_Rmt.dataobject_exists, f'checking {F}', retries=retries):
        if not Pa_Loc.parent.exists():
            Pa_Loc.parent.mkdir(parents=True, exist_ok=True)
        print('1/1', Pa_Loc)
        if overwrite or not Pa_Loc.exists():
            _retry_network(
                lambda: download(Pa_Rmt, Pa_Loc, overwrite=overwrite, on_error=on_error),
                f'downloading {F}',
                retries=retries,
            )
        else:
            print(f'Skipping existing file: {Pa_Loc}')

    elif _retry_network(Pa_Rmt.collection_exists, f'checking {F}', retries=retries):
        Dest = Pa_Loc.parent
        if not Dest.exists():
            Dest.mkdir(parents=True, exist_ok=True)

        sprint(f'Downloading folder:\n{Pa_Rmt} -> {Pa_Loc}')
        _retry_network(
            lambda: download(Pa_Rmt, Dest, overwrite=overwrite, on_error=on_error),
            f'downloading {F}',
            retries=retries,
        )
    else:
        sprint(f'{warn}Remote path not found: {Pa_Rmt}')
        return

    # Post-process: Decompress .tar.gz files
    if decompress and Pa_Loc.exists():

        def decompress_and_clean(file_path):
            if str(file_path).endswith('.tar.gz'):
                extract_archive(file_path, overwrite=overwrite, on_error=on_error)

        if Pa_Loc.is_file():
            decompress_and_clean(Pa_Loc)
        elif Pa_Loc.is_dir():
            for root, _, files in Pa_Loc.walk():
                for file in files:
                    decompress_and_clean(Path(root) / file)
    sprint(Sep_2, indent=1)


def Upl_Sim_Out(
    MdlN,
    l_Fi_MSW: list[str] | None = ['*tot_svat_dtgw.csv'],
    l_Fi_MF6: list[str] | None = ['*.lst'],
    overwrite: bool = False,
):
    """
    To be used after RunMng has finished running a Smk file.
    Uploads:
    - PoPed Out folder
    - Smk related files (log, temp files, DAG)
    - l_Fi_MSW files based on M.Pa.MSW
    - l_Fi_MF6 files based on M.Pa.MF6
    Existing remote files are replaced only when overwrite=True.
    """

    sprint(Sep)
    sprint(f'--- Upl_Sim_Out({MdlN}) ... ', style=green)
    S = iB_session()

    M = Mdl_N(MdlN)

    for Pa_root, l_patterns in ((M.Pa.MSW, l_Fi_MSW), (M.Pa.MF6, l_Fi_MF6)):
        for pattern in l_patterns or []:
            for Pa_Fi in Pa_root.rglob(pattern):
                Pa_base, F = _split_models_path(Pa_Fi)
                Upl(F.as_posix(), S, overwrite=overwrite, Pa_base=Pa_base)

    # PoP files
    sprint(' -- Uploading PoP Out files ...', set_time=True, end='')
    Upl(f'models/{M.alias}/PoP/Out/{MdlN}', S, overwrite=overwrite)  # PoP Out (most important)
    Upl(f'models/{M.alias}/PoP/In', S, overwrite=overwrite)  # PoP Out (most important)
    sprint('🟢', print_time=True)

    # Smk files
    sprint(' -- Uploading Smk files ...', set_time=True, end='')
    Upl(f'models/{M.alias}/code/snakemake/log', S, overwrite=overwrite)
    Upl(f'models/{M.alias}/code/snakemake/DAG', S, overwrite=overwrite)
    Upl(f'models/{M.alias}/code/snakemake/temp', S, overwrite=overwrite)
    sprint('🟢', print_time=True)

    sprint(Sep)


def Upl_Scn_Out(l_ScN: list[str], MdlN: str, l_extra: list[str] | None = None):
    """
    Uploads the PoPed scenario Out folders (PoP/Out/<ScN>, incl. the Diff TIFs) and optional extra folders/files.
    MdlN only supplies the model alias (any member). l_extra: paths relative to Pa_WS, e.g. the QGIS folder.
    """
    sprint(Sep)
    sprint(f'--- Upl_Scn_Out({l_ScN}) ... ', style=green)
    S = iB_session()
    M = Mdl_N(MdlN)

    sprint(' -- Uploading PoP Out files per scenario ...', set_time=True)
    for ScN in l_ScN:
        Upl(f'models/{M.alias}/PoP/Out/{ScN}', S, overwrite=True)
    Upl(f'models/{M.alias}/PoP/In', S, overwrite=True)
    sprint('🟢', print_time=True)

    for F in l_extra or []:
        sprint(f' -- Uploading {F} ...', set_time=True)
        Upl(F, S, overwrite=True)
        sprint('🟢', print_time=True)

    sprint(Sep)


def Dl_Sim_Out(
    MdlN: str | list[str],
    *MdlNs: str,
    l_Fi_MSW: list[str] | None = ['*tot_svat_dtgw.csv'],
    l_Fi_MF6: list[str] | None = ['*.lst'],
    overwrite: bool = False,
    drive: str | Literal[False] | None = 'G:',
):
    """
    Downloads PoPed Out, Smk related files, and matching MSW/MF6 files for one or more MdlNs.

    Accepts a list, multiple positional model names, or comma-separated names.
    MSW/MF6 patterns are matched recursively against filenames in their remote collections.
    Existing local files are replaced only when overwrite=True.
    Downloads default to drive G:. Set drive=None or drive=False to retain the existing destination drives.
    """

    l_MdlN = [MdlN] if isinstance(MdlN, str) else list(MdlN)
    l_MdlN.extend(MdlNs)
    l_MdlN = [name.strip() for model in l_MdlN for name in model.split(',') if name.strip()]

    for i in l_MdlN:
        sprint(Sep)
        sprint(f'--- Dl_MdlN_PoP_Out({i}) ... ', style=green)

        S = iB_session()
        M = Mdl_N(i)
        Pa_download_base = Path(f'{drive}{os.sep}') if drive else Path('G:/')

        Pa_Rmt_base = iPa(S, '~') / 'research-ws-imod'
        for Pa_root, l_patterns in ((M.Pa.MSW, l_Fi_MSW), (M.Pa.MF6, l_Fi_MF6)):
            Pa_base, F_root = _split_models_path(Pa_root)
            if drive:
                Pa_base = Pa_download_base
            Pa_Rmt_root = Pa_Rmt_base / F_root.as_posix()
            if not Pa_Rmt_root.collection_exists():
                continue
            for Pa_Rmt in Pa_Rmt_root.walk(include_base_collection=False):
                if Pa_Rmt.dataobject_exists() and any(fnmatch(Pa_Rmt.name, pattern) for pattern in (l_patterns or [])):
                    Dl(Pa_Rmt.relative_to(Pa_Rmt_base).as_posix(), S, overwrite=overwrite, Pa_base=Pa_base)

        # PoP files
        sprint(' -- Downloading PoP Out files ...', set_time=True)
        Dl(f'models/{M.alias}/PoP/Out/{i}', S, overwrite=overwrite, Pa_base=Pa_download_base)
        Dl(f'models/{M.alias}/PoP/In', S, overwrite=overwrite, Pa_base=Pa_download_base)
        sprint(' -- 🟢', print_time=True)

        # Smk files
        sprint(' -- Downloading Smk files ...', set_time=True)
        Dl(f'models/{M.alias}/code/snakemake/log', S, overwrite=overwrite, Pa_base=Pa_download_base)
        Dl(f'models/{M.alias}/code/snakemake/DAG', S, overwrite=overwrite, Pa_base=Pa_download_base)
        Dl(f'models/{M.alias}/code/snakemake/temp', S, overwrite=overwrite, Pa_base=Pa_download_base)
        sprint(' -- 🟢', print_time=True)
        sprint(Sep)
