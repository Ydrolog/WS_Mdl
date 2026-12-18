"""
PoP_multi.py - PoP for KNMI'23 scenarios (members pooled)

Steps (always run in this order, whatever order you type them in):
    hd            Pooled statistics per scenario (AVG, yearly, yearly percentiles, GXG, percentiles, monthly, daily)
                  -> PoP/Out/<ScN>/
    daily_export  Daily heads of layer 1 per member
                  -> PoP/Out/<ScN>/GW_HD_Daily/L1/
    download_ref  Download the reference scenario from Yoda (only needed on a future-scenario VM)
    diff          Diff = future scenario minus reference scenario -> next to the future scenario files
    upload        Upload PoP/Out/<ScN> (incl. Diff files) of the local scenarios to Yoda

Arguments:
    --scn ScN=Member1,Member2,...   scenario on this VM and its members; repeat for more scenarios (required)
    --steps step1,step2,...         which steps to run (required); see above
    --ref ScN                       reference scenario (default Historic). If it is one of --scn, no diff is made.
    --layers all | 1,3,5            layers (default all)
    --skip-years N                  first N years of EVERY member left out (default 0). Same value on all VMs!
    --start-year / --end-year       default from_INI (per scenario taken from the first member's INI)
    --daily                         also the daily climatology (c_HD_Bin_Daily)
    --dry-run                       only print what would be done

Examples (from the pixi shell; PowerShell):
    REF VM:
        python -u PoP_multi.py --scn Historic=NBr128,NBr129,NBr130 --steps hd,upload 2>&1 | Tee-Object log_PoP.txt
    Future-scenario VM, first pass:
        python -u PoP_multi.py --scn Hd_2050=NBr131,NBr132,NBr133 --steps hd,upload 2>&1 | Tee-Object log_PoP.txt
    Future-scenario VM, second pass (AFTER the REF VM has finished uploading):
        python -u PoP_multi.py --scn Hd_2050=NBr131,NBr132,NBr133 --steps download_ref,diff,upload 2>&1 | Tee-Object log_PoP_diff.txt
    Daily export only (on BOTH VMs, each with its own --scn; no diff needed):
        python -u PoP_multi.py --scn Historic=NBr128,NBr129,NBr130 --steps daily_export,upload 2>&1 | Tee-Object log_daily.txt
"""

import argparse
import sys

sys.stdout.reconfigure(encoding='utf-8', line_buffering=True, write_through=True)
sys.stderr.reconfigure(encoding='utf-8', line_buffering=True, write_through=True)

STEP_ORDER = ['hd', 'daily_export', 'download_ref', 'diff', 'upload']


# =====================================================================================================================
# Arguments
# =====================================================================================================================
def _scn(text):
    """'Hd_2050=NBr131,NBr132,NBr133' -> ('Hd_2050', ['NBr131', 'NBr132', 'NBr133'])"""
    if '=' not in text:
        raise argparse.ArgumentTypeError(f"--scn must look like ScN=Member1,Member2 (got '{text}')")
    ScN, members = text.split('=', 1)
    l_MdlN = [m.strip() for m in members.split(',') if m.strip()]
    if not ScN.strip() or not l_MdlN:
        raise argparse.ArgumentTypeError(f"--scn needs a scenario name and at least 1 member (got '{text}')")
    return ScN.strip(), l_MdlN


def _steps(text):
    l_step = [s.strip() for s in text.split(',') if s.strip()]
    unknown = [s for s in l_step if s not in STEP_ORDER]
    if unknown:
        raise argparse.ArgumentTypeError(f'unknown step(s) {unknown}; choose from {STEP_ORDER}')
    return [s for s in STEP_ORDER if s in l_step]  # fixed order


def _layers(text):
    if text.strip().lower() == 'all':
        return 'all'
    try:
        return [int(L) for L in text.split(',') if L.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"--layers must be 'all' or e.g. 1,3,5 (got '{text}')")

def _year(text):
    return text if text == 'from_INI' else int(text)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="PoP for KNMI'23 scenarios (members pooled). See the docstring for examples.",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scn', type=_scn, action='append', required=True, metavar='ScN=M1,M2,...',
                   help='scenario on this VM and its members; repeat for more scenarios')
    p.add_argument('--steps', type=_steps, required=True, metavar='STEP,STEP',
                   help=f'steps to run, comma separated: {", ".join(STEP_ORDER)}')
    p.add_argument('--ref', default='Historic', help='reference scenario (default: Historic)')
    p.add_argument('--layers', type=_layers, default='all', help="'all' (default) or e.g. 1,3,5")
    p.add_argument('--skip-years', type=int, default=0, help='spin-up years left out of every member (default 0)')
    p.add_argument('--start-year', type=_year, default='from_INI')
    p.add_argument('--end-year', type=_year, default='from_INI')
    p.add_argument('--daily', action='store_true', help='also the daily climatology (c_HD_Bin_Daily)')
    p.add_argument('--dry-run', action='store_true', help='only print what would be done')
    a = p.parse_args(argv)

    a.local = dict(a.scn)  # ScN -> members
    if len(a.local) < len(a.scn):
        p.error('the same scenario is given twice with --scn')
    a.fut = [ScN for ScN in a.local if ScN != a.ref]
    if 'diff' in a.steps and not a.fut:
        p.error(f"step 'diff' needs a future scenario in --scn (only the reference '{a.ref}' is given)")
    return a


# =====================================================================================================================
# Steps
# =====================================================================================================================
def run_hd(a, ScN, l_MdlN):
    from WS_Mdl.imod.pop.hd_multi import (
        c_HD_Bin_AVGs,
        c_HD_Bin_Daily,
        c_HD_Bin_GXGs,
        c_HD_Bin_Monthly,
        c_HD_Bin_Pctls,
        c_HD_Bin_Yearly,
        c_HD_Yearly_Pctls,
    )

    kw = dict(ScN=ScN, l_Ls=a.layers, start_year=a.start_year, end_year=a.end_year, skip_years=a.skip_years)
    c_HD_Bin_AVGs(l_MdlN, **kw)  # AVG, summer and winter over the whole period
    c_HD_Bin_Yearly(l_MdlN, **kw)  # mean head per year and member (year, summer, winter)
    c_HD_Yearly_Pctls(ScN, l_MdlN[0], l_Ls=a.layers)  # percentiles over those yearly means (reads the TIFs above)
    c_HD_Bin_GXGs(l_MdlN, **kw)
    c_HD_Bin_Pctls(l_MdlN, **kw)
    c_HD_Bin_Monthly(l_MdlN, **kw)
    if a.daily:
        c_HD_Bin_Daily(l_MdlN, **kw)


def main(argv=None):
    a = parse_args(argv)
    MdlN_any = next(iter(a.local.values()))[0]  # any local member, only supplies paths/alias

    print('===== PoP_multi =====')
    scns = '; '.join(S + ' (' + ', '.join(m) + ')' for S, m in a.local.items())
    print(f'  scenarios here : {scns}')
    print(f'  reference      : {a.ref}' + ('  (local: no diff here)' if a.ref in a.local else ''))
    print(f'  steps          : {", ".join(a.steps)}')
    print(f'  layers {a.layers}, skip_years {a.skip_years}, years {a.start_year}-{a.end_year}, daily {a.daily}')
    if a.dry_run:
        print('  --dry-run: nothing is done')
        return

    import types

    sys.modules.setdefault('primod', types.ModuleType('primod'))  # temporary stub

    if 'hd' in a.steps:
        for ScN, l_MdlN in a.local.items():
            print(f'===== hd_multi: {ScN} ({", ".join(l_MdlN)}) =====')
            run_hd(a, ScN, l_MdlN)

    if 'daily_export' in a.steps:
        from hd_daily import c_HD_Daily_Export  # hd_daily.py next to this script

        for ScN, l_MdlN in a.local.items():
            print(f'===== daily_export: {ScN} ({", ".join(l_MdlN)}) =====')
            c_HD_Daily_Export(l_MdlN, ScN=ScN, start_year=a.start_year, end_year=a.end_year,
                              skip_years=a.skip_years)

    if 'download_ref' in a.steps:
        if a.ref in a.local:
            print(f'===== download {a.ref}: skipped, the reference is on this VM =====')
        else:
            from WS_Mdl.core.mdl import Mdl_N
            from WS_Mdl.io.ibridges import Dl, iB_session

            print(f'===== download {a.ref} from Yoda =====')
            Dl(f'models/{Mdl_N(MdlN_any).alias}/PoP/Out/{a.ref}', iB_session(), overwrite=False)

    if 'diff' in a.steps:
        from WS_Mdl.imod.pop.diff_multi import Diff_PoP_ScN

        for ScN in a.fut:
            print(f'===== diff_multi: {ScN} minus {a.ref} =====')
            Diff_PoP_ScN(ScN, a.ref, a.local[ScN][0])

    if 'upload' in a.steps:
        from WS_Mdl.io.ibridges import Upl_Scn_Out

        print(f'===== upload {", ".join(a.local)} to Yoda =====')
        Upl_Scn_Out(list(a.local), MdlN_any)

    print('🟢🟢🟢 PoP_multi finished')


if __name__ == '__main__':
    main()