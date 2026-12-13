#!/usr/bin/env python
import sys

from WS_Mdl.io import unlock


def main():
    if len(sys.argv) < 2:
        print(f'Usage: {sys.argv[0]} <MdlN1> [MdlN2] [MdlN3] ...')
        sys.exit(1)

    for MdlN in sys.argv[1:]:
        unlock(MdlN)


if __name__ == '__main__':
    main()
