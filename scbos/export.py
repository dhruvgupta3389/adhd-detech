"""Encrypted export of session folders (AES-256 7z, file names hidden too).

usage: python export.py DEST_DIR SESSION_DIR [SESSION_DIR ...]   (asks for the password)
The archive is re-opened and tested with the password before anything is deleted.
"""
import getpass
import shutil
import sys
from datetime import datetime
from pathlib import Path

import py7zr

MIN_PASSWORD = 10


def export(sessions, dest, password, delete_after=False):
    if len(password) < MIN_PASSWORD:
        raise ValueError(f"password must be at least {MIN_PASSWORD} characters")
    sessions = [Path(s) for s in sessions]
    if not sessions:
        raise ValueError("no sessions selected")
    archive = Path(dest) / f"scbos_export_{datetime.now():%Y%m%d-%H%M%S}.7z"
    with py7zr.SevenZipFile(archive, "w", password=password, header_encryption=True) as z:
        for s in sessions:
            z.writeall(s, arcname=s.name)
    # verify: must open with the password and every file must check out
    with py7zr.SevenZipFile(archive, "r", password=password) as z:
        names = z.getnames()
        if z.testzip() is not None:
            raise RuntimeError("archive verification failed - nothing deleted")
    missing = [s.name for s in sessions if not any(n == s.name or n.startswith(s.name + "/") for n in names)]
    if missing:
        raise RuntimeError(f"sessions missing from archive: {missing} - nothing deleted")
    if delete_after:
        for s in sessions:
            shutil.rmtree(s)
    return archive


if __name__ == "__main__":
    pw = getpass.getpass("export password: ")
    if pw != getpass.getpass("repeat password: "):
        sys.exit("passwords differ")
    print(export(sys.argv[2:], sys.argv[1], pw))
