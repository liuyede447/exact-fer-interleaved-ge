"""Process limits and atomic CSV checkpoints for the serial research sweeps."""
import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import psutil

MIB = 2**20


def check_headroom():
    available = psutil.virtual_memory().available // MIB
    if available < 768:
        print(f"Paused with {available} MiB of available RAM. Rerun to resume from the CSV.", flush=True)
        raise SystemExit(75)


def limit_process():
    """One process with a 192 MiB committed-memory limit on Windows."""
    check_headroom()
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    process = psutil.Process()
    if os.name == "nt":
        import win32api
        import win32job

        job = win32job.CreateJobObject(None, "Local\\hamming-research-sweep")
        if win32job.QueryInformationJobObject(job, win32job.JobObjectBasicAccountingInformation)["ActiveProcesses"]:
            raise SystemExit("Another protected sweep is running.")
        limits = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
        limits["BasicLimitInformation"]["LimitFlags"] = (
            win32job.JOB_OBJECT_LIMIT_PROCESS_MEMORY | win32job.JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        )
        limits["BasicLimitInformation"]["ActiveProcessLimit"] = 1
        limits["ProcessMemoryLimit"] = 192 * MIB
        win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, limits)
        win32job.AssignProcessToJobObject(job, win32api.GetCurrentProcess())
        process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        return job
    process.nice(10)
    return None


def checkpoint(path, fields, rows):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, newline="", delete=False) as fh:
        pending = Path(fh.name)
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        fh.flush()
        os.fsync(fh.fileno())
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
