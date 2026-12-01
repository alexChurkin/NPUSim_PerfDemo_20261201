"""Run a simulator process group with conservative desktop resource limits."""
import ctypes
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    limit = int(os.environ.get('DEMO_MAX_RSS_MB', '12288')) * 1024
    reserve = int(os.environ.get('DEMO_RESERVE_MB', '1536')) * 1024
    deadline = time.monotonic() + int(os.environ.get('DEMO_TIMEOUT_SECONDS', '900'))
    if not sys.argv[1:] or limit <= 0 or reserve <= 0:
        raise SystemExit('Supply a command and positive memory limits')
    cpus = sorted(os.sched_getaffinity(0))[:2]
    os.sched_setaffinity(0, cpus)
    # Adopt orphaned grandchildren, including simulator sessions created with setsid.
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Cannot enable child subreaper")
    child = subprocess.Popen(sys.argv[1:], start_new_session=True)
    peak = 0

    def descendants():
        processes = {}
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():
                continue
            try:
                fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
                processes[int(proc.name)] = (int(fields[1]), proc)
            except (OSError, ValueError, IndexError):
                continue
        owned = {os.getpid()}
        while True:
            found = {pid for pid, (ppid, _) in processes.items() if ppid in owned}
            if found <= owned:
                break
            owned |= found
        return [processes[pid][1] for pid in owned if pid != os.getpid() and pid in processes]

    def stop(signum, frame):
        for proc in reversed(descendants()):
            try:
                os.kill(int(proc.name), signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    print(f'Resource guard: CPUs {cpus}, RSS limit {limit // 1024} MiB, '
          f'available memory reserve {reserve // 1024} MiB', flush=True)
    try:
        while child.poll() is None:
            rss = 0
            for proc in descendants():
                try:
                    rss += int((proc / 'statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE') // 1024
                except (OSError, ValueError, IndexError):
                    continue
            peak = max(peak, rss)
            available = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:'))
            reason = ('RSS limit' if rss > limit else 'memory reserve' if available < reserve
                      else 'timeout' if time.monotonic() > deadline else None)
            if reason:
                print(f'Resource guard stopped process group: {reason}; RSS {rss // 1024} MiB', flush=True)
                stop(None, None)
                child.wait()
                return 124 if reason == 'timeout' else 137
            time.sleep(0.1)
        return child.returncode if child.returncode >= 0 else 128 - child.returncode
    finally:
        stop(None, None)
        print(f'Resource guard: peak aggregate RSS {peak // 1024} MiB', flush=True)


if __name__ == '__main__':
    sys.exit(main())
