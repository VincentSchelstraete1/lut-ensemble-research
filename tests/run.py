"""Run every test class in its own process, a few at a time. Usage: python tests/run.py [-j 3]

Each process uses 4 threads, because that is part of the repeatability contract.
"""
import argparse
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLOW_FIRST = ('RtlLargeBaseline', 'RtlSmallBaselines', 'PhysicalPruning', 'Device', 'Tables', 'HybridOriginals', 'StudyRegression',
              'ResumeNeuraLUT', 'QueueInterrupted')


def run(name):
    start = time.monotonic()
    p = subprocess.run([sys.executable, '-W', 'ignore', '-m', 'unittest', name], cwd=HERE,
                       capture_output=True, text=True)
    return name, p, time.monotonic() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-j', type=int, default=3, help='processes at once')
    parser.add_argument('-k', default='', help='only classes whose name contains this')
    args = parser.parse_args()
    names = [f'{p.stem}.{c}' for p in sorted(HERE.glob('test_*.py'))
             for c in re.findall(r'^class (\w+)\(.*(?:TestCase|Workspace)\):', p.read_text(), re.M)]
    names = [n for n in names if args.k in n and not n.endswith('.Workspace')]
    names.sort(key=lambda n: n.split('.')[1] not in SLOW_FIRST)   # shorter total time
    failed = total = 0
    with ThreadPoolExecutor(args.j) as pool:
        for name, p, seconds in pool.map(run, names):
            ran = re.search(r'Ran (\d+) test', p.stderr)
            total += int(ran.group(1)) if ran else 0
            last = p.stderr.strip().splitlines()[-1] if p.stderr.strip() else 'no output'
            print(f'{name:40s} {seconds:6.1f}s  {ran.group(0) if ran else "did not run"}: {last}', flush=True)
            if p.returncode or not ran or ran.group(1) == '0':
                failed += 1
                print(p.stdout[-2000:], p.stderr[-6000:])
    print(f'{total} tests in {len(names)} classes, {failed} classes failed')
    sys.exit(bool(failed or not names))


if __name__ == '__main__':
    main()
