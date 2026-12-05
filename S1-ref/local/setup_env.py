"""Create the project venv, install CUDA dependencies and fetch pinned YOLOX."""
import argparse
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
YOLOX_REPO = ROOT/'_deps'/'YOLOX'
YOLOX_COMMIT = '419778480ab6ec0590e5d3831b3afb3b46ab2aa3'


def setup(cuda):
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError('Run setup with 64-bit Python 3.10 (Windows: py -3.10 setup_env.py).')
    if shutil.which('git') is None:
        raise RuntimeError('Git must be on PATH to fetch YOLOX.')
    env_dir = ROOT/'.venv'
    env_python = env_dir/('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
    if not env_python.is_file():
        venv.EnvBuilder(with_pip=True).create(env_dir)
    version = subprocess.check_output(
        [str(env_python), '-c', 'import sys; print("%d.%d" % sys.version_info[:2])'],
        text=True,
    ).strip()
    if version != '3.10':
        raise RuntimeError(f'The .venv uses Python {version}. Create a Python 3.10 environment in a fresh checkout.')
    pip = [str(env_python), '-m', 'pip']
    subprocess.run(pip+['install', '--upgrade', 'pip'], check=True)
    subprocess.run(pip+['install', f'torch==2.8.0+{cuda}', f'torchvision==0.23.0+{cuda}',
                         '--index-url', f'https://download.pytorch.org/whl/{cuda}'], check=True)
    subprocess.run(pip+['install', '-r', str(ROOT/'requirements-local.txt')], check=True)
    subprocess.run(pip+['check'], check=True)
    YOLOX_REPO.parent.mkdir(exist_ok=True)
    if not YOLOX_REPO.exists():
        subprocess.run(['git', 'clone', '--depth', '1', '--branch', '0.3.0',
                        'https://github.com/Megvii-BaseDetection/YOLOX.git', str(YOLOX_REPO)], check=True)
    active = subprocess.check_output(
        ['git', '-C', str(YOLOX_REPO), 'rev-parse', 'HEAD'], text=True).strip()
    if active != YOLOX_COMMIT:
        raise RuntimeError(f'YOLOX commit differs from the original notebook: {active}')
    subprocess.run([str(env_python), str(ROOT/'run_local.py'), '--check-env'], check=True)
    print('Virtual environment ready:', env_python)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda', choices=('cu126', 'cu128', 'cu129'), default='cu128')
    setup(parser.parse_args().cuda)
