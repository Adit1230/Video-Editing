
import os, sys, json, hashlib, shutil, subprocess, time, zipfile, urllib.request
from pathlib import Path
candidates = [p.parent for p in Path('/kaggle/input').rglob('launch.py') if (p.parent / 'run_extended.py').is_file()]
assert len(candidates) == 1, candidates
PROJECT = Path(os.environ.get('FZ_CODE','/tmp/fz_code')); shutil.copytree(candidates[0], PROJECT, dirs_exist_ok=True)
WORK = Path('/kaggle/working'); RUNS = WORK / 'runs'; RUNS.mkdir(exist_ok=True, parents=True)
BASE = Path('/tmp/video_editing_runtime'); BASE.mkdir(exist_ok=True)
ENV = os.environ.copy()
ENV.update(PYTHONNOUSERSITE='1', TOKENIZERS_PARALLELISM='false', HF_HOME=str(BASE / 'huggingface'),
           HF_HUB_DISABLE_TELEMETRY='1', UV_PYTHON_INSTALL_DIR=str(BASE / 'managed_python'),
           UV_CACHE_DIR=str(BASE / 'uv_cache'), CUDA_VISIBLE_DEVICES='0', PYTHONUNBUFFERED='1', SAM2_BUILD_CUDA='0')
ENV.pop('PYTHONPATH', None)
uv = BASE / 'bootstrap' / 'bin' / 'uv'
if not uv.exists():
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--target', str(BASE / 'bootstrap'), 'uv==0.6.17'], check=True)
venv = BASE / 'modern_venv'; python = venv / 'bin' / 'python'
if not python.exists():
    subprocess.run([str(uv), 'venv', '--python', '3.10.16', str(venv)], check=True, env=ENV)
    subprocess.run([str(uv), 'pip', 'install', '--python', str(python), '-r', str(PROJECT / 'requirements-modern.txt'),
                    '--index-url', 'https://pypi.org/simple', '--extra-index-url', 'https://download.pytorch.org/whl/cu121',
                    '--index-strategy', 'unsafe-best-match'], check=True, env=ENV)
    subprocess.run([str(uv), 'pip', 'install', '--python', str(python), '--no-deps', '-r',
                    str(PROJECT / 'requirements-segmentation.txt')], check=True, env=ENV)
subprocess.run([str(python), '-c', 'import torch,diffusers;print(torch.__version__,diffusers.__version__,torch.cuda.get_device_name(0))'],
               check=True, env=ENV)

assert (PROJECT/"temporal_blend.py").exists(), "Dataset not refreshed"

CLIPS={'flower': ('url', 'https://interactive-examples.mdn.mozilla.net/media/cc0-videos/flower.mp4', None, 0), 'bus': ('attribute', 'bus_gpu', 1, 0), 'cat': ('attribute', 'cat_tiger_leopard_grass', 1, 0), 'swan': ('attribute', 'swan_swarov', 1, 0), 'duck': ('attribute', 'duck_rubber', 1, 0), 'dog': ('attribute', 'gray_dog', 1, 0), 'bear': ('attribute', 'bear_tiger_lion_leopard', 1, 0), 'fox': ('attribute', 'fox_wolf_snow', 1, 0), 'squirrel': ('attribute', 'squirrel_carrot', 1, 0), 'rabbit_strawberry': ('attribute', 'rabbit_strawberry', 1, 0), 'sunflower': ('style', 'sunflower', 1, 0), 'lily': ('style', 'red_water_lily_opening', 20, 0), 'blackswan': ('style', 'blackswan', 2, 0), 'surf': ('style', 'surf', 1, 0), 'rabbit_watermelon': ('style', 'rabit', 3, 0), 'train': ('style', 'train', 4, 0)}

DATA = Path('/tmp/fz_data'); DATA.mkdir(exist_ok=True)
for z in ('attribute',):
    if not (DATA / z).exists():
        urllib.request.urlretrieve(f'https://github.com/ChenyangQiQi/FateZero/releases/download/v0.0.1/{z}.zip', DATA / f'{z}.zip')
        zipfile.ZipFile(DATA / f'{z}.zip').extractall(DATA / z)
VIDEOS = WORK / 'clips'; VIDEOS.mkdir(exist_ok=True)
def clip_path(name):
    kind, where, stride, start = CLIPS[name]
    target = VIDEOS / f'{name}.mp4'
    if target.exists():
        return target
    if kind == 'url':
        urllib.request.urlretrieve(where, target)
        return target
    folder = next(p for p in (DATA / kind).rglob(where) if p.is_dir())
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))[start::stride][:8]
    subprocess.run([str(python), '-c', f"""
import imageio.v2 as imageio, numpy as np
from PIL import Image
files = {[str(f) for f in files]!r}
with imageio.get_writer({str(target)!r}, fps=8, codec='libx264', quality=10, pixelformat='yuv420p', macro_block_size=None) as w:
    for f in files:
        im = Image.open(f).convert('RGB'); s = min(im.size)
        im = im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2)).resize((512, 512), Image.LANCZOS)
        w.append_data(np.asarray(im))
"""], check=True, env=ENV)
    return target
print(clip_path('bear'))
