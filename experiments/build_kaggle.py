"""Build a private, offline Kaggle script from the local Python sources."""
import json
import sys
from pathlib import Path

modal = sys.argv[2:] == ["--modal"]
constrained = sys.argv[2:] == ["--constrained"]
gaussian = sys.argv[2:] == ["--gaussian"]
multiscale = sys.argv[2:] == ["--multiscale"]
hybrid = sys.argv[2:] == ["--hybrid"]
realistic = hybrid or multiscale or gaussian or sys.argv[2:] == ["--realistic"]
if len(sys.argv) != 2 and not (modal or constrained or realistic):
    raise SystemExit("Usage: python experiments/build_kaggle.py KAGGLE_USERNAME [--modal|--constrained|--realistic|--gaussian|--multiscale|--hybrid]")
root = Path(__file__).resolve().parents[1]
out = root / "runs/kaggle-upload"
out.mkdir(parents=True, exist_ok=True)
files = [*(root / "src/poroelasticity").rglob("*.py"),
         root / "experiments/train_pi_deeponet.py", root / "experiments/benchmark.py",
         root / "experiments/train_modal.py", root / "experiments/train_constrained.py"]
if realistic:
    files.append(root / "experiments/benchmark_realistic.py")
if multiscale or hybrid:
    files.append(root / "experiments/train_multiscale.py")
if hybrid:
    files.append(root / "experiments/train_hybrid.py")
sources = {p.relative_to(root).as_posix(): p.read_text(encoding="utf8") for p in files}
runner = """
import os, sys, subprocess, time, json
from pathlib import Path

for name, content in sources.items():
    path = Path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding='utf8')
os.environ['PYTHONPATH'] = str(Path('src').resolve())
subprocess.run([sys.executable, '-c', 'import tensorflow as tf; assert tf.config.list_physical_devices("GPU"), "GPU required"; print(tf.__version__)'], check=True)
start = time.perf_counter()
"""
if realistic:
    trainer = "train_multiscale.py" if multiscale else "train_constrained.py"
    if hybrid:
        trainer = "train_hybrid.py"
        runner += """
import shutil
found = set()
for path in Path('/kaggle/input').rglob('best.weights.h5'):
    parent = path.parent
    config = json.loads((parent/'config.json').read_text())
    if config['spatial_modes'] != [1, 3, 5, 7, 9]:
        raise ValueError('Unexpected training spectrum')
    name = 'kaggle-v6' if config.get('model') == 'multiscale' else 'kaggle-v5'
    target = Path('results') / name
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, target/path.name)
    if name == 'kaggle-v5':
        shutil.copyfile(parent/'transforms.npz', target/'transforms.npz')
    found.add(name)
assert len(found)==2, found
"""
    flags = [] if multiscale or hybrid else ["--gaussian" if gaussian else "--realistic"]
    runner += f"""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
subprocess.run([sys.executable, '-u', 'experiments/{trainer}', 'full',
                '--require-gpu', *{flags!r}], check=True)
Path('full/training_seconds.txt').write_text(str(time.perf_counter() - start))
result = subprocess.run([sys.executable, '-u', 'experiments/benchmark_realistic.py', 'full'])
if result.returncode:
    Path('full/benchmark_failed.txt').write_text(str(result.returncode))
    print("Benchmark failed. Training checkpoint preserved.")
"""
elif constrained:
    runner += """
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
subprocess.run([sys.executable, '-u', 'experiments/train_constrained.py', 'full', '--require-gpu'], check=True)
Path('full/training_seconds.txt').write_text(str(time.perf_counter() - start))
subprocess.run([sys.executable, '-u', 'experiments/benchmark.py', 'full'], check=True)
"""
elif modal:
    runner += """
subprocess.run([sys.executable, '-u', 'experiments/train_modal.py', 'full', '--require-gpu'], check=True)
Path('full/training_seconds.txt').write_text(str(time.perf_counter() - start))
subprocess.run([sys.executable, '-u', 'experiments/benchmark.py', 'full', '--modal'], check=True)
"""
else:
    runner += """
subprocess.run([sys.executable, '-u', 'experiments/train_pi_deeponet.py',
                '--epochs', '100000', '--num-functions', '16', '--points-per-function', '16',
                '--checkpoint-every', '1000', '--log-every', '100', '--output-dir', 'full'], check=True)
Path('full/training_seconds.txt').write_text(str(time.perf_counter() - start))
subprocess.run([sys.executable, '-u', 'experiments/benchmark.py', 'full'], check=True)
"""
(out / "biot.py").write_text("sources = " + ascii(sources) + "\n" + runner)
title = "Biot Modal GPU Benchmark" if modal else "Biot MIONet GPU Benchmark"
if constrained:
    title = "Biot Constrained MIONet GPU"
if realistic:
    title = "Biot Realistic MIONet GPU"
if gaussian:
    title = "Biot Gaussian MIONet GPU"
if multiscale:
    title = "Biot Multiscale MIONet GPU"
dependencies = []
if hybrid:
    title = "Biot Hybrid MIONet GPU"
    dependencies = [f"{sys.argv[1]}/biot-{name}-mionet-gpu" for name in ("gaussian", "multiscale")]
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{sys.argv[1]}/{title.lower().replace(' ', '-')}", "title": title,
    "code_file": "biot.py", "language": "python", "kernel_type": "script",
    "is_private": True, "enable_gpu": True, "enable_internet": False,
    "dataset_sources": [], "competition_sources": [], "kernel_sources": dependencies
}, indent=2))
