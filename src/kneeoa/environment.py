"""Record a private environment snapshot for each method script invocation."""
import json
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import distributions

from kneeoa.config import ROOT, RUNS


def record(device, arguments):
    import torch

    torch.ones(1, device=device).sum().item()
    gpu = torch.cuda.get_device_name(device) if device.startswith('cuda') else None
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit = None
    info = dict(commit=commit, python=sys.version, executable=sys.executable,
                device=device, gpu=gpu, cuda=torch.version.cuda, args=arguments,
                packages={p.name: p.version for p in distributions()})
    directory = RUNS / 'environment'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ.json')
    with path.open('x') as stream:
        json.dump(info, stream, indent=2, sort_keys=True)
    print('Environment:', path, commit, torch.__version__, gpu or device)


if __name__ == '__main__':
    record(sys.argv[1], sys.argv[2:])
