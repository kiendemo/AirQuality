# Run a baseline model in BasicTS framework.
# pylint: disable=wrong-import-position
import os
import sys
from argparse import ArgumentParser

sys.path.append(os.path.abspath(__file__ + '/../..'))
os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch

import basicts
from easytorch.config.utils import import_config

# import torch._dynamo

# torch.set_float32_matmul_precision('high')
# torch._dynamo.config.accumulated_cache_size_limit = 256
# torch._dynamo.config.cache_size_limit = 256  # 或更高
# torch._dynamo.config.capture_scalar_outputs = True
# torch._dynamo.config.optimize_ddp = False


torch.set_num_threads(4) # aviod high cpu avg usage

# Disable anomaly detection for faster training (enable only for deep debugging)
# torch.autograd.set_detect_anomaly(True)
# print("[DEBUG] Anomaly detection enabled for NaN debugging")

def parse_args():
    parser = ArgumentParser(description='Run time series forecasting model in BasicTS framework!')
    parser.add_argument('-c', '--cfg', default='/baselines/STID/PEMS04.py', help='training config')
    parser.add_argument('-g', '--gpus', default='0', help='visible gpus')
    parser.add_argument(
        '--cfg-options',
        nargs='*',
        default=[],
        help="Override config options, e.g. MODEL.PARAM.d_model=64 MODEL.PARAM.physics_weight=0.1",
    )
    return parser.parse_args()


def _parse_value(s: str):
    sl = s.strip().lower()
    if sl in ('true', 'false'):
        return sl == 'true'
    # int
    try:
        if s.strip().isdigit() or (s.strip().startswith('-') and s.strip()[1:].isdigit()):
            return int(s.strip())
    except Exception:
        pass
    # float
    try:
        return float(s)
    except Exception:
        return s


def _normalize_key_path(path: str) -> str:
    # allow users to pass model.param.xxx or MODEL.PARAM.xxx
    parts = path.split('.')
    up = []
    for p in parts:
        if p.lower() in {'model', 'train', 'dataset', 'scaler', 'val', 'test', 'eval', 'env', 'metrics'}:
            up.append(p.upper())
        elif p.lower() in {'param', 'data', 'optim', 'lr_scheduler'}:
            up.append(p.upper())
        else:
            up.append(p)
    return '.'.join(up)


def _set_by_dotted_path(cfg, dotted: str, value):
    parts = dotted.split('.')
    cur = cfg
    for k in parts[:-1]:
        if isinstance(cur, dict):
            cur = cur[k]
        else:
            cur = getattr(cur, k)
    last = parts[-1]
    if isinstance(cur, dict):
        cur[last] = value
    else:
        setattr(cur, last, value)

def main():
    args = parse_args()
    if args.cfg_options:
        cfg = import_config(args.cfg, verbose=True)
        for opt in args.cfg_options:
            if '=' not in opt:
                raise ValueError(f"Invalid cfg option '{opt}'. Use KEY=VALUE.")
            k, v = opt.split('=', 1)
            k = _normalize_key_path(k)
            v = _parse_value(v)
            _set_by_dotted_path(cfg, k, v)
        basicts.launch_training(cfg, args.gpus, node_rank=0)
    else:
        basicts.launch_training(args.cfg, args.gpus, node_rank=0)


if __name__ == '__main__':
    main()
