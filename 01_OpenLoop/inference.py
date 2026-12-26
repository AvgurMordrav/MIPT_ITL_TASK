import argparse
import os
import threading
import pandas as pd
import gc
import gzip
import json
import math
import hashlib
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
import torch
from omegaconf import OmegaConf
from PIL import Image
from transformers import AutoTokenizer

root = Path(__file__).resolve().parent
repo = root.parent / 'DriveMoE'
sys.path.insert(0, str(repo))
from src.data.utils.normalization import Normalize
from src.model.DriveMoE.drivemoe import DriveMoE
from src.model.DrivePi0.drivepi0 import DrivePiZeroInference
from src.model.DrivePi0.processing import VLAProcessor

parser = argparse.ArgumentParser(description='Bench2Drive open-loop, batch=1')
parser.add_argument('--pi', type=Path, default=repo / 'ckpts/DrivePi0_Base_bf16.pt')
parser.add_argument('--moe', type=Path, default=repo / 'ckpts/DriveMoE_base_bf16.pt')
parser.add_argument('--tokenizer', default=str(repo / 'ckpts/paligemma-3b-pt-224'))
parser.add_argument('--statistics', type=Path, default=repo / 'config/statistics/b2d_statistics.json')
parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
parser.add_argument('--scene', action='append')
parser.add_argument('--stride', type=int, default=1)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--output', type=Path, default=root / 'Saved_information')
parser.add_argument('--horizon', type=int, default=20)
parser.add_argument('--pi-precision', default='bf16')
parser.add_argument('--moe-precision', default='bf16')
parser.add_argument('--limit', type=int, help='Число окон на модель для пробного запуска')
parser.add_argument('--first-target', type=int)
args = parser.parse_args()
if args.first_target is None:
    args.first_target = int(args.horizon == 20)
args.output /= f'h{args.horizon}'
device = torch.device(args.device)
print(f'Устройство {device}, горизонт {args.horizon}', flush=True)
models = {'DrivePi0': (DrivePiZeroInference, args.pi), 'DriveMoE': (DriveMoE, args.moe)}
horizon = args.horizon
dt = 0.1
scenes = sorted(p for p in (root / 'data').iterdir() if (p / 'anno').is_dir() and (not args.scene or p.name in args.scene))

def identity(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]

settings = dict(weights={label: identity(path) for label, (_, path) in models.items()},
                configs=[identity(repo / 'config/eval' / name / 'open_loop.yaml') for name in models],
                statistics=identity(args.statistics), tokenizer=str(Path(args.tokenizer).resolve()),
                horizon=horizon, timestep=dt, first_target=args.first_target, seed=args.seed,
                stride=args.stride, limit=args.limit or 0, device=str(device), batch=1,
                pi_precision=args.pi_precision, moe_precision=args.moe_precision,
                torch_version=str(torch.__version__))
args.output.mkdir(parents=True, exist_ok=True)
manifest = args.output / 'settings.json'
manifest.write_text(json.dumps(settings, indent=2))
norm = Normalize(str(args.statistics))
tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, padding_side='right', local_files_only=True)
columns = 'scene_id frame model batch latency_ms peak_cuda_mib sampled_mps_mib device dtype seed speed throttle brake steer gt_xy pred_xy raw_action camera_logits action_logits'.split()

def encode(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().float().cpu().tolist()
    return json.dumps(value, separators=(',', ':'))

def jobs():
    remaining = args.limit
    for scene in scenes:
        files = sorted((scene / 'anno').glob('*.json.gz'))
        indices = range(4, len(files)-horizon-args.first_target+1, args.stride)
        if args.limit:
            indices = indices[:remaining]
            remaining -= len(indices)
        if indices:
            yield scene, files, indices
        if args.limit and not remaining:
            break

def synchronize():
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps':
        torch.mps.synchronize()

class MemorySampler:
    def __init__(self):
        self.done = threading.Event()
        self.maximum = torch.mps.current_allocated_memory()
        self.worker = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.done.wait(0.01):
            self.maximum = max(self.maximum, torch.mps.current_allocated_memory())

    def finish(self):
        self.done.set()
        self.worker.join()
        return max(self.maximum, torch.mps.current_allocated_memory()) / 2**20

def read_frame(scene, camera, t):
    with Image.open(scene / 'camera' / ('rgb_' + camera) / f'{t:05}.jpg') as img:
        return torch.from_numpy(np.array(img.convert('RGB').resize((224, 224), Image.Resampling.BILINEAR))).permute(2, 0, 1)

def sample(scene, frames, t, moe):
    history = frames[t-4:t+1]
    origin = np.array(history[-1]['bounding_boxes'][0]['location'][:2])
    angles = np.array([a['theta'] - math.pi / 2 for a in history])
    c, s = math.cos(angles[-1]), math.sin(angles[-1])
    rotation = np.array([[c, -s], [s, c]])
    commands = np.array([[a['x_command_far'], a['y_command_far']] for a in history])
    nav = (commands - origin) @ rotation
    state = {'his_' + key: np.array([a[key] for a in history], dtype=np.float32)
             for key in ('speed', 'acceleration', 'angular_velocity')}
    state.update(his_theta=angles - angles[-1], x_command_far=nav[:, 0], y_command_far=nav[:, 1])
    images = [read_frame(scene, 'front', t), read_frame(scene, 'front', t-1)]
    if moe:
        images.extend(read_frame(scene, cam, t) for cam in ('front_left', 'front_right', 'back', 'back_left', 'back_right'))
    start = t + args.first_target
    gt = np.array([a['bounding_boxes'][0]['location'][:2] for a in frames[start:start+horizon]])
    return torch.stack(images)[None], state, (gt - origin) @ rotation

def inputs_for(model, processor, images, state, moe, dtype):
    batch = processor(text=['predict trajectory'], images=images)
    mask, vlm, proprio, action = model.build_causal_mask_and_position_ids(batch['attention_mask'], dtype)
    context_mask, action_mask = model.split_full_mask_into_submasks(mask)
    inputs = dict(input_ids=batch['input_ids'], pixel_values=batch['pixel_values'].to(dtype),
                  vlm_position_ids=vlm, proprio_position_ids=proprio, action_position_ids=action,
                  proprios=norm.prepare_state(state)[None].to(dtype),
                  image_text_proprio_mask=context_mask, action_mask=action_mask)
    if moe:
        inputs['waypoints'] = norm.prepare_nav_points(state)[None].to(dtype)
    return {k: v.to(device) for k, v in inputs.items()}

class MetalTimeEmbedding(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t, max_period=10000.0):
        half_dim = self.dim // 2
        scale = math.log(max_period) / (half_dim - 1)
        indices = torch.arange(half_dim, device=t.device, dtype=torch.float32).to(t.dtype)
        frequencies = torch.exp(indices * -scale)
        embedding = t[:, None] * frequencies[None, :]
        return torch.cat((embedding.sin(), embedding.cos()), dim=-1)

def evaluate(label, cls, path, scene, files, indices, dest):
    precision = (args.pi_precision if label == 'DrivePi0' else args.moe_precision)
    dtype = torch.bfloat16 if precision == 'bf16' else torch.float32
    print(f'{label}: точность {dtype}', flush=True)
    cfg = OmegaConf.load(repo / 'config/eval' / label / 'open_loop.yaml')
    cfg.horizon_steps = horizon
    cfg.device = str(device)
    cfg.pretrained_model_path = args.tokenizer
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        model = cls(cfg, use_ddp=False)
    finally:
        torch.set_default_dtype(previous)
    if device.type == 'mps' and dtype == torch.bfloat16:
        model.time_embedding = MetalTimeEmbedding(model.time_embedding.dim)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict({k.replace('_orig_mod.', ''): v for k, v in checkpoint['model'].items()}, strict=False)
    del checkpoint
    model.to(device=device, dtype=dtype).eval()
    processor = VLAProcessor(tokenizer, num_image_tokens=cfg.vision.config.num_image_tokens,
                             max_seq_len=cfg.max_seq_len, tokenizer_padding=cfg.tokenizer_padding)
    moe = label == 'DriveMoE'
    frames = []
    for file in files:
        with gzip.open(file) as source:
            frames.append(json.load(source))
    print(label, scene.name, flush=True)
    temporary = dest.with_suffix('.partial')
    records = []
    for count, t in enumerate(indices):
        images, state, gt = sample(scene, frames, t, moe)
        inputs = inputs_for(model, processor, images, state, moe, dtype)
        if count == 0:
            for _ in range(3):
                model.infer_action(**inputs)
        key = f'{args.seed}/{scene.name}/{t}'.encode()
        seed = int.from_bytes(hashlib.sha256(key).digest()[:4], 'big')
        torch.manual_seed(seed)
        synchronize()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        sampler = MemorySampler() if device.type == 'mps' else None
        if sampler:
            sampler.worker.start()
        try:
            start = time.perf_counter()
            result = model.infer_action(**inputs)
            synchronize()
            elapsed = (time.perf_counter() - start) * 1000
        finally:
            mps_peak = sampler.finish() if sampler else ''
        peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == 'cuda' else ''
        x, y = norm.infer_traj((result[0] if moe else result).float().cpu())
        annotation = frames[t]
        action, cameras, logits = result if moe else (result, None, [])
        records.append([scene.name, t, label, 1, elapsed, peak, mps_peak, device.type, str(dtype),
                         seed, annotation['speed'], annotation['throttle'], annotation['brake'],
                         annotation['steer'], encode(gt.tolist()), encode(list(zip(x.tolist(), y.tolist()))),
                         encode(action), encode(cameras), encode(torch.stack(logits)) if logits else '[]'])
        del result, inputs, action, cameras, logits
    pd.DataFrame(records, columns=columns).to_csv(temporary, index=False)
    temporary.replace(dest)
for scene, files, indices in jobs():
    for label in ('DriveMoE', 'DrivePi0'):
        cls, path = models[label]
        folder = args.output / label
        folder.mkdir(exist_ok=True)
        dest = folder / (scene.name + '.csv')
        with torch.no_grad():
            evaluate(label, cls, path, scene, files, indices, dest)
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        elif device.type == 'mps':
            torch.mps.empty_cache()
print('Сохранено в', args.output)
