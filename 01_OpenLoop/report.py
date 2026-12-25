import argparse
import gzip
import numpy as np
import pandas as pd
import json
import math
import os
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description='Отчёт Bench2Drive по сохранённым прогнозам')
parser.add_argument('--input', type=Path, default=root / 'Saved_information/h10')
parser.add_argument('--output', type=Path)
parser.add_argument('--plot-trajectories', type=int, default=8)
parser.add_argument('--scene')
parser.add_argument('--frame', type=int)
args = parser.parse_args()
settings = json.loads((args.input / 'settings.json').read_text())
args.horizon = settings['horizon']
args.first_target = settings['first_target']
args.timestep = settings['timestep']
args.output = args.output or root / 'report' / args.input.name
os.environ.setdefault('MPLCONFIGDIR', str(Path('/tmp') / f'drivemoe-matplotlib-{os.getuid()}'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

models = ['DriveMoE', 'DrivePi0']
labels = {'DriveMoE': 'DriveMoE', 'DrivePi0': 'Driveπ0'}
files = [{p.stem: p for p in (args.input / model).glob('*.csv')} for model in models]
common = sorted(files[0])
windows = defaultdict(dict)
records = []
step_records = []
for scene in common:
    for model, paths in zip(models, files):
        data = pd.read_csv(paths[scene], keep_default_na=False)
        for row in data.to_dict('records'):
            frame = int(row['frame'])
            gt = np.array(json.loads(row['gt_xy']))
            pred = np.array(json.loads(row['pred_xy']))
            errors = np.linalg.norm(gt - pred, axis=1)
            windows[scene, frame][model] = {i + 1: (*gt[i], *pred[i]) for i in range(args.horizon)}
            records.append({**row, 'scenario': scene.split('_Town')[0],
                            'ade_m': errors.mean(), 'fde_m': errors[-1]})
            step_records.extend({'model': model, 'step': step, 'mean_error_m': error}
                                for step, error in enumerate(errors, 1))

args.output.mkdir(parents=True, exist_ok=True)
data = pd.DataFrame(records)
for column in ('latency_ms', 'peak_cuda_mib', 'sampled_mps_mib'):
    data[column] = pd.to_numeric(data[column])


def summarize(group_columns):
    groups = data.groupby(group_columns, sort=True)
    result = groups.agg(
        windows=('frame', 'size'), ade_m=('ade_m', 'mean'), fde_m=('fde_m', 'mean'),
        sampled_mps_mib=('sampled_mps_mib', 'max'), batch=('batch', 'first'),
        device=('device', 'first'), dtype=('dtype', 'first'),
        mean_ms=('latency_ms', 'mean'), median_ms=('latency_ms', 'median'),
        p95_ms=('latency_ms', lambda values: np.percentile(values, 95)),
        peak_cuda_mib=('peak_cuda_mib', 'max'),
    ).reset_index()
    if 'scene_id' not in group_columns:
        result.insert(len(group_columns), 'scenes', groups['scene_id'].nunique().to_numpy())
    return result


scene_rows = summarize(['scene_id', 'model'])
category_rows = summarize(['scenario', 'model'])
summary = summarize(['model'])
summary['horizon'] = args.horizon
summary['first_target'] = args.first_target
summary['dt_s'] = args.timestep
summary['last_time_s'] = (args.horizon - 1 + args.first_target) * args.timestep
summary['checkpoint'] = summary['model'].map(lambda model: Path(settings['weights'][model][0]).name)
step_rows = pd.DataFrame(step_records).groupby(['model', 'step'], as_index=False).agg(
    mean_error_m=('mean_error_m', 'mean'), windows=('mean_error_m', 'size'))
step_rows.insert(2, 'time_s', (step_rows['step'] - 1 + args.first_target) * args.timestep)

category_rows.to_csv(args.output / 'by_scenario.csv', index=False)
data[['scene_id', 'frame', 'model', 'ade_m', 'fde_m']].sort_values(
    ['scene_id', 'frame', 'model']).to_csv(args.output / 'windows.csv', index=False)
scene_rows.to_csv(args.output / 'by_scene.csv', index=False)
summary.to_csv(args.output / 'summary.csv', index=False)
step_rows.to_csv(args.output / 'by_step.csv', index=False)
(args.output / 'settings.json').write_text(json.dumps({'input': str(args.input.resolve()), 'horizon': args.horizon, 'first_target': args.first_target, 'timestep_s': args.timestep, 'coordinate_unit': 'm', 'aggregation': 'equal weight per prediction window'}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

fig, ax = plt.subplots(figsize=(8, 5))
for model in models:
    model_steps = step_rows[step_rows['model'] == model]
    ax.plot(model_steps['time_s'], model_steps['mean_error_m'], label=labels[model])
ax.set(xlabel='Время прогноза, с', ylabel='Средняя ошибка положения, м', title='Ошибка по горизонту прогноза')
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(args.output / 'error_by_horizon.png', dpi=180)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, metric in zip(axes, ('ade_m', 'fde_m')):
    ax.bar(summary['model'].map(labels), summary[metric])
    ax.set(title=metric.upper().replace('_M', ''), ylabel='Ошибка, м')
    ax.tick_params(axis='x', labelrotation=15)
    ax.grid(axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(args.output / 'metrics_comparison.png', dpi=180)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].bar(summary['model'].map(labels), summary['mean_ms'], color='#297b91')
axes[0].set_ylabel('Среднее время прогноза, мс')
if summary['peak_cuda_mib'].notna().any():
    axes[1].bar(summary['model'].map(labels), summary['peak_cuda_mib'], color='#d07632')
    axes[1].set_ylabel('Пик памяти тензоров CUDA, МиБ')
elif summary['sampled_mps_mib'].notna().any():
    axes[1].bar(summary['model'].map(labels), summary['sampled_mps_mib'], color='#d07632')
    axes[1].set_ylabel('Максимум по замерам памяти тензоров MPS, МиБ')
else:
    axes[1].axis('off')
    axes[1].text(.5, .5, 'Пик CUDA недоступен на этом устройстве', ha='center')
fig.tight_layout()
fig.savefig(args.output / 'performance.png', dpi=180)
plt.close(fig)


def draw_plan(ax, folder, frame, model_points):
    with gzip.open(folder / 'anno' / f'{frame:05}.json.gz') as source:
        annotation = json.load(source)
    camera = annotation['sensors']['TOP_DOWN']
    origin = np.array(annotation['bounding_boxes'][0]['location'])
    angle = annotation['theta'] - math.pi / 2
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, s], [-s, c]])
    transform = np.array(camera['world2cam'])
    intrinsic = np.array(camera['intrinsic'])

    def project(xy):
        world = np.ones((len(xy), 4))
        world[:, :3] = origin
        world[:, :2] += xy @ rotation
        x, y, z = (world @ transform.T)[:, :3].T
        pixels = intrinsic @ np.array([y, -z, x])
        return pixels[:2] / pixels[2]

    background = plt.imread(folder / 'camera/rgb_top_down' / f'{frame:05}.jpg')
    ax.imshow(background)
    for box in annotation['bounding_boxes'][1:]:
        if box['class'] in ('traffic_light', 'traffic_sign'):
            continue
        corners = np.asarray(box['world_cord'])[:, :2]
        xy = (corners[[0, 2, 6, 4, 0]] - origin[:2]) @ rotation.T
        ax.plot(*project(xy), color='#ff465c', linewidth=1, alpha=.9)
    ax.set_title('Разметка на снимке сверху · красным выделены объекты')
    reference = np.array([model_points[models[0]][i][:2] for i in range(1, args.horizon + 1)])
    paths = [('Эталон', reference, '#35ffbd', '-')]
    for index, model in enumerate(models):
        xy = np.array([model_points[model][i][2:] for i in range(1, args.horizon + 1)])
        paths.append((labels[model], xy, ['#ff842f', '#648aff'][index % 2], ['--', ':'][index % 2]))
    for label, xy, color, style in paths:
        u, v = project(xy)
        ax.plot(u, v, color='black', linewidth=4, linestyle=style)
        ax.plot(u, v, color=color, linewidth=2.5, linestyle=style, label=label)
        ax.scatter(u[-1], v[-1], color=color, edgecolors='black', zorder=5)
    u, v = project(np.zeros((1, 2)))
    ax.set_xlim(u[0]-360, u[0]+360)
    ax.set_ylim(v[0]+130, v[0]-410)
    ax.axis('off')
    ax.legend(loc='lower left')

examples = defaultdict(list)
for scene, frame in sorted(windows):
    examples[scene].append(frame)
ordered = sorted(examples, key=lambda x: (x.split('_Town')[0], x))
representatives = {}
for scene in ordered:
    representatives.setdefault(scene.split('_Town')[0], scene)
chosen = list(representatives.values()) + [s for s in ordered if s not in representatives.values()]
if args.scene:
    chosen = [args.scene]
elif args.plot_trajectories >= 0:
    chosen = chosen[:args.plot_trajectories]
for scene in chosen:
    frames = examples[scene]
    frame = frames[len(frames) // 2] if args.frame is None else args.frame
    model_points = windows[scene, frame]
    folder = root / 'data' / scene
    fig, (plan, ax) = plt.subplots(1, 2, figsize=(13, 6))
    draw_plan(plan, folder, frame, model_points)
    reference = np.array([model_points[models[0]][i][:2] for i in range(1, args.horizon+1)])
    ax.plot(*reference.T, 'k-o', markersize=3, label='Эталон')
    for index, model in enumerate(models):
        xy = np.array([model_points[model][i][2:] for i in range(1, args.horizon+1)])
        ax.plot(*xy.T, '-o', color=['#ff842f', '#648aff'][index % 2], markersize=3, label=labels[model])
    ax.set(xlabel='Вперёд, м', ylabel='Вправо, м')
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(alpha=.3)
    ax.legend()
    fig.suptitle(f'{scene} · кадр {frame}')
    fig.tight_layout()
    fig.savefig(args.output / f'trajectory_{scene}_{frame:05d}.png', dpi=180)
    plt.close(fig)
print(f'Сохранено в {args.output}. Окон: {len(windows)}, моделей: {len(models)}.')
