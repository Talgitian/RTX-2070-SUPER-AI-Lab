"""Rebuild the two profile-matched README figures from the public CSVs."""
import csv
import math
import statistics
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / 'data' / ('m1-m2-' + name + '.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


bench = rows('benchmarks')
trace = rows('telemetry')
colors = ['#77c2ff', '#65e1b0']


def metrics(model, run):
    row, = [r for r in bench if (r['model'], r['run']) == (model, run)]
    samples = [r for r in trace if (r['model'], r['run']) == (model, run)]
    pp, tg = float(row['pp512']), float(row['tg128'])
    seconds = 512 / pp + 128 / tg
    watts = statistics.mean(float(r['gpu_w']) for r in samples)
    temp = max(float(r['gpu_c']) for r in samples)
    for key, value in zip(('estimated_s', 'mean_gpu_w', 'peak_gpu_c'), (seconds, watts, temp)):
        if not math.isclose(value, float(row[key]), abs_tol=0.001):
            raise ValueError((model, run, key))
    return pp, tg, seconds, watts, temp


def figure(model, title, profile, setup):
    a, b = [metrics(model, state + '-' + profile) for state in ('M1', 'M2')]
    svg = ET.Element('svg', {'xmlns': 'http://www.w3.org/2000/svg', 'viewBox': '0 0 940 290',
                            'font-family': 'sans-serif', 'fill': '#eaf2fb'})
    ET.SubElement(svg, 'title').text = title + ' stock and unlocked inference'

    def text(x, y, label, size=16, color='#eaf2fb', bold=False):
        node = ET.SubElement(svg, 'text', x=str(x), y=str(y), fill=color)
        node.set('font-size', str(size))
        if bold:
            node.set('font-weight', 'bold')
        node.text = label

    ET.SubElement(svg, 'rect', width='940', height='290', rx='14', fill='#102033')
    text(24, 35, title + ' · Profile ' + profile, 20, bold=True)
    text(390, 35, setup, 15, '#b1c6da')
    for i, state in enumerate(('Stock', 'Unlocked')):
        text(24 + 306*i, 66, f'M{i+1}-{profile}   {state}', 16, colors[i])
    for j, label in enumerate(('Prompt · tokens/s', 'Generation · tokens/s', 'Estimated time · s')):
        x = 24 + 306*j
        text(x, 105, label)
        vals = a[j], b[j]
        for i, v in enumerate(vals):
            ET.SubElement(svg, 'rect', x=str(x), y=str(120+i*38), rx='3',
                          width=f'{198*v/max(vals):.2f}', height='22', fill=colors[i])
            text(x+209, 137+i*38, f'{v:.{3 if j==2 else 2}f}')
        text(x, 208, f'{b[j]/a[j]-1:+.2%}' + ('  ·  lower is faster' if j==2 else ''), 16, bold=True)
    text(24, 246, f'Mean GPU power   {a[3]:.2f} → {b[3]:.2f} W', 15)
    text(480, 246, f'Peak GPU temperature   {a[4]:.1f} → {b[4]:.1f} °C', 15)
    text(24, 273, 'Independent scales per panel. Power and temperature cover the full process, including startup.', 14, '#b1c6da')
    path = ROOT / (model.lower() + '-inference.svg')
    ET.ElementTree(svg).write(path, encoding='utf-8')
    ET.parse(path)
    print(model, [f'{y/x-1:+.2%}' for x, y in zip(a[:3], b[:3])])


if __name__ == '__main__':
    figure('Qwen', 'Qwen3.5-9B', 'A', 'Optimal power · CUDA Force P2 on · Auto clocks')
    figure('Inkling', 'Inkling-2-Mini', 'E', 'Optimal power · CUDA Force P2 off · 1500–2130 MHz')
