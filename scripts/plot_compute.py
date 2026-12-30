"""Run from any directory with Python 3.9+. Verify traces and regenerate compute.svg."""
import csv, statistics as st
from pathlib import Path
from xml.etree import ElementTree as ET

root = Path(__file__).resolve().parents[1]
def read(key):
    with (root / 'data' / f'compute-{key}.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

for state in ('stock', 'unlocked'):
    rows = read(state)
    for row in rows:
        for k, v in row.items():
            if k == 'Precision':
                assert v in ('FP16','FP32')
            else:
                float(v)
    print(state, len(rows), 'samples')
    for p in ('FP16', 'FP32'):
        print(p, st.median(float(x['TFLOPS']) for x in rows if x['Precision']==p))
    print('Mean W', st.mean(float(x['Power_W']) for x in rows),
          'Peak C', max(float(x['Temp_C']) for x in rows))

svg = ET.Element('svg', {'xmlns':'http://www.w3.org/2000/svg','viewBox':'0 0 940 250',
                        'font-family':'sans-serif','fill':'#eaf2fb'})
ET.SubElement(svg,'title').text='FP16 matrix multiplication throughput by matrix size'
ET.SubElement(svg,'rect',width='940',height='250',rx='14',fill='#102033')
def label(x,y,s,size=16,color='#eaf2fb',weight='normal'):
    ET.SubElement(svg,'text',x=str(x),y=str(y),fill=color,
                  **{'font-size':str(size),'font-weight':weight}).text=s
colors=['#77c2ff','#65e1b0']
label(24,35,'FP16 · Median TFLOPS',20,weight='bold')
label(24,66,'Stock · 40 SM',16,colors[0])
label(330,66,'Unlocked · 46 SM',16,colors[1])
for j,r in enumerate(read('matrix')):
    a,b=[float(r[k+'_median_tflops']) for k in ('stock','unlocked')]
    delta=f'{b/a-1:+.2%}'
    print(r['precision'],r['dimension'],a,b,delta)
    if r['precision']!='FP16':
        continue
    x=24+306*(j-3)
    label(x,103,r['dimension']+' × '+r['dimension'])
    for i,v in enumerate((a,b)):
        ET.SubElement(svg,'rect',x=str(x),y=str(118+37*i),width=f'{198*v/75:.2f}',height='22',rx='3',fill=colors[i])
        label(x+209,135+37*i,f'{v:.2f}')
    label(x,204,delta,weight='bold')
label(24,233,'Same scale across panels · Square matrix multiplication · Higher is faster',14,'#b1c6da')
ET.ElementTree(svg).write(root/'compute.svg',encoding='utf-8')
