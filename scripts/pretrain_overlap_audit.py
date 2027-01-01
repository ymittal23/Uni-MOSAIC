"""Share of EuroSAT / BigEarthNet test patches inside a SEN12MS-CR region footprint.

Footprints are lon/lat bounding boxes of each region's patches (all 175 scenes,
train and validation alike), so the counts are an upper bound on true overlap.
"""
import csv, json, os, re, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, rasterio
from pyproj import Transformer
sys.path.insert(0, str(Path(__file__).parent.parent))
from scripts.ben_cross_region_probe import TILE_TO_GROUP
from src.data.eurosat_paired import EuroSATPairedDataset
boxes = np.array([o[1] for o in json.load(open('experiments/icvgip_results/sen12mscr_roi_bounds.json'))])
def inside(lon, lat):
    lon, lat = np.asarray(lon)[:, None], np.asarray(lat)[:, None]
    return ((lon >= boxes[:, 0]) & (lon <= boxes[:, 2]) & (lat >= boxes[:, 1]) & (lat <= boxes[:, 3])).any(1)
res = {}
# BigEarthNet: tile origin from one metadata file per tile, then name offsets.
R = Path('data/bigearthnet')
rows = list(csv.reader(open(R / 'bigearthnet-test.csv')))
by = defaultdict(list)
for s2, s1 in rows:
    p = s1.split('_'); by[p[5]].append((s2, int(p[6]), int(p[7])))
def origin(t):
    for s2, a, b in by[t][:5]:
        f = R / 'BigEarthNet-v1.0' / s2 / f'{s2}_labels_metadata.json'
        if f.exists():
            c = json.load(open(f))['coordinates']
            # v1.0 names are ..._<col>_<row>
            return t, c['ulx'] - 1200 * a, c['uly'] + 1200 * b, by[t][0], c
    return t, None, None, None, None
with ThreadPoolExecutor(16) as ex: org = {o[0]: o[1:] for o in ex.map(origin, by)}
# Verify the col/row convention on a second patch per tile.
bad = 0
for t, o in list(org.items())[:20]:
    s2, a, b = by[t][-1]
    c = json.load(open(R / 'BigEarthNet-v1.0' / s2 / f'{s2}_labels_metadata.json'))['coordinates']
    bad += (c['ulx'] != o[0] + 1200 * a) or (c['uly'] != o[1] - 1200 * b)
print('tile-origin mismatches', bad, 'of', min(20, len(org)))
cnt = defaultdict(lambda: [0, 0])
for t, ps in by.items():
    g = TILE_TO_GROUP.get(t[:3])
    if g is None or org[t][0] is None: continue
    tr = Transformer.from_crs(f'EPSG:326{t[:2]}', 'EPSG:4326', always_xy=True)
    x = [org[t][0] + 1200 * a + 600 for _, a, _ in ps]; y = [org[t][1] - 1200 * b - 600 for _, _, b in ps]
    h = inside(*tr.transform(x, y)); cnt[g][0] += int(h.sum()); cnt[g][1] += len(ps)
res['bigearthnet_test'] = {g: {'inside': a, 'n': n} for g, (a, n) in cnt.items()}
print(res)
ds = EuroSATPairedDataset(split='test', with_display=False)
def loc(i):
    with rasterio.open(ds.samples[int(i)][0]) as d:
        x, y = d.xy(32, 32); return d.crs.to_string(), x, y
with ThreadPoolExecutor(32) as ex: L = list(ex.map(loc, ds.indices))
lon, lat = [], []
T = {}
for c, x, y in L:
    T.setdefault(c, Transformer.from_crs(c, 'EPSG:4326', always_xy=True)); a, b = T[c].transform(x, y); lon.append(a); lat.append(b)
h = inside(lon, lat)
res['eurosat_test'] = {'inside': int(h.sum()), 'n': len(h), 'lon_range': [min(lon), max(lon)], 'lat_range': [min(lat), max(lat)]}
np.save('experiments/icvgip_results/eurosat_test_overlap.npy', h)
json.dump(res, open('experiments/icvgip_results/pretrain_overlap.json', 'w'), indent=1)
print(json.dumps(res, indent=1)); print('DONE')
