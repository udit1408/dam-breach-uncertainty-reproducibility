"""Dams, reservoirs and rivers inside a box, from a Geofabrik country extract (pyosmium; no network).
SPDX-License-Identifier: AGPL-3.0-only. Copyright (C) 2026 MIR Lab, IIT Gandhinagar. Runs in ~/DamAstra_analysis_venv.
Usage: gs_osm.py SITE PBF [PBF ...] --box S W N E  -> ~/DamAstra_data/global_south/<site>/osm.json
Keeps ways tagged waterway=dam|weir, man_made=dam|dyke|embankment, natural=water / water=reservoir|lake / landuse=reservoir, and
waterway=river|stream|canal|drain, each with its tags and lon/lat coordinates."""
import sys, json, argparse
from pathlib import Path
import osmium

KEEP = lambda t: (t.get('waterway') in ('dam', 'weir', 'river', 'stream', 'canal', 'drain') or t.get('man_made') in ('dam', 'dyke', 'embankment')
                  or t.get('natural') == 'water' or t.get('landuse') == 'reservoir' or t.get('water') in ('reservoir', 'lake', 'river'))


class H(osmium.SimpleHandler):
    def __init__(self, box):
        super().__init__(); self.s, self.w, self.n, self.e = box; self.out = []

    def way(self, w):
        t = {k.k: k.v for k in w.tags}
        if not KEEP(t): return
        try: c = [(n.lon, n.lat) for n in w.nodes]
        except osmium.InvalidLocationError: return
        if not any(self.s <= la <= self.n and self.w <= lo <= self.e for lo, la in c): return
        self.out.append(dict(id=w.id, tags=t, coords=c))


def main():
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0]); a.add_argument('site'); a.add_argument('pbf', nargs='+'); a.add_argument('--box', nargs=4, type=float, required=True)
    a = a.parse_args(); h = H(a.box)
    for p in a.pbf: h.apply_file(p, locations=True)
    o = Path.home() / 'DamAstra_data' / 'global_south' / a.site; o.mkdir(parents=True, exist_ok=True)
    (o / 'osm.json').write_text(json.dumps(h.out)); kinds = {}
    for f in h.out:
        t = f['tags']; k = t.get('waterway') or t.get('man_made') or t.get('water') or t.get('natural') or t.get('landuse'); kinds[k] = kinds.get(k, 0) + 1
    print(a.site, len(h.out), 'ways', kinds)
    for f in h.out:
        t = f['tags']
        if t.get('waterway') == 'dam' or t.get('man_made') == 'dam' or t.get('landuse') == 'reservoir' or t.get('water') == 'reservoir':
            lo = sum(c[0] for c in f['coords']) / len(f['coords']); la = sum(c[1] for c in f['coords']) / len(f['coords'])
            print('   %-10s %12d %-34s %.4f %.4f %d pts' % (t.get('waterway') or t.get('man_made') or 'reservoir', f['id'], (t.get('name:en') or t.get('name') or '-')[:34], la, lo, len(f['coords'])))


if __name__ == '__main__':
    main()
