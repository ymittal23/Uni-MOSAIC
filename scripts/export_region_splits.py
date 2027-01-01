"""
Export the tile-disjoint BigEarthNet region splits as a standalone artifact.

The protocol itself is six lines of MGRS prefixes, but a prefix list is not
something another group can reproduce against: it says nothing about which
patches actually landed in each group, how large the groups are, or which tiles
in the corpus were deliberately excluded as physiographically ambiguous. Those
are the details that decide whether a reimplementation measures the same thing.

Writes patch-ID lists per group and split, so a reader can reproduce the
27.7-point gap without rerunning our loader or trusting our indices, plus an
inventory of every tile seen including the unassigned ones.

Usage:
    python scripts/export_region_splits.py
"""

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.ben_cross_region_probe import GROUPS, TILE_TO_GROUP, tile_of
from src.data.bigearthnet_paired import BigEarthNetPairedDataset

OUT = Path('experiments/icvgip_results/ben_region_splits.json')


def main():
    payload = {
        'description': 'Tile-disjoint geographic splits over BigEarthNet-MM, '
                       'grouped by MGRS zone and latitude band so that '
                       'cross-region transfer crosses a physiographic boundary '
                       'rather than a grid line.',
        'note': 'BigEarthNet\'s official split shares tiles between train and '
                'test, so it does not isolate region transfer; these groups do. '
                'Tiles outside the three groups are left unassigned rather than '
                'forced into one, since a boundary tile belongs to neither.',
        'group_definition_mgrs_prefixes': {k: list(v) for k, v in GROUPS.items()},
        'splits': {},
        'tile_inventory': {},
    }

    for split in ('train', 'test'):
        print(f"scanning {split} split", flush=True)
        ds = BigEarthNetPairedDataset(split=split)
        by_group = defaultdict(list)
        tiles = Counter()

        for real in ds.valid_indices:
            fd = ds.dataset.folders[real]
            tile = tile_of(fd['s1'])
            prefix = tile[:3]
            tiles[prefix] += 1
            g = TILE_TO_GROUP.get(prefix)
            if g is not None:
                # The S2 folder name is the stable public patch identifier.
                by_group[g].append(os.path.basename(fd['s2']))

        payload['splits'][split] = {g: sorted(v) for g, v in by_group.items()}
        payload['tile_inventory'][split] = {
            prefix: {'patches': n, 'group': TILE_TO_GROUP.get(prefix, 'unassigned')}
            for prefix, n in sorted(tiles.items())
        }

        assigned = sum(len(v) for v in by_group.values())
        print(f"  {split}: {assigned} assigned of {len(ds.valid_indices)} paired "
              f"patches across {len(tiles)} tiles")
        for g in GROUPS:
            print(f"    {g:>9}: {len(by_group.get(g, [])):>7}")

    # Disjointness is the one property the whole protocol rests on, so assert it
    # here rather than trusting the prefix table to be free of typos.
    for split, groups in payload['splits'].items():
        seen = {}
        for g, patches in groups.items():
            for p in patches:
                assert p not in seen, f"{p} in both {g} and {seen[p]} ({split})"
                seen[p] = g
    print("\ndisjointness verified: no patch appears in two groups")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == '__main__':
    main()
