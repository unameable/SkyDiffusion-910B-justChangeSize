"""Check sparse device indexing against an independent world-coordinate lookup."""
from collections import Counter
import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.voxel_index import index_voxels


class VoxelIndexTests(unittest.TestCase):
    def check_cells(self, points, size=1., with_parent=True):
        inverse, counts, indices, present, parent, totals = index_voxels(
            points, size, with_parent)
        rows = list(map(tuple, (points / size).floor().long().tolist()))
        counts_by_cell = Counter(rows)
        cells = sorted(counts_by_cell)
        lookup = {cell: i for i, cell in enumerate(cells)}
        torch.testing.assert_close(inverse, torch.tensor([lookup[v] for v in rows]))
        torch.testing.assert_close(counts, torch.tensor([counts_by_cell[v] for v in cells]))
        offsets = ((1, 0, 0), (0, 1, 0), (0, 0, 1),
                   (-1, 0, 0), (0, -1, 0), (0, 0, -1))
        expected = torch.tensor([
            [lookup.get((x + dx, y + dy, z + dz), -1) for dx, dy, dz in offsets]
            for x, y, z in cells
        ])
        torch.testing.assert_close(present, expected >= 0)
        torch.testing.assert_close(indices.masked_fill(~present, -1), expected)
        self.assertTrue(((indices >= 0) & (indices < len(cells))).all())
        if with_parent:
            coarse = [(x // 2, y // 2, z // 2) for x, y, z in cells]
            frequency = Counter(coarse)
            parents = sorted(frequency)
            mapping = {cell: i for i, cell in enumerate(parents)}
            torch.testing.assert_close(parent, torch.tensor([mapping[v] for v in coarse]))
            torch.testing.assert_close(totals, torch.tensor([frequency[v] for v in parents]))
        else:
            self.assertIsNone(parent)
            self.assertIsNone(totals)

    def test_shuffled_signed_cells_and_duplicates(self):
        generator = torch.Generator().manual_seed(19)
        points = torch.rand(1600, 3, generator=generator) * 4 - 2
        self.check_cells(points, .5)
        self.check_cells(points, .5, with_parent=False)

    def test_sparse_extent_exceeds_packed_int64(self):
        # The bounding volume exceeds 2**63. Adjacent integer cells at either
        # end must remain distinct and have no cross-gap neighbours.
        origin = torch.tensor([3_000_000., -4_000_000., 5_000_000.])
        cluster = torch.stack((origin, origin + 1, *(origin + torch.eye(3))))
        self.check_cells(torch.cat((cluster, -cluster, cluster[:2])))

    def test_single_and_isolated_cells(self):
        point = torch.tensor([[-.5, -1., .2]])
        self.check_cells(point)
        self.check_cells(point.expand(7, -1))
        self.check_cells(torch.cat((point, point + 2, point - 3)))


if __name__ == '__main__':
    unittest.main()
