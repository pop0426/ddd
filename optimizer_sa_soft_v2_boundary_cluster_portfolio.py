#!/usr/bin/env python3

import math
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch

sys.path.insert(0, str(Path(__file__).parent))

from iccad2026_evaluate import FloorplanOptimizer
from analytic_optimizer_0623 import AnalyticOptimizer
from legalization_Angela_0626 import Legalization

Position = Tuple[float, float, float, float]
EPS = 1e-9


def _env_bool(name: str, default: str = "1") -> bool:
    value = os.environ.get(name, default).strip().lower()
    return value not in {"0", "false", "no", "off"}


class SoftConstraintAwareSA:
    """
    Soft-constraint-aware simulated annealing.

    Pipeline:
        analytic initial layout
        -> first legalization
        -> SA repair moves
        -> final legalization
        -> final result

    This version adds:
        - dynamic move probabilities
        - overlap repair move
        - area repair move
        - boundary-aware swap + snap move
        - NEW: conservative boundary edge-swap move
        - cluster attach move
        - more aggressive but area-safe MIB normalize
        - smart swap instead of purely random swap
        - optional dynamic proxy weights
    """

    def __init__(
        self,
        steps: int = 400,
        candidates: int = 2,
        seed: int = 1234,
        temp_start: float = 1.0,
        temp_end: float = 0.005,
        move_scale: float = 0.05,
        verbose: bool = False,
        dynamic_moves: bool = True,
        dynamic_weights: bool = True,
        min_shape_ratio: float = 0.25,
        max_shape_ratio: float = 4.0,
        enable_boundary_edge_swap: bool = True,
        boundary_edge_swap_weight_mult: float = 1.0,
        boundary_edge_swap_bbox_rel: float = 0.01,
        boundary_edge_swap_hpwl_rel: float = 0.05,
        boundary_edge_swap_cluster_add: float = 1.0,
        boundary_edge_swap_topk: int = 8,
        enable_cluster_anchor_attach: bool = True,
        cluster_anchor_weight_mult: float = 0.7,
        cluster_anchor_bbox_rel: float = 0.02,
        cluster_anchor_hpwl_rel: float = 0.06,
        cluster_anchor_boundary_add: float = 0.0,
        cluster_anchor_topk: int = 6,
    ):
        self.steps = max(0, int(steps))
        self.candidates = max(1, int(candidates))
        self.seed = int(seed)
        self.temp_start = float(temp_start)
        self.temp_end = float(temp_end)
        self.move_scale = float(move_scale)
        self.verbose = verbose
        self.dynamic_moves = bool(dynamic_moves)
        self.dynamic_weights = bool(dynamic_weights)
        self.min_shape_ratio = max(float(min_shape_ratio), EPS)
        self.max_shape_ratio = max(float(max_shape_ratio), self.min_shape_ratio)

        # Boundary edge-swap is intentionally conservative. It tries to fix a
        # boundary miss by swapping with an already edge-near non-boundary block,
        # instead of pushing a block outside / expanding the final bounding box.
        self.enable_boundary_edge_swap = bool(enable_boundary_edge_swap)
        self.boundary_edge_swap_weight_mult = max(0.0, float(boundary_edge_swap_weight_mult))
        self.boundary_edge_swap_bbox_rel = max(0.0, float(boundary_edge_swap_bbox_rel))
        self.boundary_edge_swap_hpwl_rel = max(0.0, float(boundary_edge_swap_hpwl_rel))
        self.boundary_edge_swap_cluster_add = max(0.0, float(boundary_edge_swap_cluster_add))
        self.boundary_edge_swap_topk = max(1, int(boundary_edge_swap_topk))

        # Conservative cluster repair. Unlike the failed component-macro version,
        # this moves only ONE non-boundary isolated block toward an anchor in the
        # same cluster, and accepts it only when cluster connectivity improves
        # without hurting boundary or exploding bbox / HPWL.
        self.enable_cluster_anchor_attach = bool(enable_cluster_anchor_attach)
        self.cluster_anchor_weight_mult = max(0.0, float(cluster_anchor_weight_mult))
        self.cluster_anchor_bbox_rel = max(0.0, float(cluster_anchor_bbox_rel))
        self.cluster_anchor_hpwl_rel = max(0.0, float(cluster_anchor_hpwl_rel))
        self.cluster_anchor_boundary_add = max(0.0, float(cluster_anchor_boundary_add))
        self.cluster_anchor_topk = max(1, int(cluster_anchor_topk))

    # ══════════════════════════════════════════════════════════════════════
    # Basic geometry helpers
    # ══════════════════════════════════════════════════════════════════════
    @staticmethod
    def rows(x):
        if x is None:
            return []
        if torch.is_tensor(x):
            return x.detach().cpu().tolist()
        return list(x)

    @staticmethod
    def clone_layout(layout: List[Position]) -> List[List[float]]:
        return [[float(x), float(y), float(w), float(h)] for x, y, w, h in layout]

    @staticmethod
    def to_positions(layout: List[List[float]]) -> List[Position]:
        return [tuple(map(float, p)) for p in layout]

    @staticmethod
    def center(p) -> Tuple[float, float]:
        return p[0] + 0.5 * p[2], p[1] + 0.5 * p[3]

    @staticmethod
    def overlap_area(a, b) -> float:
        ox = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
        oy = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
        return max(0.0, ox) * max(0.0, oy)

    @staticmethod
    def edge_touch(a, b, tol: float = 1e-6) -> bool:
        ax0, ay0, aw, ah = a
        bx0, by0, bw, bh = b
        ax1, ay1 = ax0 + aw, ay0 + ah
        bx1, by1 = bx0 + bw, by0 + bh

        y_overlap = min(ay1, by1) - max(ay0, by0)
        x_overlap = min(ax1, bx1) - max(ax0, bx0)

        vertical_touch = abs(ax1 - bx0) <= tol or abs(bx1 - ax0) <= tol
        horizontal_touch = abs(ay1 - by0) <= tol or abs(by1 - ay0) <= tol

        return (vertical_touch and y_overlap > tol) or (horizontal_touch and x_overlap > tol)

    @staticmethod
    def bbox(layout) -> Tuple[float, float, float, float]:
        if not layout:
            return 0.0, 0.0, 0.0, 0.0

        x0 = min(p[0] for p in layout)
        y0 = min(p[1] for p in layout)
        x1 = max(p[0] + p[2] for p in layout)
        y1 = max(p[1] + p[3] for p in layout)

        return x0, y0, x1, y1

    def bbox_area(self, layout) -> float:
        x0, y0, x1, y1 = self.bbox(layout)
        return max(0.0, x1 - x0) * max(0.0, y1 - y0)

    def overlap_penalty(self, layout) -> float:
        total = 0.0
        n = len(layout)

        for i in range(n):
            for j in range(i + 1, n):
                total += self.overlap_area(layout[i], layout[j])

        return total

    def total_area(self, area_targets: torch.Tensor) -> float:
        if area_targets is None:
            return 1.0
        return max(
            float(area_targets.detach().cpu().float().clamp_min(0).sum().item()),
            1.0,
        )

    # ══════════════════════════════════════════════════════════════════════
    # Metadata and hard locks
    # ══════════════════════════════════════════════════════════════════════
    def build_meta(
        self,
        block_count: int,
        constraints: torch.Tensor,
        target_positions: torch.Tensor,
    ) -> Dict:
        fixed = [False] * block_count
        preplaced = [False] * block_count
        mib = [0] * block_count
        cluster = [0] * block_count
        boundary = [0] * block_count

        if constraints is not None and constraints.numel() > 0:
            cons = constraints.detach().cpu()

            if cons.dim() >= 2:
                for i in range(block_count):
                    if cons.shape[1] > 0:
                        fixed[i] = bool(float(cons[i, 0]) != 0.0)
                    if cons.shape[1] > 1:
                        preplaced[i] = bool(float(cons[i, 1]) != 0.0)
                    if cons.shape[1] > 2:
                        mib[i] = int(float(cons[i, 2]))
                    if cons.shape[1] > 3:
                        cluster[i] = int(float(cons[i, 3]))
                    if cons.shape[1] > 4:
                        boundary[i] = int(float(cons[i, 4]))

        if target_positions is None:
            target_positions = torch.zeros((block_count, 4), dtype=torch.float64)

        target = target_positions.detach().cpu().float()

        return {
            "fixed": fixed,
            "preplaced": preplaced,
            "mib": mib,
            "cluster": cluster,
            "boundary": boundary,
            "target": target,
        }

    def apply_locks(self, layout, meta) -> None:
        """
        Projection for non-negotiable hard constraints.

        This stays after every move because fixed/preplaced violations are not a
        useful search space:
            fixed: lock width / height, keep current center
            preplaced: lock x / y / width / height exactly
        """
        target = meta["target"]

        for i in range(len(layout)):
            try:
                tx = float(target[i, 0])
                ty = float(target[i, 1])
                tw = float(target[i, 2])
                th = float(target[i, 3])
            except Exception:
                continue

            valid_shape = tw > 0 and th > 0

            if meta["fixed"][i] and valid_shape:
                cx, cy = self.center(layout[i])
                layout[i][2] = tw
                layout[i][3] = th
                layout[i][0] = cx - 0.5 * tw
                layout[i][1] = cy - 0.5 * th

            if meta["preplaced"][i] and valid_shape:
                layout[i][0] = tx
                layout[i][1] = ty
                layout[i][2] = tw
                layout[i][3] = th

    # ══════════════════════════════════════════════════════════════════════
    # Proxy score terms
    # ══════════════════════════════════════════════════════════════════════
    def hpwl_proxy(
        self,
        layout,
        b2b_connectivity: torch.Tensor,
        p2b_connectivity: torch.Tensor,
        pins_pos: torch.Tensor,
    ) -> float:
        centers = [self.center(p) for p in layout]
        hpwl = 0.0

        for edge in self.rows(b2b_connectivity):
            if len(edge) < 3 or int(edge[0]) < 0:
                continue

            i = int(edge[0])
            j = int(edge[1])
            weight = abs(float(edge[2]))

            if 0 <= i < len(layout) and 0 <= j < len(layout):
                hpwl += weight * (
                    abs(centers[i][0] - centers[j][0])
                    + abs(centers[i][1] - centers[j][1])
                )

        pins = self.rows(pins_pos)

        for edge in self.rows(p2b_connectivity):
            if len(edge) < 3 or int(edge[0]) < 0:
                continue

            pin = int(edge[0])
            block = int(edge[1])
            weight = abs(float(edge[2]))

            if 0 <= pin < len(pins) and 0 <= block < len(layout):
                px = float(pins[pin][0])
                py = float(pins[pin][1])
                bx, by = centers[block]

                hpwl += weight * (abs(px - bx) + abs(py - by))

        return hpwl

    def boundary_penalty(self, layout, meta, total_area: float) -> float:
        x0, y0, x1, y1 = self.bbox(layout)
        scale = math.sqrt(max(total_area, 1.0))
        penalty = 0.0

        for i, p in enumerate(layout):
            code = meta["boundary"][i]

            if code == 0:
                continue

            left = p[0]
            right = p[0] + p[2]
            bottom = p[1]
            top = p[1] + p[3]

            if code & 1:
                penalty += abs(left - x0) / max(scale, EPS)
            if code & 2:
                penalty += abs(right - x1) / max(scale, EPS)
            if code & 4:
                penalty += abs(top - y1) / max(scale, EPS)
            if code & 8:
                penalty += abs(bottom - y0) / max(scale, EPS)

        return penalty

    def boundary_violation_count(self, layout, meta, total_area: float) -> int:
        """Count required boundary-side misses as an integer-like diagnostic.

        The official evaluator has its own tolerance. This is only a local guard
        used to make boundary repair moves prefer true side/corner fixes, not just
        tiny continuous-distance improvements.
        """
        x0, y0, x1, y1 = self.bbox(layout)
        scale = math.sqrt(max(total_area, 1.0))
        tol = max(1e-6, 1e-7 * scale)
        count = 0

        for i, p in enumerate(layout):
            code = meta["boundary"][i]
            if code == 0:
                continue

            left = p[0]
            right = p[0] + p[2]
            bottom = p[1]
            top = p[1] + p[3]

            if (code & 1) and abs(left - x0) > tol:
                count += 1
            if (code & 2) and abs(right - x1) > tol:
                count += 1
            if (code & 4) and abs(top - y1) > tol:
                count += 1
            if (code & 8) and abs(bottom - y0) > tol:
                count += 1

        return count

    def cluster_violation_count(self, layout, meta) -> int:
        """Integer cluster component violation: sum(max(components - 1, 0))."""
        total = 0
        for members in self.cluster_groups(meta).values():
            if len(members) <= 1:
                continue
            total += max(0, self.cluster_components(layout, members) - 1)
        return total

    def cluster_components(self, layout, members: List[int]) -> int:
        if not members:
            return 0

        parent = {i: i for i in members}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a, b):
            ra = find(a)
            rb = find(b)
            if ra != rb:
                parent[rb] = ra

        for idx_a in range(len(members)):
            for idx_b in range(idx_a + 1, len(members)):
                a = members[idx_a]
                b = members[idx_b]
                if self.edge_touch(layout[a], layout[b]):
                    union(a, b)

        roots = set(find(i) for i in members)
        return len(roots)

    def cluster_penalty(self, layout, meta) -> float:
        groups = self.cluster_groups(meta)

        if not groups:
            return 0.0

        penalty = 0.0

        for members in groups.values():
            if len(members) <= 1:
                continue

            comps = self.cluster_components(layout, members)
            penalty += max(0, comps - 1)

            xs0 = [layout[i][0] for i in members]
            ys0 = [layout[i][1] for i in members]
            xs1 = [layout[i][0] + layout[i][2] for i in members]
            ys1 = [layout[i][1] + layout[i][3] for i in members]

            group_bbox = max(0.0, max(xs1) - min(xs0)) * max(0.0, max(ys1) - min(ys0))
            group_area = sum(max(layout[i][2] * layout[i][3], EPS) for i in members)

            penalty += 0.15 * max(0.0, group_bbox / max(group_area, EPS) - 1.0)

        return penalty / max(1, len(groups))

    def mib_penalty(self, layout, meta) -> float:
        groups = self.mib_groups(meta)
        penalty = 0.0

        for members in groups.values():
            if len(members) <= 1:
                continue

            shapes = set()

            for i in members:
                shapes.add((round(layout[i][2], 4), round(layout[i][3], 4)))

            if len(shapes) > 1:
                penalty += len(shapes) - 1

        return penalty

    def area_hard_penalty(self, layout, area_targets, meta) -> float:
        areas = area_targets.detach().cpu().float().tolist()
        penalty = 0.0

        for i, p in enumerate(layout):
            if meta["fixed"][i] or meta["preplaced"][i]:
                continue

            target = max(float(areas[i]), EPS)
            actual = max(p[2] * p[3], EPS)
            rel = abs(actual - target) / target

            if rel > 0.01:
                penalty += 100.0 * rel

        return penalty

    def dimension_hard_penalty(self, layout, meta) -> float:
        target = meta["target"]
        penalty = 0.0

        for i, p in enumerate(layout):
            if not (meta["fixed"][i] or meta["preplaced"][i]):
                continue

            tx = float(target[i, 0])
            ty = float(target[i, 1])
            tw = float(target[i, 2])
            th = float(target[i, 3])

            if tw <= 0 or th <= 0:
                continue

            penalty += 100.0 * (abs(p[2] - tw) + abs(p[3] - th))

            if meta["preplaced"][i]:
                penalty += 100.0 * (abs(p[0] - tx) + abs(p[1] - ty))

        return penalty

    def proxy_score(
        self,
        layout,
        area_targets: torch.Tensor,
        b2b_connectivity: torch.Tensor,
        p2b_connectivity: torch.Tensor,
        pins_pos: torch.Tensor,
        meta,
    ) -> float:
        """
        Proxy score for SA only.

        It approximates:
            - HPWL
            - bbox area
            - overlap
            - boundary violation
            - cluster violation
            - MIB violation
            - hard constraint protection
        """
        total_area = self.total_area(area_targets)

        hpwl = self.hpwl_proxy(
            layout,
            b2b_connectivity,
            p2b_connectivity,
            pins_pos,
        )

        hpwl_norm = hpwl / math.sqrt(total_area)
        bbox_ratio = self.bbox_area(layout) / total_area
        overlap_ratio = self.overlap_penalty(layout) / total_area

        boundary = self.boundary_penalty(layout, meta, total_area)
        cluster = self.cluster_penalty(layout, meta)
        mib = self.mib_penalty(layout, meta)

        area_hard = self.area_hard_penalty(layout, area_targets, meta)
        dim_hard = self.dimension_hard_penalty(layout, meta)

        dim_bad = 0.0
        for p in layout:
            if p[2] <= 0 or p[3] <= 0:
                dim_bad += 1000.0

        w_hpwl = 0.0065
        w_bbox = 2.40
        w_overlap = 100.0
        w_boundary = 2.00
        w_cluster = 1.20
        w_mib = 1.80

        if self.dynamic_weights:
            soft_pressure = min(2.0, boundary + cluster + mib)
            # When soft violation is clearly present, slightly prioritize soft repair.
            w_hpwl *= 0.85 if soft_pressure > 0.25 else 1.00
            w_bbox *= 0.90 if soft_pressure > 0.50 else 1.00
            w_boundary *= 1.0 + min(1.5, boundary)
            w_cluster *= 1.0 + min(1.0, 0.5 * cluster)
            w_mib *= 1.0 + min(1.5, 0.5 * mib)
            if overlap_ratio > 1e-8:
                w_overlap *= 1.5

        return (
            w_hpwl * hpwl_norm
            + w_bbox * bbox_ratio
            + w_overlap * overlap_ratio
            + w_boundary * boundary
            + w_cluster * cluster
            + w_mib * mib
            + area_hard
            + dim_hard
            + dim_bad
        )

    # ══════════════════════════════════════════════════════════════════════
    # Group helpers
    # ══════════════════════════════════════════════════════════════════════
    @staticmethod
    def cluster_groups(meta) -> Dict[int, List[int]]:
        groups: Dict[int, List[int]] = {}
        for i, gid in enumerate(meta["cluster"]):
            if gid > 0:
                groups.setdefault(gid, []).append(i)
        return groups

    @staticmethod
    def mib_groups(meta) -> Dict[int, List[int]]:
        groups: Dict[int, List[int]] = {}
        for i, gid in enumerate(meta["mib"]):
            if gid > 0:
                groups.setdefault(gid, []).append(i)
        return groups

    # ══════════════════════════════════════════════════════════════════════
    # Hard repair moves that still have search choices
    # ══════════════════════════════════════════════════════════════════════
    def area_repair_move(
        self,
        layout,
        meta,
        area_targets: torch.Tensor,
        rng: random.Random,
    ) -> None:
        """Repair a movable soft block area while keeping its center and ratio."""
        areas = area_targets.detach().cpu().float().tolist()
        bad = []

        for i, p in enumerate(layout):
            if meta["fixed"][i] or meta["preplaced"][i]:
                continue
            target = max(float(areas[i]), EPS)
            actual = max(p[2] * p[3], EPS)
            rel = abs(actual - target) / target
            if rel > 0.01:
                bad.append((rel, i))

        if not bad:
            return

        bad.sort(reverse=True)
        # Mostly repair the worst one, but keep a little randomness.
        top = bad[: min(5, len(bad))]
        _, i = rng.choice(top)

        x, y, w, h = layout[i]
        target = max(float(areas[i]), EPS)
        ratio = max(w / max(h, EPS), EPS)
        ratio = min(max(ratio, self.min_shape_ratio), self.max_shape_ratio)
        new_w = math.sqrt(target * ratio)
        new_h = target / max(new_w, EPS)
        cx, cy = self.center(layout[i])
        layout[i][2] = new_w
        layout[i][3] = new_h
        layout[i][0] = cx - 0.5 * new_w
        layout[i][1] = cy - 0.5 * new_h

    def overlap_pairs(self, layout) -> List[Tuple[float, int, int]]:
        pairs = []
        n = len(layout)
        for i in range(n):
            for j in range(i + 1, n):
                oa = self.overlap_area(layout[i], layout[j])
                if oa > EPS:
                    pairs.append((oa, i, j))
        pairs.sort(reverse=True)
        return pairs

    def overlap_repair_move(self, layout, meta, rng: random.Random) -> None:
        """Push one block from the worst-overlap pair to a nearby non-overlap side."""
        pairs = self.overlap_pairs(layout)
        if not pairs:
            return

        _, i, j = pairs[0]
        movable = []
        if not meta["preplaced"][i]:
            movable.append((i, j))
        if not meta["preplaced"][j]:
            movable.append((j, i))

        if not movable:
            return

        move_id, anchor_id = rng.choice(movable)
        x, y, w, h = layout[move_id]
        ax, ay, aw, ah = layout[anchor_id]

        candidates = [
            (ax - w, y, w, h),          # left of anchor
            (ax + aw, y, w, h),         # right of anchor
            (x, ay - h, w, h),          # below anchor
            (x, ay + ah, w, h),         # above anchor
        ]

        best = None
        best_score = float("inf")

        base_bbox_area = max(self.bbox_area(layout), EPS)
        for cand in candidates:
            trial = [list(p) for p in layout]
            trial[move_id] = list(cand)
            score = self.overlap_penalty(trial) + 0.02 * self.bbox_area(trial) / base_bbox_area
            if score < best_score:
                best_score = score
                best = cand

        if best is not None:
            layout[move_id] = list(best)

    # ══════════════════════════════════════════════════════════════════════
    # Soft repair moves
    # ══════════════════════════════════════════════════════════════════════
    def boundary_snap_move(self, layout, meta, rng: random.Random) -> None:
        candidates = [
            i for i in range(len(layout))
            if (not meta["preplaced"][i]) and meta["boundary"][i] != 0
        ]

        if not candidates:
            return

        i = rng.choice(candidates)
        self.snap_block_to_boundary(layout, meta, i)

    def snap_block_to_boundary(self, layout, meta, i: int) -> None:
        code = meta["boundary"][i]
        if code == 0:
            return

        x0, y0, x1, y1 = self.bbox(layout)

        if code & 1:
            layout[i][0] = x0
        if code & 2:
            layout[i][0] = x1 - layout[i][2]
        if code & 4:
            layout[i][1] = y1 - layout[i][3]
        if code & 8:
            layout[i][1] = y0

    def boundary_miss_value(self, layout, meta, i: int, total_area: float) -> float:
        code = meta["boundary"][i]
        if code == 0:
            return 0.0

        x0, y0, x1, y1 = self.bbox(layout)
        p = layout[i]
        left = p[0]
        right = p[0] + p[2]
        bottom = p[1]
        top = p[1] + p[3]
        scale = math.sqrt(max(total_area, 1.0))
        miss = 0.0

        if code & 1:
            miss += abs(left - x0) / max(scale, EPS)
        if code & 2:
            miss += abs(right - x1) / max(scale, EPS)
        if code & 4:
            miss += abs(top - y1) / max(scale, EPS)
        if code & 8:
            miss += abs(bottom - y0) / max(scale, EPS)
        return miss

    def boundary_edge_swap_move(
        self,
        layout,
        meta,
        area_targets: torch.Tensor,
        b2b_connectivity: torch.Tensor,
        p2b_connectivity: torch.Tensor,
        pins_pos: torch.Tensor,
        rng: random.Random,
    ) -> None:
        """Conservative boundary repair by edge-near swap, not hard preseed.

        Why this exists:
            - Previous boundary preseed / warmstart expanded or destabilized the
              final bbox and made boundary worse after legalization.
            - This move tries to reuse an existing edge-near location by swapping
              a boundary-miss block A with a non-boundary block B already close to
              the target edge.
            - It accepts only candidates that really reduce boundary count/penalty
              while keeping bbox / HPWL / cluster under small controlled budgets.
        """
        n = len(layout)
        if n < 2:
            return

        total_area = self.total_area(area_targets)
        base_bbox = max(self.bbox_area(layout), EPS)
        base_hpwl = self.hpwl_proxy(layout, b2b_connectivity, p2b_connectivity, pins_pos)
        base_boundary_pen = self.boundary_penalty(layout, meta, total_area)
        base_boundary_count = self.boundary_violation_count(layout, meta, total_area)
        base_cluster_count = self.cluster_violation_count(layout, meta)
        base_cluster_pen = self.cluster_penalty(layout, meta)
        base_overlap = self.overlap_penalty(layout) / total_area

        if base_boundary_count <= 0 and base_boundary_pen <= 1e-10:
            return

        # Pick one of the worst currently missed boundary blocks.
        missed = []
        for i in range(n):
            if meta["boundary"][i] == 0 or meta["preplaced"][i]:
                continue
            miss = self.boundary_miss_value(layout, meta, i, total_area)
            if miss > 1e-10:
                missed.append((miss, i))

        if not missed:
            return

        missed.sort(reverse=True)
        _, a = rng.choice(missed[: min(6, len(missed))])
        code = meta["boundary"][a]

        x0, y0, x1, y1 = self.bbox(layout)

        def edge_distance(k: int) -> float:
            p = layout[k]
            vals = []
            if code & 1:
                vals.append(abs(p[0] - x0))
            if code & 2:
                vals.append(abs((p[0] + p[2]) - x1))
            if code & 4:
                vals.append(abs((p[1] + p[3]) - y1))
            if code & 8:
                vals.append(abs(p[1] - y0))
            return sum(vals) / max(1, len(vals)) if vals else float("inf")

        # B must not itself have a boundary constraint; otherwise we may fix A by
        # breaking B. Preplaced is also locked. Fixed-shape is okay because center
        # movement is allowed by the contest constraints.
        donor_candidates = [
            k for k in range(n)
            if k != a and (not meta["preplaced"][k]) and meta["boundary"][k] == 0
        ]
        if not donor_candidates:
            return

        donor_candidates.sort(key=edge_distance)
        donor_candidates = donor_candidates[: min(self.boundary_edge_swap_topk, len(donor_candidates))]

        acx, acy = self.center(layout[a])
        ax, ay, aw, ah = layout[a]

        trial_candidates = []
        for b in donor_candidates:
            bcx, bcy = self.center(layout[b])
            bx, by, bw, bh = layout[b]

            # Candidate 1: pure center swap.
            t1 = [list(p) for p in layout]
            t1[a][0] = bcx - 0.5 * aw
            t1[a][1] = bcy - 0.5 * ah
            t1[b][0] = acx - 0.5 * bw
            t1[b][1] = acy - 0.5 * bh
            trial_candidates.append((b, "center_swap", t1))

            # Candidate 2: swap, then align A to the old bbox edge only. This is
            # not preseed: it does not create a new outside frame. It just uses
            # the current bbox edge as a target and rejects if bbox still grows.
            t2 = [list(p) for p in t1]
            if code & 1:
                t2[a][0] = x0
            if code & 2:
                t2[a][0] = x1 - aw
            if code & 4:
                t2[a][1] = y1 - ah
            if code & 8:
                t2[a][1] = y0
            trial_candidates.append((b, "edge_align", t2))

        best = None
        best_score = float("inf")

        for _, _, trial in trial_candidates:
            # Hard locks are projected before evaluating the local guard because
            # preplaced/fixed dimensions should not be counted as candidate merit.
            self.apply_locks(trial, meta)

            trial_bbox = max(self.bbox_area(trial), EPS)
            trial_hpwl = self.hpwl_proxy(trial, b2b_connectivity, p2b_connectivity, pins_pos)
            trial_boundary_pen = self.boundary_penalty(trial, meta, total_area)
            trial_boundary_count = self.boundary_violation_count(trial, meta, total_area)
            trial_cluster_count = self.cluster_violation_count(trial, meta)
            trial_cluster_pen = self.cluster_penalty(trial, meta)
            trial_overlap = self.overlap_penalty(trial) / total_area

            boundary_count_gain = base_boundary_count - trial_boundary_count
            boundary_pen_gain = base_boundary_pen - trial_boundary_pen

            # Must genuinely improve boundary. Count improvement is preferred;
            # continuous penalty improvement is allowed for tolerance edge cases.
            if boundary_count_gain <= 0 and boundary_pen_gain <= 1e-5:
                continue

            # Soft-repair moves may temporarily pay a small HPWL/bbox price, but
            # they cannot become macro moves. More boundary gain gets a slightly
            # larger budget, still capped to remain local.
            gain_bonus = max(0, boundary_count_gain - 1)
            bbox_limit = base_bbox * (1.0 + self.boundary_edge_swap_bbox_rel + 0.005 * gain_bonus)
            hpwl_limit = base_hpwl * (1.0 + self.boundary_edge_swap_hpwl_rel + 0.02 * gain_bonus) + 1e-9

            if trial_bbox > bbox_limit:
                continue
            if base_hpwl > EPS and trial_hpwl > hpwl_limit:
                continue
            if trial_cluster_count > base_cluster_count + self.boundary_edge_swap_cluster_add:
                continue
            if trial_overlap > max(base_overlap + 1e-6, base_overlap * 1.10 + 1e-8):
                continue

            score = (
                12.0 * trial_boundary_count
                + 4.0 * trial_boundary_pen
                + 1.5 * trial_cluster_count
                + 1.0 * trial_cluster_pen
                + 80.0 * trial_overlap
                + 0.0065 * trial_hpwl / math.sqrt(max(total_area, 1.0))
                + 1.0 * trial_bbox / max(total_area, EPS)
            )

            if score < best_score:
                best_score = score
                best = trial

        if best is not None:
            for i in range(n):
                layout[i] = list(best[i])

    def boundary_swap_snap_move(
        self,
        layout,
        meta,
        area_targets: torch.Tensor,
        rng: random.Random,
    ) -> None:
        """
        Boundary-aware swap:
            pick a boundary block with high miss,
            swap it with a block already close to the desired side,
            then snap the boundary block.
        """
        total_area = self.total_area(area_targets)
        bnd = [
            (self.boundary_miss_value(layout, meta, i, total_area), i)
            for i in range(len(layout))
            if meta["boundary"][i] != 0 and not meta["preplaced"][i]
        ]
        bnd = [(m, i) for m, i in bnd if m > 1e-8]
        if not bnd:
            return

        bnd.sort(reverse=True)
        _, i = rng.choice(bnd[: min(5, len(bnd))])
        code = meta["boundary"][i]

        x0, y0, x1, y1 = self.bbox(layout)

        def edge_distance(k: int) -> float:
            p = layout[k]
            vals = []
            if code & 1:
                vals.append(abs(p[0] - x0))
            if code & 2:
                vals.append(abs((p[0] + p[2]) - x1))
            if code & 4:
                vals.append(abs((p[1] + p[3]) - y1))
            if code & 8:
                vals.append(abs(p[1] - y0))
            return min(vals) if vals else float("inf")

        movable = [
            k for k in range(len(layout))
            if k != i and not meta["preplaced"][k]
        ]
        if not movable:
            return

        movable.sort(key=edge_distance)
        j = rng.choice(movable[: min(6, len(movable))])

        ci = self.center(layout[i])
        cj = self.center(layout[j])

        layout[i][0] = cj[0] - 0.5 * layout[i][2]
        layout[i][1] = cj[1] - 0.5 * layout[i][3]
        layout[j][0] = ci[0] - 0.5 * layout[j][2]
        layout[j][1] = ci[1] - 0.5 * layout[j][3]

        self.snap_block_to_boundary(layout, meta, i)

    def cluster_compact_move(self, layout, meta, rng: random.Random) -> None:
        groups = {}

        for i, gid in enumerate(meta["cluster"]):
            if gid > 0 and not meta["preplaced"][i]:
                groups.setdefault(gid, []).append(i)

        valid = [members for members in groups.values() if len(members) >= 2]

        if not valid:
            return

        members = rng.choice(valid)

        cx = sum(layout[i][0] + 0.5 * layout[i][2] for i in members) / len(members)
        cy = sum(layout[i][1] + 0.5 * layout[i][3] for i in members) / len(members)

        members = sorted(
            members,
            key=lambda i: layout[i][2] * layout[i][3],
            reverse=True,
        )

        total_area = sum(max(layout[i][2] * layout[i][3], EPS) for i in members)
        row_limit = max(math.sqrt(total_area), EPS)

        local = {}
        x = 0.0
        y = 0.0
        row_h = 0.0

        for i in members:
            w = layout[i][2]
            h = layout[i][3]

            if x > 0.0 and x + w > row_limit:
                x = 0.0
                y += row_h
                row_h = 0.0

            local[i] = (x, y)
            x += w
            row_h = max(row_h, h)

        max_x = max(local[i][0] + layout[i][2] for i in members)
        max_y = max(local[i][1] + layout[i][3] for i in members)

        ox = cx - 0.5 * max_x
        oy = cy - 0.5 * max_y

        for i in members:
            lx, ly = local[i]
            layout[i][0] = ox + lx
            layout[i][1] = oy + ly

    def cluster_anchor_attach_move(
        self,
        layout,
        meta,
        rng: random.Random,
        area_targets: torch.Tensor,
        b2b_connectivity: torch.Tensor,
        p2b_connectivity: torch.Tensor,
        pins_pos: torch.Tensor,
    ) -> None:
        """Conservative single-block cluster repair.

        Failed experiment recap:
            - Moving an entire disconnected component was too strong.
            - It could enlarge bbox, ruin HPWL, and drag boundary blocks inward.

        This move is intentionally smaller:
            - choose a cluster with more than one connected component;
            - choose ONE movable non-boundary block from a disconnected component;
            - attach it to an anchor block from the same cluster;
            - never move boundary-constrained blocks;
            - accept only if cluster improves and boundary / bbox / HPWL stay safe.
        """
        groups = self.cluster_groups(meta)
        groups = {gid: members for gid, members in groups.items() if len(members) >= 2}
        if not groups:
            return

        total_area = self.total_area(area_targets)
        base_bbox = max(self.bbox_area(layout), EPS)
        base_hpwl = self.hpwl_proxy(layout, b2b_connectivity, p2b_connectivity, pins_pos)
        base_boundary_count = self.boundary_violation_count(layout, meta, total_area)
        base_boundary_pen = self.boundary_penalty(layout, meta, total_area)
        base_cluster_count = self.cluster_violation_count(layout, meta)
        base_cluster_pen = self.cluster_penalty(layout, meta)
        base_overlap = self.overlap_penalty(layout) / total_area

        if base_cluster_count <= 0 and base_cluster_pen <= 1e-10:
            return

        def component_lists(members: List[int]) -> List[List[int]]:
            parent = {i: i for i in members}

            def find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a

            def union(a, b):
                ra = find(a)
                rb = find(b)
                if ra != rb:
                    parent[rb] = ra

            for ia in range(len(members)):
                for ib in range(ia + 1, len(members)):
                    a = members[ia]
                    b = members[ib]
                    if self.edge_touch(layout[a], layout[b]):
                        union(a, b)

            comps: Dict[int, List[int]] = {}
            for m in members:
                comps.setdefault(find(m), []).append(m)
            return list(comps.values())

        scored_groups = []
        for gid, members in groups.items():
            comps = component_lists(members)
            if len(comps) <= 1:
                continue
            # Higher component count and larger local cluster penalty are higher priority.
            scored_groups.append((len(comps), gid, members, comps))

        if not scored_groups:
            return

        scored_groups.sort(reverse=True, key=lambda x: x[0])
        _, _, members, comps = rng.choice(scored_groups[: min(4, len(scored_groups))])

        # Anchor component: prefer the largest connected component.
        comps.sort(key=len, reverse=True)
        main_comp = set(comps[0])

        # If the cluster has boundary blocks, use them as anchors but never move them.
        boundary_anchors = [
            i for i in members
            if meta["boundary"][i] != 0 and not meta["preplaced"][i]
        ]

        anchor_pool = boundary_anchors if boundary_anchors else list(main_comp)
        if not anchor_pool:
            return

        # Move only a non-boundary block outside the main component. If none exists,
        # use any movable non-boundary cluster member, but still keep it single-block.
        move_pool = [
            i for comp in comps[1:]
            for i in comp
            if (not meta["preplaced"][i]) and meta["boundary"][i] == 0
        ]
        if not move_pool:
            move_pool = [
                i for i in members
                if i not in main_comp and (not meta["preplaced"][i]) and meta["boundary"][i] == 0
            ]
        if not move_pool:
            return

        # Prefer smaller blocks because they are easier for legalizer to absorb.
        move_pool.sort(key=lambda i: layout[i][2] * layout[i][3])
        a = rng.choice(move_pool[: min(5, len(move_pool))])

        acx, acy = self.center(layout[a])
        anchor_pool.sort(
            key=lambda b: (self.center(layout[b])[0] - acx) ** 2
            + (self.center(layout[b])[1] - acy) ** 2
        )
        anchor_pool = anchor_pool[: min(self.cluster_anchor_topk, len(anchor_pool))]

        ax, ay, aw, ah = layout[a]
        trial_candidates = []

        for b in anchor_pool:
            bx, by, bw, bh = layout[b]
            bcx, bcy = self.center(layout[b])

            rects = [
                (bx - aw, bcy - 0.5 * ah, aw, ah),
                (bx + bw, bcy - 0.5 * ah, aw, ah),
                (bcx - 0.5 * aw, by - ah, aw, ah),
                (bcx - 0.5 * aw, by + bh, aw, ah),
            ]

            for rect in rects:
                trial = [list(p) for p in layout]
                trial[a] = list(rect)
                trial_candidates.append(trial)

        best = None
        best_score = float("inf")

        for trial in trial_candidates:
            self.apply_locks(trial, meta)

            trial_bbox = max(self.bbox_area(trial), EPS)
            trial_hpwl = self.hpwl_proxy(trial, b2b_connectivity, p2b_connectivity, pins_pos)
            trial_boundary_count = self.boundary_violation_count(trial, meta, total_area)
            trial_boundary_pen = self.boundary_penalty(trial, meta, total_area)
            trial_cluster_count = self.cluster_violation_count(trial, meta)
            trial_cluster_pen = self.cluster_penalty(trial, meta)
            trial_overlap = self.overlap_penalty(trial) / total_area

            cluster_count_gain = base_cluster_count - trial_cluster_count
            cluster_pen_gain = base_cluster_pen - trial_cluster_pen

            # Must actually improve cluster, either by component count or by
            # continuous compactness. Count improvement is preferred.
            if cluster_count_gain <= 0 and cluster_pen_gain <= 1e-5:
                continue

            # Do not fix cluster by breaking boundary.
            if trial_boundary_count > base_boundary_count + self.cluster_anchor_boundary_add:
                continue
            if trial_boundary_pen > base_boundary_pen + 0.05:
                continue

            gain_bonus = max(0, cluster_count_gain - 1)
            bbox_limit = base_bbox * (1.0 + self.cluster_anchor_bbox_rel + 0.005 * gain_bonus)
            hpwl_limit = base_hpwl * (1.0 + self.cluster_anchor_hpwl_rel + 0.02 * gain_bonus) + 1e-9

            if trial_bbox > bbox_limit:
                continue
            if base_hpwl > EPS and trial_hpwl > hpwl_limit:
                continue
            if trial_overlap > max(base_overlap + 1e-6, base_overlap * 1.10 + 1e-8):
                continue

            score = (
                12.0 * trial_cluster_count
                + 4.0 * trial_cluster_pen
                + 2.5 * trial_boundary_count
                + 2.0 * trial_boundary_pen
                + 80.0 * trial_overlap
                + 0.0065 * trial_hpwl / math.sqrt(max(total_area, 1.0))
                + 1.0 * trial_bbox / max(total_area, EPS)
            )

            if score < best_score:
                best_score = score
                best = trial

        if best is not None:
            for i in range(len(layout)):
                layout[i] = list(best[i])

    def cluster_attach_move(
        self,
        layout,
        meta,
        rng: random.Random,
        area_targets: torch.Tensor,
        b2b_connectivity: torch.Tensor,
        p2b_connectivity: torch.Tensor,
        pins_pos: torch.Tensor,
    ) -> None:
        """Attach one disconnected cluster member to another same-cluster member."""
        groups = self.cluster_groups(meta)
        groups = {gid: mem for gid, mem in groups.items() if len(mem) >= 2}
        if not groups:
            return

        # Prefer groups with multiple components.
        scored = []
        for gid, members in groups.items():
            comps = self.cluster_components(layout, members)
            if comps > 1:
                scored.append((comps, gid, members))
        if not scored:
            return

        scored.sort(reverse=True, key=lambda x: x[0])
        _, _, members = rng.choice(scored[: min(4, len(scored))])

        # Pick a movable member with no direct same-group touch if possible.
        isolated = []
        for a in members:
            if meta["preplaced"][a]:
                continue
            touch_count = sum(1 for b in members if b != a and self.edge_touch(layout[a], layout[b]))
            if touch_count == 0:
                isolated.append(a)

        movable_members = [i for i in members if not meta["preplaced"][i]]
        if not movable_members:
            return

        a = rng.choice(isolated if isolated else movable_members)

        acx, acy = self.center(layout[a])
        targets = [b for b in members if b != a]
        targets.sort(key=lambda b: (self.center(layout[b])[0] - acx) ** 2 + (self.center(layout[b])[1] - acy) ** 2)
        b = rng.choice(targets[: min(4, len(targets))])

        ax, ay, aw, ah = layout[a]
        bx, by, bw, bh = layout[b]
        bcx, bcy = self.center(layout[b])

        candidates = [
            (bx - aw, bcy - 0.5 * ah, aw, ah),      # left of b
            (bx + bw, bcy - 0.5 * ah, aw, ah),      # right of b
            (bcx - 0.5 * aw, by - ah, aw, ah),      # below b
            (bcx - 0.5 * aw, by + bh, aw, ah),      # above b
        ]

        best_rect = None
        best_score = float("inf")
        total_area = self.total_area(area_targets)

        for rect in candidates:
            trial = [list(p) for p in layout]
            trial[a] = list(rect)
            score = (
                50.0 * self.overlap_penalty(trial) / total_area
                + 1.0 * self.cluster_penalty(trial, meta)
                + 0.01 * self.hpwl_proxy(trial, b2b_connectivity, p2b_connectivity, pins_pos) / math.sqrt(total_area)
                + 0.1 * self.bbox_area(trial) / total_area
            )
            if score < best_score:
                best_score = score
                best_rect = rect

        if best_rect is not None:
            layout[a] = list(best_rect)

    def mib_normalize_move(
        self,
        layout,
        meta,
        area_targets: torch.Tensor,
        rng: random.Random,
    ) -> None:
        """
        More aggressive but area-safe MIB normalization.

        If a MIB group has area-compatible blocks, use one identical (w, h)
        for all movable members. Fixed/preplaced shape wins when present.
        """
        groups = self.mib_groups(meta)
        valid = [members for members in groups.values() if len(members) >= 2]

        if not valid:
            return

        members = rng.choice(valid)
        area_list = area_targets.detach().cpu().float().tolist()

        # First verify areas are compatible. A rational MIB group should satisfy this,
        # but keep the guard so the move never destroys area feasibility.
        areas = [max(float(area_list[i]), EPS) for i in members]
        ref_area = sorted(areas)[len(areas) // 2]
        area_compatible = all(abs(a - ref_area) / max(a, ref_area, EPS) <= 0.01 for a in areas)
        if not area_compatible:
            return

        immutable_shapes = []
        for i in members:
            if meta["fixed"][i] or meta["preplaced"][i]:
                w = float(layout[i][2])
                h = float(layout[i][3])
                if w > 0 and h > 0:
                    immutable_shapes.append((w, h))

        target_shape: Optional[Tuple[float, float]] = None

        if immutable_shapes:
            ref_w, ref_h = immutable_shapes[0]
            # If immutable shapes conflict, do not force a bad MIB repair.
            if any(abs(w - ref_w) > 1e-5 or abs(h - ref_h) > 1e-5 for w, h in immutable_shapes[1:]):
                return
            target_shape = (ref_w, ref_h)
        else:
            ratios = []
            for i in members:
                w = max(float(layout[i][2]), EPS)
                h = max(float(layout[i][3]), EPS)
                ratios.append(w / h)

            ratios.sort()
            ratio = ratios[len(ratios) // 2]
            ratio = min(max(ratio, self.min_shape_ratio), self.max_shape_ratio)

            target_w = math.sqrt(ref_area * ratio)
            target_h = ref_area / max(target_w, EPS)
            target_shape = (target_w, target_h)

        target_w, target_h = target_shape
        target_area = target_w * target_h

        for i in members:
            if meta["fixed"][i] or meta["preplaced"][i]:
                continue

            original_area = max(float(area_list[i]), EPS)
            if abs(original_area - target_area) / original_area > 0.01:
                continue

            cx, cy = self.center(layout[i])
            layout[i][2] = target_w
            layout[i][3] = target_h
            layout[i][0] = cx - 0.5 * target_w
            layout[i][1] = cy - 0.5 * target_h

    def hpwl_pull_move(
        self,
        layout,
        meta,
        rng: random.Random,
        b2b_connectivity: torch.Tensor,
        p2b_connectivity: torch.Tensor,
        pins_pos: torch.Tensor,
        step_frac: float,
    ) -> None:
        n = len(layout)
        movable = [i for i in range(n) if not meta["preplaced"][i]]

        if not movable:
            return

        i = rng.choice(movable)
        centers = [self.center(p) for p in layout]

        sx = 0.0
        sy = 0.0
        sw = 0.0

        for edge in self.rows(b2b_connectivity):
            if len(edge) < 3 or int(edge[0]) < 0:
                continue

            a = int(edge[0])
            b = int(edge[1])
            w = abs(float(edge[2]))

            if a == i and 0 <= b < n:
                sx += w * centers[b][0]
                sy += w * centers[b][1]
                sw += w
            elif b == i and 0 <= a < n:
                sx += w * centers[a][0]
                sy += w * centers[a][1]
                sw += w

        pins = self.rows(pins_pos)

        for edge in self.rows(p2b_connectivity):
            if len(edge) < 3 or int(edge[0]) < 0:
                continue

            pin = int(edge[0])
            block = int(edge[1])
            w = abs(float(edge[2]))

            if block == i and 0 <= pin < len(pins):
                sx += w * float(pins[pin][0])
                sy += w * float(pins[pin][1])
                sw += w

        if sw <= EPS:
            return

        tx = sx / sw
        ty = sy / sw

        cx, cy = centers[i]
        alpha = 0.35 * max(0.10, 1.0 - step_frac)

        ncx = cx + alpha * (tx - cx)
        ncy = cy + alpha * (ty - cy)

        layout[i][0] = ncx - 0.5 * layout[i][2]
        layout[i][1] = ncy - 0.5 * layout[i][3]

    def compact_move(self, layout, meta, rng: random.Random, step_frac: float) -> None:
        movable = [i for i in range(len(layout)) if not meta["preplaced"][i]]

        if not movable:
            return

        i = rng.choice(movable)

        x0, y0, x1, y1 = self.bbox(layout)
        lc_x = 0.5 * (x0 + x1)
        lc_y = 0.5 * (y0 + y1)

        cx, cy = self.center(layout[i])
        alpha = 0.25 * max(0.10, 1.0 - step_frac)

        ncx = cx + alpha * (lc_x - cx)
        ncy = cy + alpha * (lc_y - cy)

        layout[i][0] = ncx - 0.5 * layout[i][2]
        layout[i][1] = ncy - 0.5 * layout[i][3]

    def smart_swap_move(
        self,
        layout,
        meta,
        rng: random.Random,
        area_targets: torch.Tensor,
        b2b_connectivity: torch.Tensor,
        p2b_connectivity: torch.Tensor,
        pins_pos: torch.Tensor,
    ) -> None:
        """Swap centers, but prefer movable blocks with similar area."""
        movable = [i for i in range(len(layout)) if not meta["preplaced"][i]]
        if len(movable) < 2:
            return

        areas = area_targets.detach().cpu().float().tolist()
        i = rng.choice(movable)
        ai = max(float(areas[i]), EPS)

        similar = []
        for j in movable:
            if j == i:
                continue
            aj = max(float(areas[j]), EPS)
            if abs(ai - aj) / max(ai, aj) <= 0.20:
                similar.append(j)

        pool = similar if similar else [j for j in movable if j != i]
        j = rng.choice(pool)

        ci = self.center(layout[i])
        cj = self.center(layout[j])

        layout[i][0] = cj[0] - 0.5 * layout[i][2]
        layout[i][1] = cj[1] - 0.5 * layout[i][3]

        layout[j][0] = ci[0] - 0.5 * layout[j][2]
        layout[j][1] = ci[1] - 0.5 * layout[j][3]

    # Backward-compatible name. Keep it available but route to smart swap.
    def swap_centers_move(self, layout, meta, rng: random.Random) -> None:
        movable = [i for i in range(len(layout)) if not meta["preplaced"][i]]
        if len(movable) < 2:
            return
        i, j = rng.sample(movable, 2)
        ci = self.center(layout[i])
        cj = self.center(layout[j])
        layout[i][0] = cj[0] - 0.5 * layout[i][2]
        layout[i][1] = cj[1] - 0.5 * layout[i][3]
        layout[j][0] = ci[0] - 0.5 * layout[j][2]
        layout[j][1] = ci[1] - 0.5 * layout[j][3]

    # ══════════════════════════════════════════════════════════════════════
    # Dynamic move selection
    # ══════════════════════════════════════════════════════════════════════
    def move_stats(self, layout, meta, area_targets: torch.Tensor) -> Dict[str, float]:
        total_area = self.total_area(area_targets)
        boundary = self.boundary_penalty(layout, meta, total_area)
        cluster = self.cluster_penalty(layout, meta)
        mib = self.mib_penalty(layout, meta)
        overlap = self.overlap_penalty(layout) / total_area

        area_bad = 0.0
        areas = area_targets.detach().cpu().float().tolist()
        for i, p in enumerate(layout):
            if meta["fixed"][i] or meta["preplaced"][i]:
                continue
            target = max(float(areas[i]), EPS)
            actual = max(p[2] * p[3], EPS)
            rel = abs(actual - target) / target
            if rel > 0.01:
                area_bad += min(rel, 1.0)

        return {
            "boundary": boundary,
            "cluster": cluster,
            "mib": mib,
            "overlap": overlap,
            "area_bad": area_bad,
            "has_boundary": float(any(code != 0 for code in meta["boundary"])),
            "has_cluster": float(any(gid > 0 for gid in meta["cluster"])),
            "has_mib": float(any(gid > 0 for gid in meta["mib"])),
        }

    @staticmethod
    def weighted_choice(items: List[Tuple[str, float]], rng: random.Random) -> str:
        items = [(name, max(0.0, float(weight))) for name, weight in items]
        total = sum(weight for _, weight in items)
        if total <= EPS:
            return items[-1][0]

        r = rng.random() * total
        acc = 0.0
        for name, weight in items:
            acc += weight
            if r <= acc:
                return name
        return items[-1][0]

    def choose_move(self, layout, meta, area_targets: torch.Tensor, rng: random.Random) -> str:
        if not self.dynamic_moves:
            op = rng.random()
            if op < 0.20:
                return "boundary_snap"
            if op < 0.40:
                return "cluster_compact"
            if op < 0.55:
                return "mib_normalize"
            if op < 0.78:
                return "hpwl_pull"
            if op < 0.92:
                return "compact"
            return "smart_swap"

        s = self.move_stats(layout, meta, area_targets)

        items: List[Tuple[str, float]] = [
            ("area_repair", 0.05 + 8.0 * min(1.0, s["area_bad"])),
            ("overlap_repair", 0.10 + 25.0 * min(1.0, s["overlap"])),
            ("hpwl_pull", 0.70 if s["overlap"] < 0.10 else 0.25),
            ("compact", 0.45 if s["overlap"] < 0.03 else 0.05),
            ("smart_swap", 0.25),
        ]

        if s["has_boundary"]:
            if self.enable_boundary_edge_swap and self.boundary_edge_swap_weight_mult > 0.0:
                items.append((
                    "boundary_edge_swap",
                    self.boundary_edge_swap_weight_mult * (0.10 + 4.0 * min(1.0, s["boundary"])),
                ))
            items.append(("boundary_swap", 0.20 + 7.0 * min(1.0, s["boundary"])))
            items.append(("boundary_snap", 0.10 + 3.0 * min(1.0, s["boundary"])))

        if s["has_cluster"]:
            if self.enable_cluster_anchor_attach and self.cluster_anchor_weight_mult > 0.0:
                items.append((
                    "cluster_anchor_attach",
                    self.cluster_anchor_weight_mult * (0.08 + 3.0 * min(1.0, s["cluster"])),
                ))
            items.append(("cluster_attach", 0.20 + 5.0 * min(1.0, s["cluster"])))
            items.append(("cluster_compact", 0.15 + 2.5 * min(1.0, s["cluster"])))

        if s["has_mib"]:
            items.append(("mib_normalize", 0.15 + 6.0 * min(2.0, s["mib"])))

        return self.weighted_choice(items, rng)

    def mutate(
        self,
        layout,
        meta,
        rng: random.Random,
        area_targets: torch.Tensor,
        b2b_connectivity: torch.Tensor,
        p2b_connectivity: torch.Tensor,
        pins_pos: torch.Tensor,
        step_frac: float,
    ):
        new_layout = [list(p) for p in layout]

        move = self.choose_move(new_layout, meta, area_targets, rng)

        if move == "area_repair":
            self.area_repair_move(new_layout, meta, area_targets, rng)
        elif move == "overlap_repair":
            self.overlap_repair_move(new_layout, meta, rng)
        elif move == "boundary_edge_swap":
            self.boundary_edge_swap_move(
                new_layout,
                meta,
                area_targets,
                b2b_connectivity,
                p2b_connectivity,
                pins_pos,
                rng,
            )
        elif move == "boundary_swap":
            self.boundary_swap_snap_move(new_layout, meta, area_targets, rng)
        elif move == "boundary_snap":
            self.boundary_snap_move(new_layout, meta, rng)
        elif move == "cluster_anchor_attach":
            self.cluster_anchor_attach_move(
                new_layout,
                meta,
                rng,
                area_targets,
                b2b_connectivity,
                p2b_connectivity,
                pins_pos,
            )
        elif move == "cluster_attach":
            self.cluster_attach_move(
                new_layout,
                meta,
                rng,
                area_targets,
                b2b_connectivity,
                p2b_connectivity,
                pins_pos,
            )
        elif move == "cluster_compact":
            self.cluster_compact_move(new_layout, meta, rng)
        elif move == "mib_normalize":
            self.mib_normalize_move(new_layout, meta, area_targets, rng)
        elif move == "hpwl_pull":
            self.hpwl_pull_move(
                new_layout,
                meta,
                rng,
                b2b_connectivity,
                p2b_connectivity,
                pins_pos,
                step_frac,
            )
        elif move == "compact":
            self.compact_move(new_layout, meta, rng, step_frac)
        else:
            self.smart_swap_move(
                new_layout,
                meta,
                rng,
                area_targets,
                b2b_connectivity,
                p2b_connectivity,
                pins_pos,
            )

        # Keep non-negotiable hard constraints projected after every move.
        self.apply_locks(new_layout, meta)

        return new_layout

    # ══════════════════════════════════════════════════════════════════════
    # Simulated annealing loop
    # ══════════════════════════════════════════════════════════════════════
    def anneal(
        self,
        start_layout: List[Position],
        block_count: int,
        area_targets: torch.Tensor,
        b2b_connectivity: torch.Tensor,
        p2b_connectivity: torch.Tensor,
        pins_pos: torch.Tensor,
        constraints: torch.Tensor,
        target_positions: torch.Tensor,
    ) -> List[Position]:
        if self.steps <= 0:
            return start_layout

        meta = self.build_meta(block_count, constraints, target_positions)

        base = self.clone_layout(start_layout)
        self.apply_locks(base, meta)

        rng = random.Random(self.seed)

        global_best = [list(p) for p in base]
        global_best_score = self.proxy_score(
            global_best,
            area_targets,
            b2b_connectivity,
            p2b_connectivity,
            pins_pos,
            meta,
        )

        total_area = self.total_area(area_targets)
        jitter_scale = math.sqrt(total_area) * self.move_scale * 0.25

        for cand_id in range(self.candidates):
            current = [list(p) for p in base]

            if cand_id > 0:
                for i in range(block_count):
                    if meta["preplaced"][i]:
                        continue

                    current[i][0] += rng.gauss(0.0, jitter_scale * cand_id)
                    current[i][1] += rng.gauss(0.0, jitter_scale * cand_id)

                self.apply_locks(current, meta)

            current_score = self.proxy_score(
                current,
                area_targets,
                b2b_connectivity,
                p2b_connectivity,
                pins_pos,
                meta,
            )

            local_best = [list(p) for p in current]
            local_best_score = current_score

            for step in range(self.steps):
                frac = step / max(1, self.steps - 1)

                temp = self.temp_start * (
                    (self.temp_end / max(self.temp_start, EPS)) ** frac
                )

                proposal = self.mutate(
                    current,
                    meta,
                    rng,
                    area_targets,
                    b2b_connectivity,
                    p2b_connectivity,
                    pins_pos,
                    frac,
                )

                proposal_score = self.proxy_score(
                    proposal,
                    area_targets,
                    b2b_connectivity,
                    p2b_connectivity,
                    pins_pos,
                    meta,
                )

                delta = proposal_score - current_score

                if delta < 0:
                    accept = True
                else:
                    accept = rng.random() < math.exp(-delta / max(temp, EPS))

                if accept:
                    current = proposal
                    current_score = proposal_score

                    if current_score < local_best_score:
                        local_best = [list(p) for p in current]
                        local_best_score = current_score

            if local_best_score < global_best_score:
                global_best = [list(p) for p in local_best]
                global_best_score = local_best_score

        if self.verbose:
            print(f"[SA] best_raw_proxy={global_best_score:.6f}", file=sys.stderr)

        return self.to_positions(global_best)


class MyOptimizer(FloorplanOptimizer):
    """
    Analytic + soft-constraint-aware SA + Angela legalizer.

    No baseline fallback in normal operation.

    New in this version:
        - dynamic SA move selection
        - hard-repair moves for overlap/area
        - smarter boundary/cluster/MIB/swap moves
        - NEW: optional conservative boundary edge-swap repair
        - optional legalize-then-select among several SA final candidates
    """

    def __init__(self, verbose: bool = False):
        super().__init__(verbose=verbose)

        self.verbose = verbose

        self.analytic_optimizer = AnalyticOptimizer(verbose=verbose)
        self.legalizer = Legalization(verbose=verbose)

        self.sa_steps = int(os.environ.get("FLOORSET_SA_STEPS", "400"))
        self.sa_candidates = int(os.environ.get("FLOORSET_SA_CANDIDATES", "2"))
        self.sa_final_candidates = int(os.environ.get("FLOORSET_SA_FINAL_CANDIDATES", "3"))
        self.sa_seed = int(os.environ.get("FLOORSET_SA_SEED", "1234"))
        self.sa_temp_start = float(os.environ.get("FLOORSET_SA_TEMP_START", "1.0"))
        self.sa_temp_end = float(os.environ.get("FLOORSET_SA_TEMP_END", "0.005"))
        self.sa_move_scale = float(os.environ.get("FLOORSET_SA_MOVE_SCALE", "0.05"))
        self.sa_dynamic_moves = _env_bool("FLOORSET_SA_DYNAMIC_MOVES", "1")
        self.sa_dynamic_weights = _env_bool("FLOORSET_SA_DYNAMIC_WEIGHTS", "1")
        self.sa_min_shape_ratio = float(os.environ.get("FLOORSET_SA_MIN_SHAPE_RATIO", "0.25"))
        self.sa_max_shape_ratio = float(os.environ.get("FLOORSET_SA_MAX_SHAPE_RATIO", "4.0"))

        # Boundary edge-swap experiment. Defaults keep it on for this file, but
        # every knob can be disabled from the shell without editing code.
        self.sa_boundary_edge_swap = _env_bool("FLOORSET_SA_BOUNDARY_EDGE_SWAP", "1")
        self.sa_boundary_edge_swap_weight_mult = float(os.environ.get("FLOORSET_SA_BOUNDARY_EDGE_SWAP_WEIGHT", "1.0"))
        self.sa_boundary_edge_swap_bbox_rel = float(os.environ.get("FLOORSET_SA_BOUNDARY_EDGE_SWAP_BBOX_REL", "0.01"))
        self.sa_boundary_edge_swap_hpwl_rel = float(os.environ.get("FLOORSET_SA_BOUNDARY_EDGE_SWAP_HPWL_REL", "0.05"))
        self.sa_boundary_edge_swap_cluster_add = float(os.environ.get("FLOORSET_SA_BOUNDARY_EDGE_SWAP_CLUSTER_ADD", "1.0"))
        self.sa_boundary_edge_swap_topk = int(os.environ.get("FLOORSET_SA_BOUNDARY_EDGE_SWAP_TOPK", "8"))

        # Conservative cluster-anchor repair. This is NOT the failed component
        # macro move: it moves only one non-boundary block and requires cluster
        # improvement without boundary damage.
        self.sa_cluster_anchor_attach = _env_bool("FLOORSET_SA_CLUSTER_ANCHOR_ATTACH", "1")
        self.sa_cluster_anchor_weight_mult = float(os.environ.get("FLOORSET_SA_CLUSTER_ANCHOR_WEIGHT", "0.7"))
        self.sa_cluster_anchor_bbox_rel = float(os.environ.get("FLOORSET_SA_CLUSTER_ANCHOR_BBOX_REL", "0.02"))
        self.sa_cluster_anchor_hpwl_rel = float(os.environ.get("FLOORSET_SA_CLUSTER_ANCHOR_HPWL_REL", "0.06"))
        self.sa_cluster_anchor_boundary_add = float(os.environ.get("FLOORSET_SA_CLUSTER_ANCHOR_BOUNDARY_ADD", "0.0"))
        self.sa_cluster_anchor_topk = int(os.environ.get("FLOORSET_SA_CLUSTER_ANCHOR_TOPK", "6"))

        # Portfolio final selection: final candidates rotate among stable-like,
        # boundary-only, cluster-only, and both-enabled branches. This keeps a
        # stable branch in the candidate pool while still testing the new moves.
        self.sa_portfolio = _env_bool("FLOORSET_SA_PORTFOLIO", "1")
        self.sa_include_base_candidate = _env_bool("FLOORSET_SA_INCLUDE_BASE_CANDIDATE", "1")

        self.sa = self.make_sa(self.sa_seed)

    def make_sa(
        self,
        seed: int,
        enable_boundary_edge_swap: Optional[bool] = None,
        enable_cluster_anchor_attach: Optional[bool] = None,
    ) -> SoftConstraintAwareSA:
        if enable_boundary_edge_swap is None:
            enable_boundary_edge_swap = self.sa_boundary_edge_swap
        if enable_cluster_anchor_attach is None:
            enable_cluster_anchor_attach = self.sa_cluster_anchor_attach

        return SoftConstraintAwareSA(
            steps=self.sa_steps,
            candidates=self.sa_candidates,
            seed=seed,
            temp_start=self.sa_temp_start,
            temp_end=self.sa_temp_end,
            move_scale=self.sa_move_scale,
            verbose=self.verbose,
            dynamic_moves=self.sa_dynamic_moves,
            dynamic_weights=self.sa_dynamic_weights,
            min_shape_ratio=self.sa_min_shape_ratio,
            max_shape_ratio=self.sa_max_shape_ratio,
            enable_boundary_edge_swap=enable_boundary_edge_swap,
            boundary_edge_swap_weight_mult=self.sa_boundary_edge_swap_weight_mult,
            boundary_edge_swap_bbox_rel=self.sa_boundary_edge_swap_bbox_rel,
            boundary_edge_swap_hpwl_rel=self.sa_boundary_edge_swap_hpwl_rel,
            boundary_edge_swap_cluster_add=self.sa_boundary_edge_swap_cluster_add,
            boundary_edge_swap_topk=self.sa_boundary_edge_swap_topk,
            enable_cluster_anchor_attach=enable_cluster_anchor_attach,
            cluster_anchor_weight_mult=self.sa_cluster_anchor_weight_mult,
            cluster_anchor_bbox_rel=self.sa_cluster_anchor_bbox_rel,
            cluster_anchor_hpwl_rel=self.sa_cluster_anchor_hpwl_rel,
            cluster_anchor_boundary_add=self.sa_cluster_anchor_boundary_add,
            cluster_anchor_topk=self.sa_cluster_anchor_topk,
        )

    def legalize(
        self,
        block_count: int,
        area_targets: torch.Tensor,
        b2b_connectivity: torch.Tensor,
        p2b_connectivity: torch.Tensor,
        pins_pos: torch.Tensor,
        constraints: torch.Tensor,
        floorplan: List[Position],
        target_positions: torch.Tensor,
    ) -> List[Position]:
        return self.legalizer.legalization_checker(
            block_count,
            area_targets,
            b2b_connectivity,
            p2b_connectivity,
            pins_pos,
            constraints,
            floorplan,
            target_positions,
        )

    def solve(
        self,
        block_count: int,
        area_targets: torch.Tensor,
        b2b_connectivity: torch.Tensor,
        p2b_connectivity: torch.Tensor,
        pins_pos: torch.Tensor,
        constraints: torch.Tensor,
        target_positions: torch.Tensor = None,
    ) -> List[Position]:
        if block_count == 0:
            return []

        if target_positions is None:
            target_positions = torch.zeros((block_count, 4), dtype=torch.float64)

        # 1. teammate analytic initial placement
        analytic_floorplan = self.analytic_optimizer.analytic_solver(
            block_count,
            area_targets,
            b2b_connectivity,
            p2b_connectivity,
            pins_pos,
            constraints,
            target_positions,
        )

        # 2. first legalization: start SA from a feasible-ish layout.
        first_legalized = self.legalize(
            block_count,
            area_targets,
            b2b_connectivity,
            p2b_connectivity,
            pins_pos,
            constraints,
            analytic_floorplan,
            target_positions,
        )

        # SA off: pure analytic + legalizer baseline.
        if self.sa_steps <= 0:
            return first_legalized

        best_layout = None
        best_score = float("inf")

        # Optional safety baseline: the first legalizer output is included in
        # final proxy selection. It prevents an experimental SA branch from
        # returning something obviously worse when all new moves are unhelpful.
        if self.sa_include_base_candidate:
            try:
                meta0 = self.sa.build_meta(block_count, constraints, target_positions)
                base_score = self.sa.proxy_score(
                    self.sa.clone_layout(first_legalized),
                    area_targets,
                    b2b_connectivity,
                    p2b_connectivity,
                    pins_pos,
                    meta0,
                )
                best_layout = first_legalized
                best_score = base_score
                if self.verbose:
                    print(
                        f"[SA-final] candidate=base, legalized_proxy={base_score:.6f}",
                        file=sys.stderr,
                    )
            except Exception as exc:
                if self.verbose:
                    print(f"[SA-final] base candidate failed: {exc}", file=sys.stderr)

        # 3. Legalized-candidate selection:
        #    generate several SA results, legalize each, then select the best
        #    legalized proxy. This is not a baseline fallback; all candidates are
        #    SA-generated candidates. The only fallback is if all candidates crash.
        final_cands = max(1, self.sa_final_candidates)
        for k in range(final_cands):
            if self.sa_portfolio:
                # 0: stable-like branch, 1: boundary only, 2: cluster only, 3: both.
                mode = k % 4
                edge_on = self.sa_boundary_edge_swap and mode in (1, 3)
                cluster_on = self.sa_cluster_anchor_attach and mode in (2, 3)
                branch_tag = ["stable", "boundary", "cluster", "both"][mode]
            else:
                edge_on = self.sa_boundary_edge_swap
                cluster_on = self.sa_cluster_anchor_attach
                branch_tag = "default"

            sa_runner = self.make_sa(
                self.sa_seed + 7919 * k,
                enable_boundary_edge_swap=edge_on,
                enable_cluster_anchor_attach=cluster_on,
            )

            try:
                sa_floorplan = sa_runner.anneal(
                    first_legalized,
                    block_count,
                    area_targets,
                    b2b_connectivity,
                    p2b_connectivity,
                    pins_pos,
                    constraints,
                    target_positions,
                )

                legalized_candidate = self.legalize(
                    block_count,
                    area_targets,
                    b2b_connectivity,
                    p2b_connectivity,
                    pins_pos,
                    constraints,
                    sa_floorplan,
                    target_positions,
                )

                meta = sa_runner.build_meta(block_count, constraints, target_positions)
                candidate_score = sa_runner.proxy_score(
                    sa_runner.clone_layout(legalized_candidate),
                    area_targets,
                    b2b_connectivity,
                    p2b_connectivity,
                    pins_pos,
                    meta,
                )

                if self.verbose:
                    print(
                        f"[SA-final] candidate={k}({branch_tag}), legalized_proxy={candidate_score:.6f}",
                        file=sys.stderr,
                    )

                if candidate_score < best_score:
                    best_score = candidate_score
                    best_layout = legalized_candidate

            except Exception as exc:
                if self.verbose:
                    print(f"[SA-final] candidate={k} failed: {exc}", file=sys.stderr)

        if best_layout is not None:
            return best_layout

        # Emergency only: avoid evaluator crash if every SA branch fails.
        return first_legalized


class Optimizer(MyOptimizer):
    pass
