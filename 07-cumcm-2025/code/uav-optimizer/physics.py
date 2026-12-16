# physics.py
import numpy as np

G = np.array([0.0, 0.0, -9.81], dtype=float)
CLOUD_SINK = np.array([0.0, 0.0, -3.0], dtype=float)  # m/s downward after burst

def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v

def missile_pos(m0, t):
    v = 300.0
    dir_to_origin = unit(m0)
    return m0 - v * t * dir_to_origin

def uav_pos(u0, h_hat, v_uav, t):
    return u0 + v_uav * t * h_hat

def bomb_traj(u0, h_hat, v_uav, tr, t):
    dt = np.maximum(0.0, t - tr)
    pos_r = uav_pos(u0, h_hat, v_uav, tr)
    v0 = v_uav * h_hat
    return pos_r + np.outer(dt, v0) + 0.5 * np.outer(dt**2, G)

def cloud_center(u0, h_hat, v_uav, tr, tfuse, t):
    tb = tr + tfuse
    ptb = bomb_traj(u0, h_hat, v_uav, tr, np.array([tb]))[0]
    dt = np.maximum(0.0, t - tb)
    return ptb + np.outer(dt, CLOUD_SINK)

def line_seg_point_sqdist(a, b, p):
    ab = b - a
    t = np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-12)
    t = np.clip(t, 0.0, 1.0)
    proj = a + t * ab
    d = p - proj
    return np.dot(d, d)

def los_intersects_sphere(m, g, c, R):
    return line_seg_point_sqdist(m, g, c) <= R*R + 1e-9

def cover_mask_over_time(m0, g, u0, h_hat, v_uav, tr, tfuse, R, t_grid):
    mpos = np.array([missile_pos(m0, t) for t in t_grid])
    cc = cloud_center(u0, h_hat, v_uav, tr, tfuse, t_grid)
    mask = np.zeros(len(t_grid), dtype=bool)
    for i, t in enumerate(t_grid):
        if t < tr + tfuse or t > tr + tfuse + 20.0:
            continue
        if cc[i][2] <= 0.0:
            continue
        if los_intersects_sphere(mpos[i], g, cc[i], R):
            mask[i] = True
    return mask

def mask_to_intervals(mask, t_grid):
    intervals = []
    if not np.any(mask):
        return intervals
    start = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = t_grid[i]
        if (not flag) and (start is not None):
            end = t_grid[i-1]
            intervals.append((start, end))
            start = None
    if start is not None:
        intervals.append((start, t_grid[-1]))
    merged = []
    for s,e in intervals:
        if len(merged) and s - merged[-1][1] <= 1e-6:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s,e))
    return merged

def intervals_length(intervals):
    return sum(max(0.0, e - s) for s,e in intervals)
