# -*- coding: utf-8 -*-
r"""
link_manager.py — 毫秒级接入判据器（Hermite 状态插值 + 多普勒三次样条可选）
================================================================
判据（在每个 1 秒窗口内以 ms_step 走样）：
1) 多普勒残差：|meas_dopp(t_ms) - pred_dopp_stale(t_ms)| <= residual_threshold_hz
   其中 pred_dopp_stale 基于“终端 6 小时前的星历（陈旧历元）外推”的几何 + 载频。
2) 波束指向误差：angle( LOS_true(t_ms), LOS_pred_stale(t_ms) ) <= beamwidth_deg * pointing_fraction

- 终端/精确星历（true）：支持 Hermite（三次，位置+速度）或线性插值。
- 测量多普勒：支持 "cubic"（Catmull–Rom/Hermite 形式）或 "linear"。
- 陈旧轨道（stale）：默认“陈旧历元真值 + 匀速外推”，也可通过回调替换为 SGP4/高阶外推。
- 判成即停：任意毫秒满足两条阈值 ⇒ success=1，后续 update() 返回 DONE。
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional, Dict, Tuple
import math

try:
    import numpy as np
except Exception:
    np = None

C_KM_S = 299792.458  # 光速 km/s


@dataclass
class MsJudgeConfig:
    carrier_freq_hz: float = 12e9
    delta_f_sc_hz: float = 120_000.0
    residual_threshold_ratio: float = 0.02
    beamwidth_deg: float = 5.0
    pointing_fraction: float = 0.1
    ms_step: int = 5
    stale_epoch_offset_s: float = 6 * 3600.0
    emit_ms_detail: bool = False
    # 插值选项
    interp_mode: str = "hermite"       # "hermite" | "linear"  用于 终端/真值 状态
    meas_interp_mode: str = "cubic"    # "cubic" | "linear"    用于 多普勒测量


# ---------- 向量小工具 ----------
def _unit(v):
    if np is None:
        n = math.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
        return (0.0, 0.0, 0.0) if n < 1e-12 else (v[0]/n, v[1]/n, v[2]/n)
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return (np.zeros(3) if n < 1e-12 else v / n)

def _dot(a, b):
    if np is None:
        return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
    return float(np.dot(a, b))

def _sub(a, b):
    if np is None:
        return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
    return (np.asarray(a) - np.asarray(b))

def _add(a, b):
    if np is None:
        return (a[0]+b[0], a[1]+b[1], a[2]+b[2])
    return (np.asarray(a) + np.asarray(b))

def _scale(a, s):
    if np is None:
        return (a[0]*s, a[1]*s, a[2]*s)
    return (np.asarray(a) * float(s))

def _angle_deg(u, v):
    c = max(-1.0, min(1.0, _dot(_unit(u), _unit(v))))
    return math.degrees(math.acos(c))

def _lerp(a: float, b: float, alpha: float) -> float:
    return float(a + (b - a) * alpha)

# ---- 三次 Hermite（位置+速度一致）插值，用于状态 r,v ----
def _hermite_state(r0, v0, r1, v1, alpha, dt=1.0):
    a = float(alpha)
    h00 = 2*a**3 - 3*a**2 + 1
    h10 = a**3 - 2*a**2 + a
    h01 = -2*a**3 + 3*a**2
    h11 = a**3 - a**2
    r = _add(_add(_scale(r0, h00), _scale(v0, h10*dt)),
             _add(_scale(r1, h01), _scale(v1, h11*dt)))
    h00p = 6*a**2 - 6*a
    h10p = 3*a**2 - 4*a + 1
    h01p = -6*a**2 + 6*a
    h11p = 3*a**2 - 2*a
    dr_dalpha = _add(_add(_scale(r0, h00p), _scale(v0, h10p*dt)),
                     _add(_scale(r1, h01p), _scale(v1, h11p*dt)))
    v = _scale(dr_dalpha, 1.0/dt)
    return r, v

# ---- 多普勒三次样条（Catmull–Rom / Hermite 形式） ----
def _cubic_meas(y_m1, y0, y1, y2, alpha) -> Optional[float]:
    """
    在 [t0, t1] 上插值，已知 y(t-1), y(t0), y(t1), y(t+2)，单位间隔（秒）。
    若端点缺失，回退到一侧导数或线性。
    """
    if y0 is None or y1 is None:
        return None
    a = float(alpha)
    # 估计端点导数（Catmull-Rom: m0=(y1-y_-1)/2, m1=(y2-y0)/2），缺失则退化
    if y_m1 is None and y2 is None:
        # 最保守：线性
        return _lerp(float(y0), float(y1), a)
    if y_m1 is None:
        m0 = float(y1 - y0)            # 单侧
    else:
        m0 = 0.5 * float(y1 - y_m1)
    if y2 is None:
        m1 = float(y1 - y0)
    else:
        m1 = 0.5 * float(y2 - y0)
    # Hermite 形式
    h00 = 2*a**3 - 3*a**2 + 1
    h10 = a**3 - 2*a**2 + a
    h01 = -2*a**3 + 3*a**2
    h11 = a**3 - a**2
    return float(h00*float(y0) + h10*m0 + h01*float(y1) + h11*m1)


class LinkManager:
    """
    回调：
    - get_precise_orbit(sid, t) -> (r_ecef_km, v_ecef_kmps)
    - get_terminal_state(t) -> (r_term_km, v_term_kmps)
    - get_measured_doppler(t_sec, sid) -> Optional[float]
      *注意：这里按“整秒”索取；本模块内部做插值（线性/三次）
    - get_stale_orbit(sid, t, t_epoch) -> (r_ecef_km, v_ecef_kmps) [可选]
    """
    def __init__(self,
                 cfg: MsJudgeConfig,
                 get_precise_orbit: Callable[[str, float], Tuple[Tuple[float, float, float], Tuple[float, float, float]]],
                 get_terminal_state: Callable[[float], Tuple[Tuple[float, float, float], Tuple[float, float, float]]],
                 get_measured_doppler: Callable[[float, str], Optional[float]],
                 get_stale_orbit: Optional[Callable[[str, float, float], Tuple[Tuple[float, float, float], Tuple[float, float, float]]]] = None):
        self.cfg = cfg
        self._get_true = get_precise_orbit
        self._get_term = get_terminal_state
        self._get_meas = get_measured_doppler
        self._get_stale = get_stale_orbit
        self._done = False
        self._lock_time_abs: Optional[float] = None

        self._res_thr_hz = abs(self.cfg.residual_threshold_ratio) * abs(self.cfg.delta_f_sc_hz)
        self._point_thr_deg = abs(self.cfg.beamwidth_deg) * abs(self.cfg.pointing_fraction)

    def update(self, t_sec: float, sid: Optional[str], blocked: bool = False, switched: bool = False) -> Dict:
        if self._done:
            return {"time": float(t_sec), "access_state": "DONE", "access_sid": sid,
                    "access_success": 1, "lock_time_s": self._lock_time_abs}

        if sid is None or blocked:
            return {"time": float(t_sec), "access_state": "JUDGE", "access_sid": sid,
                    "access_success": 0, "reason": "blocked_or_no_sid", "judge_ms_step": int(self.cfg.ms_step)}

        ms = max(1, int(self.cfg.ms_step))
        n = int(1000 / ms)
        first_pass_at_ms = None
        best_abs_res = float("inf")
        worst_point_err = 0.0

        # 陈旧历元
        t_epoch = float(t_sec) - float(self.cfg.stale_epoch_offset_s)

        # 端点（t, t+1）
        r_term_0, v_term_0 = self._get_term(float(t_sec))
        r_term_1, v_term_1 = self._get_term(float(t_sec + 1.0))
        r_true_0, v_true_0 = self._get_true(sid, float(t_sec))
        r_true_1, v_true_1 = self._get_true(sid, float(t_sec + 1.0))

        if self._get_stale is None:
            r_epoch, v_epoch = self._get_true(sid, float(t_epoch))
            def stale_at(tt: float):
                dt = float(tt - t_epoch)
                return _add(r_epoch, _scale(v_epoch, dt)), v_epoch
        else:
            def stale_at(tt: float):
                return self._get_stale(sid, float(tt), float(t_epoch))

        # 测量多普勒（按整秒取 4 个点，供三次样条/线性）
        y_m1 = self._get_meas(float(t_sec - 1.0), sid)
        y0   = self._get_meas(float(t_sec + 0.0), sid)
        y1   = self._get_meas(float(t_sec + 1.0), sid)
        y2   = self._get_meas(float(t_sec + 2.0), sid)

        ms_rows = []
        for k in range(n):
            tau = (k * ms) / 1000.0
            a = tau / 1.0

            # 终端/真值：Hermite or 线性
            if self.cfg.interp_mode == "hermite":
                r_term, v_term = _hermite_state(r_term_0, v_term_0, r_term_1, v_term_1, a, dt=1.0)
                r_true, v_true = _hermite_state(r_true_0, v_true_0, r_true_1, v_true_1, a, dt=1.0)
            else:
                r_term = _add(r_term_0, _scale(_sub(r_term_1, r_term_0), a))
                v_term = _add(v_term_0, _scale(_sub(v_term_1, v_term_0), a))
                r_true = _add(r_true_0, _scale(_sub(r_true_1, r_true_0), a))
                v_true = _add(v_true_0, _scale(_sub(v_true_1, v_true_0), a))

            # 陈旧外推
            r_stale, v_stale = stale_at(t_sec + tau)

            # 测量多普勒插值
            if self.cfg.meas_interp_mode == "cubic":
                meas = _cubic_meas(y_m1, y0, y1, y2, a)
            else:
                meas = None if (y0 is None or y1 is None) else _lerp(float(y0), float(y1), a)

            # 预测多普勒（陈旧轨道 + 终端）
            u_stale = _unit(_sub(r_stale, r_term))
            rr_stale = _dot(_sub(v_stale, v_term), u_stale)  # km/s
            pred_dopp = - rr_stale / C_KM_S * float(self.cfg.carrier_freq_hz)

            # 指向误差（陈旧 vs 真值 LOS）
            pointing_err_deg = _angle_deg(_sub(r_true, r_term), _sub(r_stale, r_term))

            residual = None if (meas is None) else float(meas) - float(pred_dopp)

            if residual is not None:
                best_abs_res = min(best_abs_res, abs(residual))
            worst_point_err = max(worst_point_err, float(pointing_err_deg))

            ok_res = (residual is not None) and (abs(residual) <= self._res_thr_hz)
            ok_point = (pointing_err_deg <= self._point_thr_deg)
            ok = (ok_res and ok_point)

            if self.cfg.emit_ms_detail:
                ms_rows.append({
                    "time": float(t_sec) + tau,
                    "sid": sid,
                    "ms_offset": int(k * ms),
                    "meas_dopp_hz": None if meas is None else float(meas),
                    "pred_dopp_hz": float(pred_dopp),
                    "residual_hz": None if residual is None else float(residual),
                    "pointing_err_deg": float(pointing_err_deg),
                    "ok_residual": int(1 if ok_res else 0),
                    "ok_pointing": int(1 if ok_point else 0),
                    "ok_both": int(1 if ok else 0),
                })

            if (first_pass_at_ms is None) and ok:
                first_pass_at_ms = int(k * ms)
                self._lock_time_abs = float(t_sec) + tau
                break

        row = {
            "time": float(t_sec),
            "access_state": "DONE" if (first_pass_at_ms is not None) else "JUDGE",
            "access_sid": sid,
            "access_success": 1 if (first_pass_at_ms is not None) else 0,
            "first_pass_at_ms": first_pass_at_ms,
            "best_abs_residual_hz": (None if best_abs_res == float("inf") else float(best_abs_res)),
            "worst_pointing_err_deg": float(worst_point_err),
            "judge_ms_step": int(self.cfg.ms_step),
            "residual_threshold_hz": float(self._res_thr_hz),
            "pointing_threshold_deg": float(self._point_thr_deg),
            "stale_epoch": float(t_sec) - float(self.cfg.stale_epoch_offset_s),
            "lock_time_s": self._lock_time_abs
        }
        if self.cfg.emit_ms_detail:
            row["ms_series"] = ms_rows

        if first_pass_at_ms is not None:
            self._done = True

        return row
