# -*- coding: utf-8 -*-
r"""
sgp4_runtime.py
提供简洁封装：
- tle_to_satrec(line1, line2) -> satrec
- propagate_teme_km(satrec, unix_time_s) -> (r_teme_km[3], v_teme_kmps[3])
- teme_to_ecef_km(r_teme, v_teme, unix_time_s) -> (r_ecef_km[3], v_ecef_kmps[3])

优先使用 Astropy 完整坐标框架把 TEME 转到 ITRS(ECEF)，
若 Astropy 不可用，则回退到简化的 GMST 旋转近似。
"""
from __future__ import annotations
from typing import Tuple
from math import fmod, pi
import numpy as np

# --- SGP4 ---
try:
    from sgp4.api import Satrec
except Exception as e:
    raise ImportError("需要 sgp4：pip install sgp4") from e

# --- Astropy（可选，优先使用） ---
try:
    import astropy.units as u
    from astropy.time import Time as AstroTime
    from astropy.coordinates import TEME, ITRS, CartesianRepresentation, CartesianDifferential
    _HAS_ASTROPY = True
except Exception:
    _HAS_ASTROPY = False

# 地球自转角速度（rad/s），用于回退路径
OMEGA_E = 7.2921150e-5

# --------------- 时间转换 ---------------
def unix_to_jd(unix_time_s: float) -> Tuple[float, float]:
    """
    UNIX 时间戳 -> (jd, fr) ；近似 UT1 ≈ UTC
    """
    jd_utc = 2440587.5 + (float(unix_time_s) / 86400.0)
    jd_int = int(jd_utc)
    fr = float(jd_utc - jd_int)
    return float(jd_int), fr

def gmst_rad_from_jd(jd_ut1: float) -> float:
    """
    近似 GMST（弧度），IAU-82 近似
    T = (JD_UT1 - 2451545.0)/36525
    """
    T = (jd_ut1 - 2451545.0) / 36525.0
    gmst_sec = (67310.54841 +
                (876600.0 * 3600.0 + 8640184.812866) * T +
                0.093104 * T * T -
                6.2e-6 * T * T * T)
    gmst_sec = fmod(gmst_sec, 86400.0)
    if gmst_sec < 0:
        gmst_sec += 86400.0
    theta = 2.0 * pi * (gmst_sec / 86400.0)
    return theta

# --------------- SGP4 封装 ---------------
def tle_to_satrec(line1: str, line2: str) -> "Satrec":
    return Satrec.twoline2rv(line1, line2)

def propagate_teme_km(sat: "Satrec", unix_time_s: float):
    """调用 sat.sgp4(jd, fr) 得到 TEME 坐标（km, km/s）"""
    jd_int, fr = unix_to_jd(unix_time_s)
    e, r, v = sat.sgp4(jd_int, fr)
    if e != 0:
        raise RuntimeError(f"SGP4 error code={e}")
    return np.array(r, dtype=float), np.array(v, dtype=float)

# --------------- TEME -> ECEF ---------------
def _rot_z(theta: float) -> np.ndarray:
    c = np.cos(theta); s = np.sin(theta)
    return np.array([[c, -s, 0.0],
                     [s,  c, 0.0],
                     [0.0, 0.0, 1.0]], dtype=float)

def teme_to_ecef_km(r_teme_km: np.ndarray, v_teme_kmps: np.ndarray, unix_time_s: float):
    """
    TEME -> ITRS(ECEF)：
      - 首选 Astropy：严格在时刻 unix_time_s 下把带速度的 TEME 转到 ITRS，得到 r/v（km, km/s）
      - 无 Astropy 时回退：ECEF ≈ R3(GMST) * TEME；速度按 (v_teme - ω×r_teme) 再旋转
    """
    r_teme = np.asarray(r_teme_km, dtype=float).reshape(3)
    v_teme = np.asarray(v_teme_kmps, dtype=float).reshape(3)

    if _HAS_ASTROPY:
        t_ast = AstroTime(float(unix_time_s), format="unix", scale="utc")
        rep = CartesianRepresentation(r_teme * u.km)
        dif = CartesianDifferential(v_teme * (u.km / u.s))
        teme = TEME(rep.with_differentials(dif), obstime=t_ast)
        itrs = teme.transform_to(ITRS(obstime=t_ast))
        r_ecef = itrs.cartesian.xyz.to_value(u.km)
        v_ecef = itrs.cartesian.differentials['s'].d_xyz.to_value(u.km / u.s)
        return r_ecef, v_ecef

    # --- 回退路径（简化 GMST 旋转近似） ---
    jd_int, fr = unix_to_jd(unix_time_s)
    jd_ut1 = jd_int + fr
    theta = gmst_rad_from_jd(jd_ut1)
    R = _rot_z(theta)

    # 速度减去地球自转项（TEME ~ ECI 近似），再旋转到 ECEF
    omega = np.array([0.0, 0.0, OMEGA_E], dtype=float)  # rad/s
    coriolis = np.cross(omega, r_teme)  # km/s
    v_eci = v_teme - coriolis

    r_ecef = R @ r_teme
    v_ecef = R @ v_eci
    return r_ecef, v_ecef
