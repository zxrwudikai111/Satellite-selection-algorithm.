# -*- coding: utf-8 -*-
r"""
visibility_calculator_correct.py - 可见性计算模块（正确版）
================================================================
核心概念：
1. 真实轨道：从 online_gen_tle 生成的轨道表查询（ground truth）
2. 终端预测：使用 SGP4 + TLE 实时传播（有误差）
3. 接入判据：比较预测和真实的多普勒/指向差异

数据流：
  TLE文件 → SGP4传播 → 终端预测位置/速度 → pred_doppler
  轨道表  → 插值查询 → 真实位置/速度     → true_doppler
                              ↓
                    residual = |true - pred|
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np

from sgp4_runtime import tle_to_satrec, propagate_teme_km, teme_to_ecef_km


class VisibilityCalculator:
    """实时可见性计算器（SGP4预测 vs 真实轨道）"""
    
    EARTH_RADIUS_KM = 6371.0
    C_KM_S = 299792.458
    
    def __init__(self, 
                 orbit_table_dir: str,
                 tle_file: str,
                 interp_mode: str = "hermite",
                 verbose: bool = True):
        """
        初始化
        
        Args:
            orbit_table_dir: 轨道表目录（真实轨道数据）
            tle_file: TLE文件路径（终端用于预测）
            interp_mode: 插值模式
            verbose: 是否详细输出
        """
        self.orbit_dir = Path(orbit_table_dir)
        self.tle_path = Path(tle_file)
        self.interp_mode = interp_mode
        self.verbose = verbose
        
        # 加载轨道表（真实轨道）
        with open(self.orbit_dir / "meta_time_major.json", "r") as f:
            meta = json.load(f)
        
        self.shape = tuple(meta["shape"])
        T, N, _ = self.shape
        
        self.R = np.memmap(
            self.orbit_dir / meta["R_path"],
            dtype=meta["dtype"],
            mode="r",
            shape=(T, N, 3)
        )
        self.V = np.memmap(
            self.orbit_dir / meta["V_path"],
            dtype=meta["dtype"],
            mode="r",
            shape=(T, N, 3)
        )
        
        self.times = np.load(self.orbit_dir / "times.npy")
        with open(self.orbit_dir / "sids.json", "r") as f:
            self.sids = json.load(f)
        
        # 加载TLE（终端用于预测）
        self.satrecs = self._load_tle(self.tle_path)
        
        print(f"[OK] 轨道表（真实）: {N}颗卫星, {T}个时间点")
        print(f"     时间范围: [{self.times[0]} - {self.times[-1]}]")
        print(f"[OK] TLE文件（预测）: {len(self.satrecs)}颗卫星")
    
    def _load_tle(self, tle_path: Path):
        """加载TLE文件"""
        satrecs = {}
        with open(tle_path, 'r', encoding='utf-8') as f:
            lines = [ln.rstrip('\n') for ln in f if ln.strip()]
        
        i = 0
        while i + 2 < len(lines):
            name = lines[i].strip()
            line1 = lines[i+1].strip()
            line2 = lines[i+2].strip()
            
            try:
                satrec = tle_to_satrec(line1, line2)
                sid = name if name else f"SAT_{i//3:04d}"
                satrecs[sid] = satrec
            except Exception as e:
                if self.verbose:
                    print(f"[警告] TLE解析失败 {name}: {e}")
            
            i += 3
        
        return satrecs
    
    # ==================== 真实轨道查询（轨道表） ====================
    
    def _get_true_orbit(self, t_unix: float, sat_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """从轨道表查询真实轨道（ground truth）"""
        idx = np.searchsorted(self.times, int(t_unix))
        
        if idx == 0:
            return self.R[0, sat_idx, :], self.V[0, sat_idx, :]
        if idx >= len(self.times):
            return self.R[-1, sat_idx, :], self.V[-1, sat_idx, :]
        
        t0 = float(self.times[idx - 1])
        t1 = float(self.times[idx])
        r0 = self.R[idx - 1, sat_idx, :].astype(np.float64)
        v0 = self.V[idx - 1, sat_idx, :].astype(np.float64)
        r1 = self.R[idx, sat_idx, :].astype(np.float64)
        v1 = self.V[idx, sat_idx, :].astype(np.float64)
        
        alpha = (float(t_unix) - t0) / (t1 - t0) if t1 > t0 else 0.0
        alpha = max(0.0, min(1.0, alpha))
        
        if self.interp_mode == "hermite":
            return self._hermite_interp(r0, v0, r1, v1, alpha, dt=(t1-t0))
        else:
            r = r0 + (r1 - r0) * alpha
            v = v0 + (v1 - v0) * alpha
            return r, v
    
    @staticmethod
    def _hermite_interp(r0, v0, r1, v1, alpha, dt=1.0):
        """三次Hermite插值"""
        a = float(alpha)
        h00 = 2*a**3 - 3*a**2 + 1
        h10 = a**3 - 2*a**2 + a
        h01 = -2*a**3 + 3*a**2
        h11 = a**3 - a**2
        r = h00*r0 + h10*v0*dt + h01*r1 + h11*v1*dt
        
        h00p = 6*a**2 - 6*a
        h10p = 3*a**2 - 4*a + 1
        h01p = -6*a**2 + 6*a
        h11p = 3*a**2 - 2*a
        dr_dalpha = h00p*r0 + h10p*v0*dt + h01p*r1 + h11p*v1*dt
        v = dr_dalpha / dt
        
        return r, v
    
    # ==================== 终端预测（SGP4+TLE） ====================
    
    def _get_predicted_orbit(self, t_unix: float, sid: str) -> Tuple[np.ndarray, np.ndarray]:
        """终端使用SGP4+TLE预测卫星位置"""
        if sid not in self.satrecs:
            return np.full(3, np.nan), np.full(3, np.nan)
        
        try:
            satrec = self.satrecs[sid]
            # SGP4传播（TEME坐标系）
            r_teme, v_teme = propagate_teme_km(satrec, float(t_unix))
            # 转换到ECEF
            r_ecef, v_ecef = teme_to_ecef_km(r_teme, v_teme, float(t_unix))
            return r_ecef, v_ecef
        except Exception as e:
            if self.verbose:
                print(f"[警告] SGP4传播失败 {sid} @t={int(t_unix)}: {e}")
            return np.full(3, np.nan), np.full(3, np.nan)
    
    # ==================== 几何计算 ====================
    
    @staticmethod
    def _elevation_angle_deg(r_term: np.ndarray, r_sat: np.ndarray) -> float:
        """计算仰角"""
        los = r_sat - r_term
        up = r_term / (np.linalg.norm(r_term) + 1e-12)
        cos_zenith = np.dot(los, up) / (np.linalg.norm(los) + 1e-12)
        zenith_angle = np.degrees(np.arccos(np.clip(cos_zenith, -1, 1)))
        return float(90.0 - zenith_angle)
    
    @staticmethod
    def _off_axis_angle_deg(r_sat: np.ndarray,
                           r_term: np.ndarray,
                           beam_pointing: np.ndarray) -> float:
        """计算离轴角"""
        los_to_term = r_term - r_sat
        los_unit = los_to_term / (np.linalg.norm(los_to_term) + 1e-12)
        beam_unit = beam_pointing / (np.linalg.norm(beam_pointing) + 1e-12)
        cos_angle = np.dot(los_unit, beam_unit)
        return float(np.degrees(np.arccos(np.clip(cos_angle, -1, 1))))
    
    @staticmethod
    def _doppler_shift_hz(r_sat: np.ndarray,
                         v_sat: np.ndarray,
                         r_term: np.ndarray,
                         v_term: np.ndarray,
                         carrier_freq_hz: float) -> float:
        """计算多普勒频移"""
        los = r_sat - r_term
        los_unit = los / (np.linalg.norm(los) + 1e-12)
        v_rel = v_sat - v_term
        radial_velocity = np.dot(v_rel, los_unit)
        doppler = -carrier_freq_hz * radial_velocity / VisibilityCalculator.C_KM_S
        return float(doppler)
    
    def _predict_service_time(self,
                             t_unix: float,
                             sat_idx: int,
                             r_term: np.ndarray,
                             elev_min_deg: float = 40.0,
                             max_lookahead_s: float = 600.0) -> float:
        """预测剩余服务时间"""
        step_s = 5.0
        current_t = float(t_unix)
        
        for i in range(int(max_lookahead_s / step_s)):
            future_t = current_t + (i + 1) * step_s
            
            if future_t > self.times[-1]:
                return float((self.times[-1] - current_t))
            
            r_sat, _ = self._get_true_orbit(future_t, sat_idx)
            
            if not np.all(np.isfinite(r_sat)):
                return float(i * step_s)
            
            elev = self._elevation_angle_deg(r_term, r_sat)
            
            if elev < elev_min_deg:
                if i == 0:
                    return 0.0
                
                prev_t = current_t + i * step_s
                r_prev, _ = self._get_true_orbit(prev_t, sat_idx)
                elev_prev = self._elevation_angle_deg(r_term, r_prev)
                
                if abs(elev - elev_prev) > 1e-6:
                    frac = (elev_min_deg - elev_prev) / (elev - elev_prev)
                    exact_time = prev_t + frac * step_s - current_t
                    return float(max(0.0, exact_time))
                
                return float(i * step_s)
        
        return float(max_lookahead_s)
    
    # ==================== 主计算接口 ====================
    
    def compute_visible_sats(self,
                            t_unix: float,
                            r_term_km: Tuple[float, float, float],
                            v_term_kmps: Tuple[float, float, float],
                            beam_pointing_ecef: Optional[Tuple[float, float, float]] = None,
                            elev_min_deg: float = 40.0,
                            off_axis_max_deg: float = 55.0,
                            carrier_freq_hz: float = 12e9,
                            coarse_filter: bool = True) -> Tuple[Dict, List[str]]:
        """
        计算可见卫星及通信参数
        
        关键：
        1. r_sat_true, v_sat_true：从轨道表查询（真实轨道）
        2. r_sat_pred, v_sat_pred：用SGP4+TLE传播（终端预测）
        3. true_doppler：基于真实轨道计算
        4. pred_doppler：基于终端预测计算
        5. 接入判据：|true_doppler - pred_doppler| < 阈值
        
        Returns:
            candidates_1: {sid: {pred_doppler_hz, true_doppler_hz, r_sat_ecef_km, ...}}
            candidates_2: [sid列表]
        """
        r_term = np.array(r_term_km, dtype=np.float64)
        v_term = np.array(v_term_kmps, dtype=np.float64)
        
        N = len(self.sids)
        candidate_indices = list(range(N))
        
        # 粗筛：基于真实轨道的距离
        if coarse_filter:
            r_term_mag = np.linalg.norm(r_term)
            term_altitude_km = r_term_mag - self.EARTH_RADIUS_KM
            
            if term_altitude_km < 10:
                max_slant_range_km = 2500.0
            elif term_altitude_km < 100:
                max_slant_range_km = 3000.0
            else:
                max_slant_range_km = 5000.0
            
            coarse_candidates = []
            for si in candidate_indices:
                r_sat_true, _ = self._get_true_orbit(t_unix, si)
                if not np.all(np.isfinite(r_sat_true)):
                    continue
                distance = np.linalg.norm(r_sat_true - r_term)
                if distance <= max_slant_range_km:
                    coarse_candidates.append(si)
            
            candidate_indices = coarse_candidates
            if self.verbose:
                print(f"\n[粗筛] {N}颗 -> {len(candidate_indices)}颗 (距离<{max_slant_range_km}km)")
        
        # 精筛 + 参数计算
        candidates_1 = {}
        
        for si in candidate_indices:
            sid = self.sids[si]
            
            # ========== 真实轨道（轨道表查询） ==========
            r_sat_true, v_sat_true = self._get_true_orbit(t_unix, si)
            if not (np.all(np.isfinite(r_sat_true)) and np.all(np.isfinite(v_sat_true))):
                continue
            
            # ========== 终端预测（SGP4传播） ==========
            r_sat_pred, v_sat_pred = self._get_predicted_orbit(t_unix, sid)
            if not (np.all(np.isfinite(r_sat_pred)) and np.all(np.isfinite(v_sat_pred))):
                continue
            
            # 1. 仰角（基于真实轨道）
            elevation = self._elevation_angle_deg(r_term, r_sat_true)
            if elevation < elev_min_deg:
                continue
            
            # 2. 离轴角（基于真实轨道）
            if beam_pointing_ecef is None:
                beam_pointing = -r_sat_true / (np.linalg.norm(r_sat_true) + 1e-12)
            else:
                beam_pointing = np.array(beam_pointing_ecef, dtype=np.float64)
            
            off_axis = self._off_axis_angle_deg(r_sat_true, r_term, beam_pointing)
            if off_axis > off_axis_max_deg:
                continue
            
            # 3. 多普勒频移（两个版本）
            # 预测多普勒：终端基于SGP4+TLE计算
            pred_doppler = self._doppler_shift_hz(
                r_sat_pred, v_sat_pred, r_term, v_term, carrier_freq_hz
            )
            
            # 真值多普勒：基于真实轨道
            true_doppler = self._doppler_shift_hz(
                r_sat_true, v_sat_true, r_term, v_term, carrier_freq_hz
            )
            
            # 4. 其他参数
            distance = float(np.linalg.norm(r_sat_true - r_term))
            remain_service = self._predict_service_time(t_unix, si, r_term, elev_min_deg)
            
            candidates_1[sid] = {
                'elevation': float(elevation),
                'off_axis': float(off_axis),
                'pred_doppler_hz': float(pred_doppler),  # 终端SGP4预测
                'true_doppler_hz': float(true_doppler),  # 真实轨道
                'distance': float(distance),
                'remain_service': float(remain_service),
                'r_sat_ecef_km': r_sat_true.astype(float).tolist(),      # 真实位置
                'v_sat_ecef_kmps': v_sat_true.astype(float).tolist(),    # 真实速度
                'r_pred_ecef_km': r_sat_pred.astype(float).tolist(),     # 预测位置
                'v_pred_ecef_kmps': v_sat_pred.astype(float).tolist()    # 预测速度
            }
        
        candidates_2 = list(candidates_1.keys())
        
        if self.verbose:
            print(f"[精筛] 最终可见: {len(candidates_1)}颗")
            
            # 显示预测误差统计
            if candidates_1:
                pos_errors = []
                dopp_errors = []
                for sid, data in candidates_1.items():
                    r_true = np.array(data['r_sat_ecef_km'])
                    r_pred = np.array(data['r_pred_ecef_km'])
                    pos_error = np.linalg.norm(r_true - r_pred)
                    pos_errors.append(pos_error)
                    
                    dopp_error = abs(data['true_doppler_hz'] - data['pred_doppler_hz'])
                    dopp_errors.append(dopp_error)
                
                print(f"[误差统计]")
                print(f"  位置误差: {np.mean(pos_errors):.3f} km (平均), {np.max(pos_errors):.3f} km (最大)")
                print(f"  多普勒误差: {np.mean(dopp_errors)/1e3:.1f} kHz (平均), {np.max(dopp_errors)/1e3:.1f} kHz (最大)")
        
        return candidates_1, candidates_2