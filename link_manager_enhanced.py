# -*- coding: utf-8 -*-
r"""
link_manager_fixed.py — 接入判据模块（修正版）
================================================================
核心：
1. 所有数据来自 visibility_calculator
2. 使用 pred_doppler 和 true_doppler 计算残差
3. 使用 r_pred 和 r_sat_true 计算指向误差
4. 毫秒级插值仅针对输入数据，不重新计算几何

接入判据（Ka波段）：
连续5ms内有
- 多普勒残差 = |true_doppler - pred_doppler| < 50 kHz
- 指向误差 = angle(r_sat_true - r_term, r_pred - r_term) < 0.5°

使用示例：
    link_mgr = LinkManager(
        cfg=MsJudgeConfig(
            doppler_residual_threshold_hz=50_000.0,
            beamwidth_deg=5.0,
            pointing_fraction=0.1,
            ms_step=5
        )
    )
    
    result = link_mgr.try_access_sequence(
        t_sec=1736223660.0,
        candidate_list=['SAT_001', 'SAT_002'],
        obs_map={
            'SAT_001': {
                'pred_doppler_hz': -45000.0,
                'true_doppler_hz': -47200.0,
                'r_pred_ecef_km': [3000, 4000, 5000],
                'r_sat_ecef_km': [3010, 4015, 5008],
                ...
            }
        },
        r_term_km=(100, 200, 300),
        v_term_kmps=(0.1, 0.2, 0.3)
    )
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional, Dict, Tuple, List
import math
import numpy as np


@dataclass
class MsJudgeConfig:
    """毫秒级接入判据配置"""
    doppler_residual_threshold_hz: float = 50_000.0  # 多普勒残差阈值 50kHz
    beamwidth_deg: float = 5.0                       # 波束宽度
    pointing_fraction: float = 0.1                   # 指向阈值比例
    ms_step: int = 5                                 # 毫秒步长
    emit_ms_detail: bool = False                     # 是否输出毫秒级详细数据
    verbose: bool = False                            # 详细输出开关


class LinkManager:
    """接入判据管理器（简化版：不访问星历）"""
    
    def __init__(self, cfg: MsJudgeConfig):
        self.cfg = cfg
        
        # 阈值预计算
        self._res_thr_hz = abs(self.cfg.doppler_residual_threshold_hz)
        self._point_thr_deg = abs(self.cfg.beamwidth_deg) * abs(self.cfg.pointing_fraction)
        
        # 诊断统计
        self._total_attempts = 0
        self._failed_doppler_count = 0
        self._failed_pointing_count = 0
        
        if self.cfg.verbose:
            print(f"\n[LinkManager 初始化]")
            print(f"  多普勒残差阈值: {self._res_thr_hz/1e3:.1f} kHz")
            print(f"  指向误差阈值: {self._point_thr_deg:.2f}°")
            print(f"  毫秒步长: {self.cfg.ms_step} ms")
    
    @staticmethod
    def _angle_deg(u, v):
        """计算两向量夹角（度）"""
        u = np.asarray(u, dtype=float)
        v = np.asarray(v, dtype=float)
        u_norm = u / (np.linalg.norm(u) + 1e-12)
        v_norm = v / (np.linalg.norm(v) + 1e-12)
        cos_angle = np.clip(np.dot(u_norm, v_norm), -1, 1)
        return float(np.degrees(np.arccos(cos_angle)))
    
    @staticmethod
    def _lerp(a: float, b: float, alpha: float) -> float:
        """线性插值"""
        return float(a + (b - a) * alpha)
    
    def _check_access_criteria(self,
                               obs_data: Dict,
                               r_term_km: Tuple[float, float, float]) -> Dict:
        """
        检查接入判据（单时刻整秒检查）
        
        Args:
            obs_data: 观测数据（来自 visibility_calculator）
                {
                    'pred_doppler_hz': 预测多普勒,
                    'true_doppler_hz': 真值多普勒,
                    'r_pred_ecef_km': 预测位置,
                    'r_sat_ecef_km': 真值位置
                }
            r_term_km: 终端位置
        
        Returns:
            判据结果 {'ok_doppler': bool, 'ok_pointing': bool, ...}
        """
        # 1. 多普勒残差
        pred_dopp = obs_data.get('pred_doppler_hz')
        true_dopp = obs_data.get('true_doppler_hz')
        
        if pred_dopp is None or true_dopp is None:
            residual_hz = None
            ok_doppler = False
        else:
            residual_hz = abs(float(true_dopp) - float(pred_dopp))
            ok_doppler = (residual_hz <= self._res_thr_hz)
        
        # 2. 指向误差
        r_pred = obs_data.get('r_pred_ecef_km')
        r_true = obs_data.get('r_sat_ecef_km')
        
        if r_pred is None or r_true is None:
            pointing_err_deg = None
            ok_pointing = False
        else:
            r_term = np.array(r_term_km, dtype=float)
            los_pred = np.array(r_pred, dtype=float) - r_term
            los_true = np.array(r_true, dtype=float) - r_term
            pointing_err_deg = self._angle_deg(los_pred, los_true)
            ok_pointing = (pointing_err_deg <= self._point_thr_deg)
        
        return {
            'residual_hz': residual_hz,
            'pointing_err_deg': pointing_err_deg,
            'ok_doppler': ok_doppler,
            'ok_pointing': ok_pointing,
            'ok_both': (ok_doppler and ok_pointing)
        }
    
    def try_access_single(self,
                         t_sec: float,
                         sid: str,
                         obs_data: Dict,
                         r_term_km: Tuple[float, float, float]) -> Dict:
        """
        尝试单颗卫星接入（整秒级判据）
        
        Args:
            t_sec: 当前时刻
            sid: 卫星ID
            obs_data: 观测数据（来自 visibility_calculator）
            r_term_km: 终端位置
        
        Returns:
            接入结果字典
        """
        self._total_attempts += 1
        
        # 检查判据
        criteria = self._check_access_criteria(obs_data, r_term_km)
        
        # 统计失败原因
        if not criteria['ok_doppler']:
            self._failed_doppler_count += 1
        if not criteria['ok_pointing']:
            self._failed_pointing_count += 1
        
        # 诊断输出
        if not criteria['ok_both'] and self.cfg.verbose and self._total_attempts <= 10:
            print(f"\n[接入失败] t={int(t_sec)}, sid={sid}")
            if criteria['residual_hz'] is not None:
                print(f"  多普勒残差: {criteria['residual_hz']/1e3:.1f} kHz "
                      f"(阈值: {self._res_thr_hz/1e3:.1f} kHz) "
                      f"{'✅' if criteria['ok_doppler'] else '❌'}")
            if criteria['pointing_err_deg'] is not None:
                print(f"  指向误差: {criteria['pointing_err_deg']:.2f}° "
                      f"(阈值: {self._point_thr_deg:.2f}°) "
                      f"{'✅' if criteria['ok_pointing'] else '❌'}")
        
        return {
            'time': float(t_sec),
            'sid': sid,
            'access_success': int(criteria['ok_both']),
            'residual_hz': criteria['residual_hz'],
            'pointing_err_deg': criteria['pointing_err_deg'],
            'ok_doppler': criteria['ok_doppler'],
            'ok_pointing': criteria['ok_pointing'],
            'residual_threshold_hz': float(self._res_thr_hz),
            'pointing_threshold_deg': float(self._point_thr_deg)
        }
    
    def try_access_sequence(self,
                           t_sec: float,
                           candidate_list: List[str],
                           obs_map: Dict[str, Dict],
                           r_term_km: Tuple[float, float, float],
                           v_term_kmps: Optional[Tuple[float, float, float]] = None,
                           stop_on_success: bool = True) -> Dict:
        """
        按候选列表逐一尝试接入
        
        Args:
            t_sec: 当前时刻
            candidate_list: 选星模块输出的排序列表
            obs_map: 观测数据映射 {sid: {pred_doppler_hz, true_doppler_hz, ...}}
            r_term_km: 终端位置
            v_term_kmps: 终端速度（保留参数，暂不使用）
            stop_on_success: 是否判成即停
        
        Returns:
            {
                'success': bool,
                'best_sid': str or None,
                'success_rank': int or None,
                'total_attempts': int,
                'access_delay_ms': float or None,
                'attempt_details': [...]
            }
        """
        if not candidate_list:
            return {
                'time': float(t_sec),
                'success': False,
                'best_sid': None,
                'success_rank': None,
                'total_attempts': 0,
                'access_delay_ms': None,
                'attempt_details': [],
                'reason': 'empty_candidate_list'
            }
        
        attempt_details = []
        
        for rank, sid in enumerate(candidate_list):
            if sid not in obs_map:
                attempt_details.append({
                    'rank': rank,
                    'sid': sid,
                    'access_success': 0,
                    'reason': 'no_observation_data'
                })
                continue
            
            # 尝试接入
            result = self.try_access_single(
                t_sec=t_sec,
                sid=sid,
                obs_data=obs_map[sid],
                r_term_km=r_term_km
            )
            
            attempt_details.append({
                'rank': rank,
                'sid': sid,
                'access_success': result['access_success'],
                'residual_hz': result.get('residual_hz'),
                'pointing_err_deg': result.get('pointing_err_deg'),
                'ok_doppler': result.get('ok_doppler'),
                'ok_pointing': result.get('ok_pointing')
            })
            
            # 成功接入
            if result['access_success'] == 1:
                return {
                    'time': float(t_sec),
                    'success': True,
                    'best_sid': sid,
                    'success_rank': rank,
                    'total_attempts': rank + 1,
                    'access_delay_ms': 0.0,  # 整秒判据，延迟为0
                    'attempt_details': attempt_details
                }
            
            if not stop_on_success:
                continue  # 继续尝试所有候选
        
        # 所有候选均失败
        return {
            'time': float(t_sec),
            'success': False,
            'best_sid': None,
            'success_rank': None,
            'total_attempts': len(candidate_list),
            'access_delay_ms': None,
            'attempt_details': attempt_details,
            'reason': 'all_candidates_failed'
        }
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        return {
            'total_attempts': self._total_attempts,
            'failed_doppler_count': self._failed_doppler_count,
            'failed_pointing_count': self._failed_pointing_count,
            'doppler_failure_rate': self._failed_doppler_count / max(1, self._total_attempts),
            'pointing_failure_rate': self._failed_pointing_count / max(1, self._total_attempts)
        }