# -*- coding: utf-8 -*-
r"""
handover_simulation.py - 切换阶段仿真模块
================================================================
功能：
1. 在已接入的情况下，使用准确星历进行切换决策
2. 不需要判据评估(星历准确，直接选择评分最高的卫星)
3. 切换触发条件：
   - 当前卫星剩余服务时间 < 阈值
   - 或有更优卫星出现(评分差 > 阈值)

改进：
1. ✅ 修复 VisibilityCalculator 接口
2. ✅ 添加详细输出选项
3. ✅ 支持可调节阈值

使用示例：
    handover_sim = HandoverSimulation(
        orbit_table_dir="data/orbit_table",
        terminal_trajectory=term_traj,
        verbose=True
    )
    
    result = handover_sim.run(
        start_time=1736223630.0,
        end_time=1736223730.0,
        initial_sid="SAT_001"
    )
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np

from visibility_calculator import VisibilityCalculator
from selector import SatelliteSelector


class HandoverSimulation:
    """切换阶段仿真器"""
    
    def __init__(self,
                 orbit_table_dir: str,
                 terminal_trajectory: Dict[float, Dict],
                 selector_config: Optional[Dict] = None,
                 verbose: bool = False):
        """
        初始化
        
        Args:
            orbit_table_dir: 轨道表目录(准确星历)
            terminal_trajectory: 终端轨迹
            selector_config: 选星器配置
            verbose: 是否输出详细信息
        """
        # 使用准确星历的可见性计算器
        self.vis_calc = VisibilityCalculator(
            orbit_table_dir=orbit_table_dir,
            interp_mode="hermite",
            verbose=verbose  # 传递 verbose 参数
        )
        
        # 选星器
        self.selector = SatelliteSelector(config=selector_config)
        
        # 终端轨迹
        self.term_traj = terminal_trajectory
        self.time_keys = sorted(self.term_traj.keys())
        
        # 切换记录
        self.handover_records = []
        self.verbose = verbose
    
    def _get_terminal_state(self, t: float) -> Tuple[np.ndarray, np.ndarray]:
        """获取终端状态(插值)"""
        if t in self.term_traj:
            state = self.term_traj[t]
            return (np.array(state['r_ecef_km'], dtype=float),
                    np.array(state['v_ecef_kmps'], dtype=float))
        
        idx = np.searchsorted(self.time_keys, t)
        if idx == 0:
            state = self.term_traj[self.time_keys[0]]
            return (np.array(state['r_ecef_km'], dtype=float),
                    np.array(state['v_ecef_kmps'], dtype=float))
        if idx >= len(self.time_keys):
            state = self.term_traj[self.time_keys[-1]]
            return (np.array(state['r_ecef_km'], dtype=float),
                    np.array(state['v_ecef_kmps'], dtype=float))
        
        t0 = self.time_keys[idx - 1]
        t1 = self.time_keys[idx]
        alpha = (t - t0) / (t1 - t0)
        
        s0 = self.term_traj[t0]
        s1 = self.term_traj[t1]
        
        r = np.array([
            s0['r_ecef_km'][i] + alpha * (s1['r_ecef_km'][i] - s0['r_ecef_km'][i])
            for i in range(3)
        ])
        v = np.array([
            s0['v_ecef_kmps'][i] + alpha * (s1['v_ecef_kmps'][i] - s0['v_ecef_kmps'][i])
            for i in range(3)
        ])
        
        return r, v
    
    def check_handover_needed(self,
                             t: float,
                             current_sid: str,
                             current_metrics: Dict,
                             all_candidates: Dict,
                             remain_threshold_s: float = 60.0,
                             score_improvement_threshold: float = 0.1) -> Tuple[bool, str]:
        """
        检查是否需要切换
        
        Args:
            t: 当前时刻
            current_sid: 当前服务卫星ID
            current_metrics: 当前卫星的指标
            all_candidates: 所有候选卫星的评分 {sid: {'score': ..., ...}}
            remain_threshold_s: 剩余时间阈值(秒)
            score_improvement_threshold: 评分提升阈值
        
        Returns:
            (是否需要切换, 原因)
        """
        # 条件1：剩余服务时间不足
        remain_service = current_metrics.get('remain_service', float('inf'))
        if remain_service < remain_threshold_s:
            return True, f"remain_service_low:{remain_service:.1f}s"
        
        # 条件2：有显著更优的卫星
        current_score = all_candidates.get(current_sid, {}).get('score', 0.0)
        
        best_sid = max(all_candidates.keys(), 
                      key=lambda k: all_candidates[k].get('score', 0.0))
        best_score = all_candidates[best_sid].get('score', 0.0)
        
        if best_sid != current_sid and (best_score - current_score) > score_improvement_threshold:
            return True, f"better_candidate:{best_sid},score_diff:{best_score-current_score:.3f}"
        
        return False, "no_handover_needed"
    
    def run(self,
            start_time: float,
            end_time: float,
            initial_sid: str,
            step: float = 1.0,
            elev_min_deg: float = 40.0,
            off_axis_max_deg: float = 55.0,
            remain_threshold_s: float = 60.0,
            score_improvement_threshold: float = 0.1) -> Dict:
        """
        运行切换仿真
        
        Args:
            start_time: 起始时间
            end_time: 结束时间
            initial_sid: 初始服务卫星ID
            step: 时间步长
            elev_min_deg: 最低仰角
            off_axis_max_deg: 最大离轴角
            remain_threshold_s: 剩余时间阈值
            score_improvement_threshold: 评分提升阈值
        
        Returns:
            统计结果
        """
        times = np.arange(start_time, end_time + step, step)
        current_sid = initial_sid
        
        print(f"\n{'='*60}")
        print(f"开始切换仿真: {len(times)}个时间点")
        print(f"初始卫星: {initial_sid}")
        print(f"{'='*60}\n")
        
        for i, t in enumerate(times):
            if i % max(1, len(times) // 20) == 0:
                print(f"进度: {i+1}/{len(times)} ({(i+1)/len(times)*100:.1f}%), 当前卫星: {current_sid}")
            
            # 获取终端状态
            r_term, v_term = self._get_terminal_state(float(t))
            
            # 计算可见卫星(使用准确星历)
            try:
                candidates_1, _ = self.vis_calc.compute_visible_sats(
                    t_unix=float(t),
                    r_term_km=tuple(r_term.tolist()),
                    v_term_kmps=tuple(v_term.tolist()),
                    beam_pointing_ecef=None,
                    elev_min_deg=elev_min_deg,
                    off_axis_max_deg=off_axis_max_deg
                )
            except Exception as e:
                print(f"[错误] t={int(t)} 可见性计算失败: {e}")
                continue
            
            if not candidates_1:
                # 无可见卫星，记录断链
                self.handover_records.append({
                    'time': float(t),
                    'event': 'link_lost',
                    'prev_sid': current_sid,
                    'reason': 'no_visible_satellites'
                })
                current_sid = None
                continue
            
            # 当前卫星不可见，强制切换
            if current_sid is None or current_sid not in candidates_1:
                # 选星
                try:
                    best_sid, ranked_scores = self.selector.select_best_satellite(
                        visibility_results=candidates_1,
                        mode='standard'
                    )
                    
                    self.handover_records.append({
                        'time': float(t),
                        'event': 'handover',
                        'prev_sid': current_sid,
                        'new_sid': best_sid,
                        'reason': 'current_not_visible',
                        'new_score': ranked_scores[best_sid]['score'],
                        'available_count': len(candidates_1)
                    })
                    
                    current_sid = best_sid
                    
                except Exception as e:
                    print(f"[警告] t={int(t)} 选星失败: {e}")
                    continue
            
            else:
                # 当前卫星仍可见，评估是否需要切换
                try:
                    _, ranked_scores = self.selector.select_best_satellite(
                        visibility_results=candidates_1,
                        mode='standard'
                    )
                    
                    current_metrics = candidates_1[current_sid]
                    
                    need_handover, reason = self.check_handover_needed(
                        t=float(t),
                        current_sid=current_sid,
                        current_metrics=current_metrics,
                        all_candidates=ranked_scores,
                        remain_threshold_s=remain_threshold_s,
                        score_improvement_threshold=score_improvement_threshold
                    )
                    
                    if need_handover:
                        # 执行切换
                        best_sid = max(ranked_scores.keys(),
                                      key=lambda k: ranked_scores[k]['score'])
                        
                        self.handover_records.append({
                            'time': float(t),
                            'event': 'handover',
                            'prev_sid': current_sid,
                            'new_sid': best_sid,
                            'reason': reason,
                            'prev_score': ranked_scores[current_sid]['score'],
                            'new_score': ranked_scores[best_sid]['score'],
                            'remain_service_s': current_metrics['remain_service'],
                            'available_count': len(candidates_1)
                        })
                        
                        current_sid = best_sid
                
                except Exception as e:
                    print(f"[警告] t={int(t)} 切换评估失败: {e}")
                    continue
        
        # 统计
        stats = self._compute_statistics()
        
        return stats
    
    def _compute_statistics(self) -> Dict:
        """计算切换统计"""
        handovers = [r for r in self.handover_records if r.get('event') == 'handover']
        link_losses = [r for r in self.handover_records if r.get('event') == 'link_lost']
        
        # 切换原因分布
        reason_dist = {}
        for ho in handovers:
            reason = ho.get('reason', 'unknown')
            main_reason = reason.split(':')[0]
            reason_dist[main_reason] = reason_dist.get(main_reason, 0) + 1
        
        stats = {
            'total_handovers': len(handovers),
            'link_loss_events': len(link_losses),
            'handover_reason_distribution': reason_dist,
            'handover_records': self.handover_records
        }
        
        # 打印报告
        print(f"\n{'='*60}")
        print(f"切换仿真统计报告")
        print(f"{'='*60}")
        print(f"总切换次数:      {len(handovers)}")
        print(f"断链事件:        {len(link_losses)}")
        print(f"\n切换原因分布:")
        for reason, count in sorted(reason_dist.items(), key=lambda x: x[1], reverse=True):
            print(f"  {reason}: {count} 次")
        print(f"{'='*60}\n")
        
        return stats


# ==================== 主程序 ====================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="低轨卫星通信切换仿真")
    parser.add_argument("--orbit_table", type=str, required=True)
    parser.add_argument("--terminal_traj", type=str, required=True)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--initial_sid", type=str, required=True)
    parser.add_argument("--output", type=str, default="handover_results.json")
    parser.add_argument("--verbose", action="store_true", help="输出详细诊断信息")
    
    args = parser.parse_args()
    
    # 加载终端轨迹
    with open(args.terminal_traj, 'r') as f:
        term_traj = json.load(f)
    term_traj = {float(k): v for k, v in term_traj.items()}
    
    # 运行仿真
    sim = HandoverSimulation(
        orbit_table_dir=args.orbit_table,
        terminal_trajectory=term_traj,
        verbose=args.verbose
    )
    
    stats = sim.run(
        start_time=args.start,
        end_time=args.end,
        initial_sid=args.initial_sid
    )
    
    # 保存结果
    with open(args.output, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"[OK] 结果已保存至: {args.output}")