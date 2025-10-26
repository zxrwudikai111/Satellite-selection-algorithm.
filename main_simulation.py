# -*- coding: utf-8 -*-
r"""
main_simulation.py - 低轨卫星通信系统接入仿真主流程
================================================================
完整仿真流程：
1. 可见性计算（SGP4预测 vs 真实轨道）
2. 选星排序（TOPSIS）
3. 接入判据（多普勒残差 + 指向误差）

使用示例：
    python main_simulation.py \
        --orbit_table data/orbit_table \
        --tle tle/SatConstellation_1.tle \
        --terminal_traj data/open_aircraft.csv \
        --start 1736223660 --end 1736223719 \
        --output results/access_simulation.json
"""

from __future__ import annotations
import json
import csv
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np

from visibility_calculator import VisibilityCalculator
from selector import SatelliteSelector
from link_manager_enhanced import LinkManager, MsJudgeConfig


class AccessSimulation:
    """接入阶段仿真器"""
    
    def __init__(self,
                 orbit_table_dir: str,
                 tle_file: str,
                 terminal_trajectory: Dict[float, Dict],
                 selector_config: Optional[Dict] = None,
                 judge_config: Optional[MsJudgeConfig] = None,
                 verbose: bool = True):
        """
        初始化仿真器
        
        Args:
            orbit_table_dir: 轨道表目录（真实轨道数据）
            tle_file: TLE文件路径（终端用于预测）
            terminal_trajectory: 终端轨迹
            selector_config: 选星器配置
            judge_config: 接入判据配置
            verbose: 是否输出详细信息
        """
        self.vis_calc = VisibilityCalculator(
            orbit_table_dir=orbit_table_dir,
            tle_file=tle_file,
            interp_mode="hermite",
            verbose=verbose
        )
        
        self.selector = SatelliteSelector(config=selector_config)
        self.judge_cfg = judge_config or MsJudgeConfig()
        self.link_mgr = LinkManager(cfg=self.judge_cfg)
        
        self.term_traj = terminal_trajectory
        self.time_keys = sorted(self.term_traj.keys())
        self.results = []
        self.verbose = verbose
        
        if verbose:
            print(f"\n[仿真器初始化]")
            print(f"  轨道表: {orbit_table_dir}")
            print(f"  TLE文件: {tle_file}")
            print(f"  多普勒残差阈值: {self.judge_cfg.doppler_residual_threshold_hz/1e3:.1f} kHz")
            print(f"  指向误差阈值: {self.judge_cfg.beamwidth_deg * self.judge_cfg.pointing_fraction:.2f}°")
    
    def _get_terminal_state(self, t: float) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        """获取终端状态（支持插值）"""
        if t in self.term_traj:
            state = self.term_traj[t]
            return tuple(state['r_ecef_km']), tuple(state['v_ecef_kmps'])
        
        idx = np.searchsorted(self.time_keys, t)
        if idx == 0:
            state = self.term_traj[self.time_keys[0]]
            return tuple(state['r_ecef_km']), tuple(state['v_ecef_kmps'])
        if idx >= len(self.time_keys):
            state = self.term_traj[self.time_keys[-1]]
            return tuple(state['r_ecef_km']), tuple(state['v_ecef_kmps'])
        
        t0 = self.time_keys[idx - 1]
        t1 = self.time_keys[idx]
        alpha = (t - t0) / (t1 - t0)
        
        s0 = self.term_traj[t0]
        s1 = self.term_traj[t1]
        
        r = tuple(s0['r_ecef_km'][i] + alpha * (s1['r_ecef_km'][i] - s0['r_ecef_km'][i]) for i in range(3))
        v = tuple(s0['v_ecef_kmps'][i] + alpha * (s1['v_ecef_kmps'][i] - s0['v_ecef_kmps'][i]) for i in range(3))
        
        return r, v
    
    def run(self,
            start_time: float,
            end_time: float,
            step: float = 1.0,
            top_n: int = 5,
            elev_min_deg: float = 10.0,
            off_axis_max_deg: float = 90.0,
            carrier_freq_hz: float = 30e9) -> Dict:
        """
        运行接入仿真
        
        Args:
            start_time: 起始时间(Unix秒)
            end_time: 结束时间(Unix秒)
            step: 时间步长(秒)
            top_n: Top-N候选数
            elev_min_deg: 最低仰角
            off_axis_max_deg: 最大离轴角
            carrier_freq_hz: 载波频率
        
        Returns:
            统计结果字典
        """
        times = np.arange(start_time, end_time + step, step)
        
        print(f"\n{'='*60}")
        print(f"开始接入仿真")
        print(f"{'='*60}")
        print(f"时间范围: [{int(start_time)} - {int(end_time)}] ({len(times)}个时间点)")
        print(f"仰角阈值: >={elev_min_deg}°")
        print(f"离轴角阈值: <={off_axis_max_deg}°")
        print(f"Top-N候选数: {top_n}")
        print(f"载波频率: {carrier_freq_hz/1e9:.1f} GHz")
        print(f"{'='*60}\n")
        
        for i, t in enumerate(times):
            if i % max(1, len(times) // 20) == 0:
                print(f"进度: {i+1}/{len(times)} ({(i+1)/len(times)*100:.1f}%)")
            
            r_term, v_term = self._get_terminal_state(float(t))
            
            try:
                candidates_1, candidates_2 = self.vis_calc.compute_visible_sats(
                    t_unix=float(t),
                    r_term_km=r_term,
                    v_term_kmps=v_term,
                    beam_pointing_ecef=None,
                    elev_min_deg=elev_min_deg,
                    off_axis_max_deg=off_axis_max_deg,
                    carrier_freq_hz=carrier_freq_hz,
                    coarse_filter=True
                )
            except Exception as e:
                print(f"[错误] t={int(t)} 可见性计算失败: {e}")
                self.results.append({
                    'time': float(t),
                    'success': False,
                    'reason': f'visibility_error: {e}',
                    'visible_count': 0
                })
                continue
            
            if not candidates_1:
                self.results.append({
                    'time': float(t),
                    'success': False,
                    'reason': 'no_visible_satellites',
                    'visible_count': 0
                })
                continue
            
            try:
                best_sid, ranked_scores = self.selector.select_best_satellite(
                    visibility_results=candidates_1,
                    mode='standard'
                )
                
                top_n_list = sorted(
                    ranked_scores.keys(),
                    key=lambda k: ranked_scores[k]['score'],
                    reverse=True
                )[:top_n]
                
            except Exception as e:
                print(f"[警告] t={int(t)} 选星失败: {e}")
                self.results.append({
                    'time': float(t),
                    'success': False,
                    'reason': f'selector_error: {e}',
                    'visible_count': len(candidates_1)
                })
                continue
            
            access_result = self.link_mgr.try_access_sequence(
                t_sec=float(t),
                candidate_list=top_n_list,
                obs_map=candidates_1,
                r_term_km=r_term,
                v_term_kmps=v_term
            )
            
            result_record = {
                'time': float(t),
                'visible_count': len(candidates_1),
                'top_n_count': len(top_n_list),
                'success': access_result['success'],
                'best_sid': access_result.get('best_sid'),
                'success_rank': access_result.get('success_rank'),
                'total_attempts': access_result['total_attempts'],
                'access_delay_ms': access_result.get('access_delay_ms'),
                'top_n_sids': top_n_list,
                'top_n_scores': {sid: ranked_scores[sid]['score'] for sid in top_n_list},
                'attempt_details': access_result.get('attempt_details', [])
            }
            
            self.results.append(result_record)
        
        stats = self._compute_statistics()
        
        return stats
    
    def _compute_statistics(self) -> Dict:
        """计算仿真统计指标"""
        total = len(self.results)
        success_records = [r for r in self.results if r.get('success', False)]
        success_count = len(success_records)
        
        if total == 0:
            return {'error': 'no_simulation_data'}
        
        success_rate = success_count / total * 100
        
        access_delays = [r['access_delay_ms'] for r in success_records if r.get('access_delay_ms') is not None]
        avg_delay_ms = np.mean(access_delays) if access_delays else None
        median_delay_ms = np.median(access_delays) if access_delays else None
        max_delay_ms = np.max(access_delays) if access_delays else None
        
        rank_distribution = {}
        for r in success_records:
            rank = r.get('success_rank')
            if rank is not None:
                rank_distribution[rank] = rank_distribution.get(rank, 0) + 1
        
        attempt_counts = [r.get('total_attempts', 0) for r in self.results]
        avg_attempts = np.mean(attempt_counts) if attempt_counts else None
        
        visible_counts = [r.get('visible_count', 0) for r in self.results]
        avg_visible = np.mean(visible_counts) if visible_counts else None
        max_visible = np.max(visible_counts) if visible_counts else None
        
        doppler_failures = 0
        pointing_failures = 0
        total_checks = 0
        
        for r in self.results:
            for attempt in r.get('attempt_details', []):
                if attempt.get('ok_doppler') is not None:
                    total_checks += 1
                    if not attempt.get('ok_doppler'):
                        doppler_failures += 1
                    if not attempt.get('ok_pointing'):
                        pointing_failures += 1
        
        stats = {
            'total_time_points': total,
            'success_count': success_count,
            'success_rate_percent': float(success_rate),
            'access_delay_ms': {
                'mean': float(avg_delay_ms) if avg_delay_ms is not None else None,
                'median': float(median_delay_ms) if median_delay_ms is not None else None,
                'max': float(max_delay_ms) if max_delay_ms is not None else None
            },
            'success_rank_distribution': rank_distribution,
            'avg_attempts_per_time_point': float(avg_attempts) if avg_attempts is not None else None,
            'visible_satellites': {
                'mean': float(avg_visible) if avg_visible is not None else None,
                'max': int(max_visible) if max_visible is not None else None
            },
            'failure_analysis': {
                'total_checks': total_checks,
                'doppler_failures': doppler_failures,
                'pointing_failures': pointing_failures,
                'doppler_failure_rate': doppler_failures / max(1, total_checks),
                'pointing_failure_rate': pointing_failures / max(1, total_checks)
            }
        }
        
        print(f"\n{'='*60}")
        print(f"仿真统计报告")
        print(f"{'='*60}")
        print(f"总时间点数:      {total}")
        print(f"成功接入次数:    {success_count}")
        print(f"接入成功率:      {success_rate:.2f}%")
        if avg_visible is not None:
            print(f"平均可见卫星:    {avg_visible:.1f}颗 (最多{max_visible}颗)")
        if avg_delay_ms is not None:
            print(f"平均接入时间:    {avg_delay_ms:.2f} ms")
            print(f"中位接入时间:    {median_delay_ms:.2f} ms")
            print(f"最大接入时间:    {max_delay_ms:.2f} ms")
        if avg_attempts:
            print(f"平均尝试次数:    {avg_attempts:.2f}")
        
        print(f"\n成功排名分布:")
        for rank in sorted(rank_distribution.keys()):
            print(f"  排名{rank+1}: {rank_distribution[rank]}次 ({rank_distribution[rank]/success_count*100:.1f}%)")
        
        if total_checks > 0:
            print(f"\n判据失败分析:")
            print(f"  总检查次数:      {total_checks}")
            print(f"  多普勒失败:      {doppler_failures}次 ({doppler_failures/total_checks*100:.1f}%)")
            print(f"  指向误差失败:    {pointing_failures}次 ({pointing_failures/total_checks*100:.1f}%)")
        
        print(f"{'='*60}\n")
        
        return stats


def load_csv_trajectory(csv_file: str) -> Dict[float, Dict]:
    """
    从CSV文件加载终端轨迹
    
    CSV格式：
        Timestamp,Pos_X,Pos_Y,Pos_Z,Vel_X,Vel_Y,Vel_Z,Blocked
    
    坐标系: ECEF
    单位: 位置=km, 速度=km/s
    """
    trajectory = {}
    
    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        
        for row in reader:
            try:
                timestamp = float(row['Timestamp'])
                pos_x = float(row['Pos_X'])
                pos_y = float(row['Pos_Y'])
                pos_z = float(row['Pos_Z'])
                vel_x = float(row['Vel_X'])
                vel_y = float(row['Vel_Y'])
                vel_z = float(row['Vel_Z'])
                blocked = int(row.get('Blocked', 0)) if 'Blocked' in row else 0
                
                trajectory[timestamp] = {
                    'r_ecef_km': [pos_x, pos_y, pos_z],
                    'v_ecef_kmps': [vel_x, vel_y, vel_z],
                    'blocked': bool(blocked)
                }
            except (KeyError, ValueError) as e:
                print(f"[警告] 跳过无效行: {e}")
                continue
    
    if not trajectory:
        raise ValueError("CSV文件没有有效的轨迹数据")
    
    times = sorted(trajectory.keys())
    print(f"[OK] 从CSV加载了 {len(trajectory)} 个轨迹点")
    print(f"     时间范围: {int(times[0])} - {int(times[-1])} ({len(times)} 秒)")
    print(f"     坐标系: ECEF (地心地固坐标系)")
    print(f"     单位: 位置=km, 速度=km/s")
    
    first_state = trajectory[times[0]]
    r_mag = np.linalg.norm(first_state['r_ecef_km'])
    altitude = r_mag - 6371.0
    lat = np.degrees(np.arcsin(first_state['r_ecef_km'][2] / r_mag))
    lon = np.degrees(np.arctan2(first_state['r_ecef_km'][1], first_state['r_ecef_km'][0]))
    
    print(f"     终端位置: 纬度={lat:.2f}°, 经度={lon:.2f}°, 高度={altitude:.3f}km")
    
    return trajectory


def main():
    parser = argparse.ArgumentParser(
        description="低轨卫星通信接入仿真",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python src/main_simulation.py 
      --orbit_table data/orbit_table 
      --tle tle/SatConstellation.tle 
      --terminal_traj data/open_aircraft.csv 
      --start 1736223660 --end 1736223719 
      --elev_min 10 --off_axis_max 90 
      --output results/access_simulation.json
        """
    )
    
    parser.add_argument("--orbit_table", type=str, required=True, help="轨道表目录（真实轨道）")
    parser.add_argument("--tle", type=str, required=True, help="TLE文件路径（终端用于预测）")
    parser.add_argument("--terminal_traj", type=str, required=True, help="终端轨迹文件(CSV或JSON)")
    parser.add_argument("--start", type=float, required=True, help="起始时间(Unix秒)")
    parser.add_argument("--end", type=float, required=True, help="结束时间(Unix秒)")
    parser.add_argument("--step", type=float, default=1.0, help="时间步长(秒)")
    parser.add_argument("--top_n", type=int, default=5, help="Top-N候选数")
    parser.add_argument("--elev_min", type=float, default=10.0, help="最低仰角(度)，默认10")
    parser.add_argument("--off_axis_max", type=float, default=90.0, help="最大离轴角(度)，默认90")
    parser.add_argument("--carrier_freq", type=float, default=30e9, help="载波频率(Hz)，默认30GHz")
    parser.add_argument("--doppler_threshold", type=float, default=50_000, help="多普勒残差阈值(Hz)，默认50kHz")
    parser.add_argument("--output", type=str, default="access_simulation_results.json", help="输出文件")
    parser.add_argument("--verbose", action="store_true", help="输出详细诊断信息")
    
    args = parser.parse_args()
    
    if not Path(args.terminal_traj).exists():
        print(f"[错误] 轨迹文件不存在: {args.terminal_traj}")
        return
    
    traj_file = Path(args.terminal_traj)
    
    if traj_file.suffix.lower() == '.csv':
        print(f"[INFO] 加载CSV格式终端轨迹")
        term_traj = load_csv_trajectory(args.terminal_traj)
    elif traj_file.suffix.lower() == '.json':
        print(f"[INFO] 加载JSON格式终端轨迹")
        with open(args.terminal_traj, 'r') as f:
            term_traj = json.load(f)
        term_traj = {float(k): v for k, v in term_traj.items()}
    else:
        print(f"[错误] 不支持的文件格式: {traj_file.suffix}")
        return
    
    sim = AccessSimulation(
        orbit_table_dir=args.orbit_table,
        tle_file=args.tle,
        terminal_trajectory=term_traj,
        selector_config=None,
        judge_config=MsJudgeConfig(
            doppler_residual_threshold_hz=args.doppler_threshold,
            beamwidth_deg=5.0,
            pointing_fraction=0.1,
            verbose=args.verbose
        ),
        verbose=args.verbose
    )
    
    stats = sim.run(
        start_time=args.start,
        end_time=args.end,
        step=args.step,
        top_n=args.top_n,
        elev_min_deg=args.elev_min,
        off_axis_max_deg=args.off_axis_max,
        carrier_freq_hz=args.carrier_freq
    )
    
    output_data = {
        'simulation_config': {
            'orbit_table_dir': args.orbit_table,
            'tle_file': args.tle,
            'terminal_traj_file': args.terminal_traj,
            'start_time': args.start,
            'end_time': args.end,
            'step': args.step,
            'top_n': args.top_n,
            'elev_min_deg': args.elev_min,
            'off_axis_max_deg': args.off_axis_max,
            'carrier_freq_hz': args.carrier_freq,
            'doppler_threshold_hz': args.doppler_threshold
        },
        'statistics': stats,
        'detailed_results': sim.results
    }
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"[OK] 结果已保存至: {output_path}")


if __name__ == "__main__":
    main()