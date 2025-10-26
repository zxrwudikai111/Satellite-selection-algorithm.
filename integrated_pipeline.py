# -*- coding: utf-8 -*-
r"""
integrated_pipeline.py - 完整仿真流程集成脚本
================================================================
一键运行完整流程：
1. 生成轨道表(模块一)
2. 运行接入仿真(模块二+三+四)
3. 运行切换仿真(可选)
4. 生成可视化报告

使用示例：
    python integrated_pipeline.py \
        --config config/simulation_config.json \
        --output_dir results/run_001
"""

from __future__ import annotations
import json
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional
import numpy as np


class IntegratedPipeline:
    """完整仿真流程管理器"""
    
    def __init__(self, config: Dict, output_dir: str):
        """
        初始化
        
        Args:
            config: 配置字典
            output_dir: 输出目录
        """
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建子目录
        self.orbit_dir = self.output_dir / "orbit_table"
        self.results_dir = self.output_dir / "results"
        self.logs_dir = self.output_dir / "logs"
        
        for d in [self.orbit_dir, self.results_dir, self.logs_dir]:
            d.mkdir(parents=True, exist_ok=True)
        
        # 运行信息
        self.run_info = {
            'start_time': datetime.now().isoformat(),
            'config': config,
            'steps_completed': []
        }
    
    def step1_generate_orbit_table(self) -> bool:
        """步骤1：生成轨道表"""
        print(f"\n{'='*60}")
        print("步骤 1/4: 生成轨道表(真值数据)")
        print(f"{'='*60}\n")
        
        cfg = self.config.get('orbit_generation', {})
        
        cmd = [
            "python", "online_gen_tle.py",
            "--tle", cfg.get('tle_file', 'tle/SatConstellation_1.tle'),
            "--out_dir", str(self.orbit_dir),
            "--start", str(cfg.get('start_time')),
            "--end", str(cfg.get('end_time')),
            "--step", str(cfg.get('step', 1)),
            "--format", "time-major"
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            print(result.stdout)
            
            self.run_info['steps_completed'].append({
                'step': 1,
                'name': 'generate_orbit_table',
                'status': 'success',
                'output_dir': str(self.orbit_dir)
            })
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"[错误] 轨道表生成失败: {e.stderr}")
            self.run_info['steps_completed'].append({
                'step': 1,
                'name': 'generate_orbit_table',
                'status': 'failed',
                'error': e.stderr
            })
            return False
    
    def step2_prepare_terminal_trajectory(self) -> bool:
        """步骤2：准备终端轨迹"""
        print(f"\n{'='*60}")
        print("步骤 2/4: 准备终端轨迹")
        print(f"{'='*60}\n")
        
        cfg = self.config.get('terminal_trajectory', {})
        traj_file = cfg.get('file')
        
        if traj_file and Path(traj_file).exists():
            print(f"[OK] 使用已有轨迹文件: {traj_file}")
            self.term_traj_file = traj_file
            
        else:
            # 生成示例轨迹
            print("[INFO] 生成示例终端轨迹(低轨圆轨道)")
            
            start = self.config['orbit_generation']['start_time']
            end = self.config['orbit_generation']['end_time']
            step = self.config['orbit_generation'].get('step', 1)
            
            trajectory = self._generate_circular_orbit_trajectory(
                start, end, step,
                altitude_km=cfg.get('altitude_km', 500),
                inclination_deg=cfg.get('inclination_deg', 53)
            )
            
            self.term_traj_file = self.output_dir / "terminal_trajectory.json"
            with open(self.term_traj_file, 'w') as f:
                json.dump(trajectory, f, indent=2)
            
            print(f"[OK] 轨迹已保存至: {self.term_traj_file}")
        
        self.run_info['steps_completed'].append({
            'step': 2,
            'name': 'prepare_terminal_trajectory',
            'status': 'success',
            'file': str(self.term_traj_file)
        })
        return True
    
    def step3_run_access_simulation(self) -> bool:
        """步骤3：运行接入仿真"""
        print(f"\n{'='*60}")
        print("步骤 3/4: 运行接入仿真")
        print(f"{'='*60}\n")
        
        from main_simulation import AccessSimulation, MsJudgeConfig
        
        # 加载终端轨迹
        with open(self.term_traj_file, 'r') as f:
            term_traj = json.load(f)
        term_traj = {float(k): v for k, v in term_traj.items()}
        
        # 配置
        access_cfg = self.config.get('access_simulation', {})
        
        # 初始化仿真器
        sim = AccessSimulation(
            orbit_table_dir=str(self.orbit_dir),
            terminal_trajectory=term_traj,
            judge_config=MsJudgeConfig(
                carrier_freq_hz=access_cfg.get('carrier_freq_hz', 12e9),
                delta_f_sc_hz=access_cfg.get('delta_f_sc_hz', 120000),
                residual_threshold_ratio=access_cfg.get('residual_threshold_ratio', 0.02),
                beamwidth_deg=access_cfg.get('beamwidth_deg', 5.0),
                pointing_fraction=access_cfg.get('pointing_fraction', 0.1),
                ms_step=access_cfg.get('ms_step', 5),
                stale_epoch_offset_s=access_cfg.get('stale_epoch_offset_s', 6*3600)
            )
        )
        
        # 运行
        stats = sim.run(
            start_time=self.config['orbit_generation']['start_time'],
            end_time=self.config['orbit_generation']['end_time'],
            step=self.config['orbit_generation'].get('step', 1),
            top_n=access_cfg.get('top_n', 5)
        )
        
        # 保存结果
        access_result_file = self.results_dir / "access_simulation.json"
        with open(access_result_file, 'w') as f:
            json.dump({
                'statistics': stats,
                'detailed_results': sim.results
            }, f, indent=2)
        
        print(f"[OK] 接入仿真结果已保存至: {access_result_file}")
        
        self.run_info['steps_completed'].append({
            'step': 3,
            'name': 'access_simulation',
            'status': 'success',
            'output_file': str(access_result_file),
            'success_rate': stats.get('success_rate_percent')
        })
        
        # 保存最后成功的卫星ID用于切换仿真
        if sim.results:
            last_success = [r for r in sim.results if r.get('success')]
            if last_success:
                self.initial_sid_for_handover = last_success[-1].get('best_sid')
            else:
                self.initial_sid_for_handover = None
        
        return True
    
    def step4_run_handover_simulation(self) -> bool:
        """步骤4：运行切换仿真(可选)"""
        if not self.config.get('handover_simulation', {}).get('enabled', False):
            print(f"\n{'='*60}")
            print("步骤 4/4: 切换仿真(已跳过)")
            print(f"{'='*60}\n")
            self.run_info['steps_completed'].append({
                'step': 4,
                'name': 'handover_simulation',
                'status': 'skipped'
            })
            return True
        
        print(f"\n{'='*60}")
        print("步骤 4/4: 运行切换仿真")
        print(f"{'='*60}\n")
        
        if not hasattr(self, 'initial_sid_for_handover') or self.initial_sid_for_handover is None:
            print("[警告] 无初始服务卫星，跳过切换仿真")
            return False
        
        from handover_simulation import HandoverSimulation
        
        # 加载终端轨迹
        with open(self.term_traj_file, 'r') as f:
            term_traj = json.load(f)
        term_traj = {float(k): v for k, v in term_traj.items()}
        
        # 运行切换仿真
        ho_cfg = self.config.get('handover_simulation', {})
        
        sim = HandoverSimulation(
            orbit_table_dir=str(self.orbit_dir),
            terminal_trajectory=term_traj
        )
        
        stats = sim.run(
            start_time=ho_cfg.get('start_time', self.config['orbit_generation']['start_time']),
            end_time=ho_cfg.get('end_time', self.config['orbit_generation']['end_time']),
            initial_sid=self.initial_sid_for_handover,
            step=ho_cfg.get('step', 1.0)
        )
        
        # 保存结果
        handover_result_file = self.results_dir / "handover_simulation.json"
        with open(handover_result_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"[OK] 切换仿真结果已保存至: {handover_result_file}")
        
        self.run_info['steps_completed'].append({
            'step': 4,
            'name': 'handover_simulation',
            'status': 'success',
            'output_file': str(handover_result_file),
            'total_handovers': stats.get('total_handovers')
        })
        
        return True
    
    def finalize(self):
        """完成并保存运行信息"""
        self.run_info['end_time'] = datetime.now().isoformat()
        
        info_file = self.output_dir / "run_info.json"
        with open(info_file, 'w') as f:
            json.dump(self.run_info, f, indent=2)
        
        print(f"\n{'='*60}")
        print("流程完成!")
        print(f"{'='*60}")
        print(f"输出目录: {self.output_dir}")
        print(f"运行信息: {info_file}")
        print(f"完成步骤: {len([s for s in self.run_info['steps_completed'] if s['status'] == 'success'])}/4")
        print(f"{'='*60}\n")
    
    # ==================== 辅助方法 ====================
    
    @staticmethod
    def _generate_circular_orbit_trajectory(start: float,
                                           end: float,
                                           step: float,
                                           altitude_km: float = 500,
                                           inclination_deg: float = 53) -> Dict:
        """生成圆轨道终端轨迹"""
        times = np.arange(start, end + step, step)
        trajectory = {}
        
        # 轨道参数
        EARTH_RADIUS = 6371.0
        MU = 398600.44  # km^3/s^2
        
        r = EARTH_RADIUS + altitude_km
        omega = np.sqrt(MU / r**3)  # rad/s
        
        inc_rad = np.radians(inclination_deg)
        
        for t in times:
            theta = omega * (t - start)
            
            # 轨道平面内坐标
            x_orbit = r * np.cos(theta)
            y_orbit = r * np.sin(theta)
            z_orbit = 0.0
            
            # 旋转到倾角平面(简化：绕x轴旋转)
            r_ecef = [
                x_orbit,
                y_orbit * np.cos(inc_rad),
                y_orbit * np.sin(inc_rad)
            ]
            
            # 速度
            vx_orbit = -r * omega * np.sin(theta)
            vy_orbit = r * omega * np.cos(theta)
            
            v_ecef = [
                vx_orbit,
                vy_orbit * np.cos(inc_rad),
                vy_orbit * np.sin(inc_rad)
            ]
            
            trajectory[float(t)] = {
                'r_ecef_km': r_ecef,
                'v_ecef_kmps': v_ecef
            }
        
        return trajectory
    
    def run(self):
        """运行完整流程"""
        print(f"\n{'#'*60}")
        print(f"# 低轨卫星通信系统仿真流程")
        print(f"# 输出目录: {self.output_dir}")
        print(f"{'#'*60}\n")
        
        # 步骤1：生成轨道表
        if not self.step1_generate_orbit_table():
            print("[错误] 步骤1失败，终止流程")
            return False
        
        # 步骤2：准备终端轨迹
        if not self.step2_prepare_terminal_trajectory():
            print("[错误] 步骤2失败，终止流程")
            return False
        
        # 步骤3：接入仿真
        if not self.step3_run_access_simulation():
            print("[错误] 步骤3失败，终止流程")
            return False
        
        # 步骤4：切换仿真(可选)
        self.step4_run_handover_simulation()
        
        # 完成
        self.finalize()
        
        return True


# ==================== 配置文件示例 ====================
DEFAULT_CONFIG = {
    "orbit_generation": {
        "tle_file": "tle/SatConstellation_1.tle",
        "start_time": 1736223630,
        "end_time": 1736223730,
        "step": 1
    },
    "terminal_trajectory": {
        "file": None,  # None=自动生成
        "altitude_km": 500,
        "inclination_deg": 53
    },
    "access_simulation": {
        "carrier_freq_hz": 12e9,
        "delta_f_sc_hz": 120000,
        "residual_threshold_ratio": 0.02,
        "beamwidth_deg": 5.0,
        "pointing_fraction": 0.1,
        "ms_step": 5,
        "stale_epoch_offset_s": 21600,
        "top_n": 5
    },
    "handover_simulation": {
        "enabled": True,
        "start_time": None,  # None=使用orbit_generation的时间
        "end_time": None,
        "step": 1.0,
        "remain_threshold_s": 60.0,
        "score_improvement_threshold": 0.1
    }
}


# ==================== 主程序 ====================
def main():
    parser = argparse.ArgumentParser(
        description="低轨卫星通信系统完整仿真流程",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例配置文件 (simulation_config.json):
{
  "orbit_generation": {
    "tle_file": "tle/SatConstellation_1.tle",
    "start_time": 1736223630,
    "end_time": 1736223730,
    "step": 1
  },
  "terminal_trajectory": {
    "file": null,
    "altitude_km": 500,
    "inclination_deg": 53
  },
  "access_simulation": {
    "carrier_freq_hz": 12000000000,
    "delta_f_sc_hz": 120000,
    "residual_threshold_ratio": 0.02,
    "beamwidth_deg": 5.0,
    "pointing_fraction": 0.1,
    "ms_step": 5,
    "stale_epoch_offset_s": 21600,
    "top_n": 5
  },
  "handover_simulation": {
    "enabled": true,
    "remain_threshold_s": 60.0
  }
}
        """
    )
    
    parser.add_argument(
        "--config", 
        type=str, 
        help="配置文件路径(JSON格式)"
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        required=True,
        help="输出目录"
    )
    parser.add_argument(
        "--generate_config",
        action="store_true",
        help="生成默认配置文件模板并退出"
    )
    
    args = parser.parse_args()
    
    # 生成配置模板
    if args.generate_config:
        config_path = Path("simulation_config_template.json")
        with open(config_path, 'w') as f:
            json.dump(DEFAULT_CONFIG, f, indent=2)
        print(f"[OK] 默认配置文件已生成: {config_path}")
        return
    
    # 加载配置
    if args.config:
        config_path = Path(args.config)
        if not config_path.exists():
            print(f"[错误] 配置文件不存在: {args.config}")
            return
        
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        print(f"[OK] 已加载配置文件: {args.config}")
    else:
        print("[INFO] 未指定配置文件，使用默认配置")
        config = DEFAULT_CONFIG
    
    # 运行流程
    pipeline = IntegratedPipeline(
        config=config,
        output_dir=args.output_dir
    )
    
    success = pipeline.run()
    
    if success:
        print("\n✅ 仿真流程全部完成!")
    else:
        print("\n❌ 仿真流程部分失败，请查看日志")


if __name__ == "__main__":
    main()