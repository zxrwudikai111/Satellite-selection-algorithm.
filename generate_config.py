#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
generate_config.py - 快速生成仿真配置文件
使用方法：
    python src\generate_config.py                    # 生成默认配置
    python generate_config.py custom_config.json # 指定输出文件名
"""

import json
import sys
from pathlib import Path

# 默认配置模板
DEFAULT_CONFIG = {
    "orbit_generation": {
        "tle_file": "tle/SatConstellation_1.tle",
        "start_time": 1736223630,
        "end_time": 1736223730,
        "step": 1,
        "comment": "时间范围: 2025-01-07 12:00:30 - 12:02:10 (100秒)"
    },
    "terminal_trajectory": {
        "file": None,
        "altitude_km": 500,
        "inclination_deg": 53,
        "comment": "file=null时自动生成圆轨道轨迹"
    },
    "access_simulation": {
        "carrier_freq_hz": 12000000000,
        "delta_f_sc_hz": 120000,
        "residual_threshold_ratio": 0.02,
        "beamwidth_deg": 5.0,
        "pointing_fraction": 0.1,
        "ms_step": 5,
        "stale_epoch_offset_s": 21600,
        "top_n": 5,
        "comment": "residual_threshold = 0.02 * 120000 = 2400Hz; pointing_threshold = 5.0 * 0.1 = 0.5度"
    },
    "handover_simulation": {
        "enabled": True,
        "start_time": None,
        "end_time": None,
        "step": 1.0,
        "remain_threshold_s": 60.0,
        "score_improvement_threshold": 0.1,
        "comment": "start_time/end_time为null时使用orbit_generation的时间"
    }
}

def main():
    # 获取输出文件名
    if len(sys.argv) > 1:
        output_file = sys.argv[1]
    else:
        output_file = "simulation_config.json"
    
    output_path = Path(output_file)
    
    # 检查文件是否已存在
    if output_path.exists():
        response = input(f"文件 '{output_file}' 已存在，是否覆盖? (y/N): ")
        if response.lower() not in ['y', 'yes']:
            print("已取消")
            return
    
    # 写入配置文件
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(DEFAULT_CONFIG, f, indent=2, ensure_ascii=False)
    
    print(f"✅ 配置文件已生成: {output_path}")
    print(f"\n📝 配置说明:")
    print(f"  - TLE文件路径: {DEFAULT_CONFIG['orbit_generation']['tle_file']}")
    print(f"  - 时间范围: {DEFAULT_CONFIG['orbit_generation']['start_time']} - {DEFAULT_CONFIG['orbit_generation']['end_time']}")
    print(f"  - 接入判据: 多普勒残差<2400Hz, 指向误差<0.5°")
    print(f"  - 切换模式: {'启用' if DEFAULT_CONFIG['handover_simulation']['enabled'] else '禁用'}")
    print(f"\n🚀 下一步运行:")
    print(f"  python src/integrated_pipeline.py --config {output_file} --output_dir results/run_001")

if __name__ == "__main__":
    main()