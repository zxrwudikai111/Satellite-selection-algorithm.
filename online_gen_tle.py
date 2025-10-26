# -*- coding: utf-8 -*-
r"""
online_gen_tle.py
Generate orbit table in two layouts:
- time-major (R/V memmap): fast path for per-second bulk queries (recommended)
- sat-major (legacy .bin + index.json): keep compatibility with existing reader

使用方法：
python online_gen_tle.py 
  --tle tle/SatConstellation_1.tle 
  --out_dir data/orbit_table 
  --start 1736223630 --end 1736223730 --step 1 
  --format time-major
"""
from __future__ import annotations
import os
import re
import json
import argparse
import struct
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
from sgp4.api import Satrec, SGP4_ERRORS

# 使用项目内的 TEME 传播与 TEME→ECEF 转换，避免 astropy 兼容性问题
from sgp4_runtime import propagate_teme_km, teme_to_ecef_km


# ---------- 工具 ----------
def _ensure_py(obj):
    import numpy as _np
    if isinstance(obj, dict):
        return { _ensure_py(k): _ensure_py(v) for k, v in obj.items() }
    if isinstance(obj, (list, tuple)):
        return [ _ensure_py(v) for v in obj ]
    if isinstance(obj, (_np.integer,)):
        return int(obj)
    if isinstance(obj, (_np.floating,)):
        return float(obj)
    return obj


# === TLE 规范化（方案 A）======================================================
def _tle_checksum(line_1_to_68: str) -> str:
    """按 TLE 规则计算 checksum：所有数字相加 + 每个负号算 1，取 mod 10"""
    s = 0
    for ch in line_1_to_68[:68]:  # 只取前 68 列
        if ch.isdigit():
            s += ord(ch) - 48
        elif ch == '-':
            s += 1
    return str(s % 10)


def _format_tle_exp(x: float) -> str:
    """
    TLE 的 "压缩科学计数法"字段（8 列）：'±xxxxx±n'
    例如 0 -> ' 00000-0'； 1.7138e-5 -> ' 17138-4'
    """
    if not np.isfinite(x) or abs(x) < 1e-99:
        return " 00000-0"
    sgn = '-' if x < 0 else ' '
    xa = abs(x)
    # 选择 exp，使得 mantissa = xa / 10**exp 在 [0,1) 区间，且输出 5 位整数
    exp_field = int(np.floor(np.log10(xa))) + 1
    mant = xa / (10.0 ** exp_field)  # 0.xxxxx
    mant_int = int(np.round(mant * 1e5))
    if mant_int >= 100000:
        mant_int = 99999
    exp_sign = '+' if exp_field >= 0 else '-'
    exp_digit = abs(exp_field)
    # TLE 只有 1 位指数，过大时会被截断；对真实业务通常是 0/±1/±2
    if exp_digit > 9:
        exp_digit = 9
    return f"{sgn}{mant_int:05d}{exp_sign}{exp_digit:d}"


def _parse_tle_exp(s: str) -> float:
    """反解析 '±xxxxx±n' 为 float；不合法返回 0.0"""
    s = (s or "").strip()
    m = re.fullmatch(r"([ +\-])(\d{5})([+\-])(\d)", s)
    if not m:
        return 0.0
    sgn = -1.0 if m.group(1) == '-' else 1.0
    mant = int(m.group(2)) / 1e5
    exp = int(m.group(4))
    if m.group(3) == '-':
        exp = -exp
    return float(sgn * mant * (10.0 ** exp))


def _normalize_tle(name: str, l1: str, l2: str) -> Tuple[str, str]:
    """
    把"松散三行式"规范化为标准 69 列 TLE（两行都算 checksum）。
    仅依赖行内可见字段：sat#、epoch(YYDDD.DDDDDDDD)、ndot、nddot、bstar、ephtype、set#、incl、raan、ecc、argp、M、mean_motion、rev#。
    对缺失的"分类 U / 国际发射编号"用占位（基于 epoch_year 填 YY000A）。
    """
    # ---- Line 1：粗解析 ----
    # 允许形如：'1 44714           25007.18055556  .00000000  00000-0  00000-0 0 00002'
    t1 = l1.strip()
    if not t1.startswith('1'):
        raise ValueError("Line1 must start with '1'")
    # 拿到所有 token（去掉多余空格）
    tok1 = re.split(r"\s+", t1)
    # 至少要有 '1' 'satnum' 'epoch' 这三项
    if len(tok1) < 3:
        raise ValueError("Line1 tokens too few")
    try:
        satnum = int(tok1[1])
    except Exception:
        # 有些 TLE 写成 '1 44714U'，这时 tok1[1] 不是纯数字，尝试抓数字
        mnum = re.search(r"(\d+)", tok1[1])
        if not mnum:
            raise
        satnum = int(mnum.group(1))

    # 取 epoch token（形如 '25007.18055556' → year2=25, day=7.18055556）
    # 在 token 列表中搜索第一个匹配 ^\d{5}\.\d+ 的
    epoch_token = None
    for tk in tok1[2:]:
        if re.fullmatch(r"\d{5}\.\d+", tk):
            epoch_token = tk
            break
    if epoch_token is None:
        raise ValueError("Line1 epoch token not found (YYDDD.dddddddd)")
    epoch_year2 = int(epoch_token[:2])
    epoch_day = float(epoch_token[2:])  # DDD.dddddddd

    # 可选字段：ndot、nddot、bstar、ephtype、set#
    # 在 epoch 后按顺序抓取
    # ndot：10.8 浮点
    ndot = 0.0
    nddot = 0.0
    bstar = 0.0
    ephtype = 0
    setnum = 0

    # 找到 epoch_token 在 tok1 的索引
    k_ep = tok1.index(epoch_token)
    # 尝试直接抓后续 token
    if k_ep + 1 < len(tok1):
        try:
            ndot = float(tok1[k_ep+1])
        except Exception:
            ndot = 0.0
    if k_ep + 2 < len(tok1):
        nddot = _parse_tle_exp(tok1[k_ep+2])
    if k_ep + 3 < len(tok1):
        bstar = _parse_tle_exp(tok1[k_ep+3])
    if k_ep + 4 < len(tok1):
        try:
            ephtype = int(tok1[k_ep+4])
        except Exception:
            ephtype = 0
    if k_ep + 5 < len(tok1):
        try:
            setnum = int(tok1[k_ep+5])
        except Exception:
            setnum = 0

    # 分类与国际发射编号：缺失则按 epoch_year2 构造 'YY000A'（8 列）
    classification = 'U'
    intldesig = f"{epoch_year2:02d}{0:03d}{'A':<3s}"  # 'YY' + '000' + 'A  ' → 8 列

    # ---- Line 2：粗解析 ----
    # 允许形如：'2 44714 053.0188 000.1417 0004399 309.8081 125.6761 15.03854403000016'
    t2 = l2.strip()
    if not t2.startswith('2'):
        raise ValueError("Line2 must start with '2'")
    tok2 = re.split(r"\s+", t2)
    if len(tok2) < 8:
        # 可能 mean motion 与 rev# 粘一起，后面会单独拆
        pass

    # 读取 satnum2
    try:
        satnum2 = int(tok2[1])
    except Exception:
        mnum2 = re.search(r"(\d+)", tok2[1])
        if not mnum2:
            raise
        satnum2 = int(mnum2.group(1))
    if satnum2 != satnum:
        # 容忍，但最终按 line1 的 satnum 输出
        pass

    # 后续字段：incl, raan, ecc(7位无小数), argp, M, mean motion, rev#
    # 末 token 可能是 'mm + rev + checksum' 粘在一起
    # 先把末 token 拆成 'mm' 与 'rev'（可选 'checksum'）
    # 假设形如 '15.03854403000016' → mm=15.03854403, rev=00001, ck=6
    # 兼容 '15.03854403 00001' 两个独立 token
    def grab_float(idx, default=0.0):
        try:
            return float(tok2[idx])
        except Exception:
            return float(default)

    incl = grab_float(2, 0.0)
    raan = grab_float(3, 0.0)
    # ecc：若是 '0004399' 这种，转成 0.0004399
    ecc_raw = tok2[4] if len(tok2) > 4 else '0000000'
    m_ecc = re.fullmatch(r"(\d{7})", ecc_raw)
    if m_ecc:
        ecc = int(m_ecc.group(1)) / 1e7
    else:
        try:
            # 兜底：若写成 '0.0004399'
            ecc = float(ecc_raw)
        except Exception:
            ecc = 0.0

    argp = grab_float(5, 0.0)
    M = grab_float(6, 0.0)

    mm = 0.0
    revnum = 0
    # 合并后的最后一个 token
    tail = tok2[7] if len(tok2) > 7 else ""
    m_tail = re.fullmatch(r"(?P<mm>\d+\.\d+)(?P<rev>\d{5})(\d)?", tail)
    if m_tail:
        mm = float(m_tail.group("mm"))
        revnum = int(m_tail.group("rev"))
    else:
        # 尝试两段式：tok2[7]=mm, tok2[8]=rev
        if len(tok2) >= 9:
            try:
                mm = float(tok2[7])
            except Exception:
                mm = 0.0
            try:
                revnum = int(tok2[8])
            except Exception:
                revnum = 0
        else:
            # 兜底：从整行中正则抓 mm 与 rev#
            m_any = re.search(r"(\d+\.\d+)\s*(\d{5})(\s*\d)?$", t2)
            if m_any:
                mm = float(m_any.group(1))
                revnum = int(m_any.group(2))

    # ---- 重新格式化为标准 69 列 ----
    # Line 1（参照 NASA/TLE 定宽，末列补 checksum）：
    # 1 NNNNNC YYNNNPPP  YYDDD.DDDDDDDD  .XXXXXXXX  ±XXXXX±X  ±XXXXX±X 0 EEEE C
    l1_body = (
        f"1 {satnum:05d}{classification} "
        f"{intldesig:<8s} "
        f"{epoch_year2:02d}{epoch_day:012.8f} "
        f"{ndot:10.8f} "
        f"{_format_tle_exp(nddot):>8s} "
        f"{_format_tle_exp(bstar):>8s} "
        f"{ephtype:1d} "
        f"{setnum:4d}"
    )
    # pad 至 68 列（不含 checksum）
    if len(l1_body) < 68:
        l1_body = l1_body + " " * (68 - len(l1_body))
    l1_norm = l1_body + _tle_checksum(l1_body)

    # Line 2：
    # 2 NNNNN  iii.iiii  raan.rrrr  eeeeeee  argp.pppp  Mmmm.mmmm  nnn.nnnnnnn  rrrrr C
    ecc_7 = f"{int(round(ecc * 1e7)):07d}"
    l2_body = (
        f"2 {satnum:05d} "
        f"{incl:8.4f} "
        f"{raan:8.4f} "
        f"{ecc_7:>7s} "
        f"{argp:8.4f} "
        f"{M:8.4f} "
        f"{mm:11.8f} "
        f"{revnum:5d}"
    )
    if len(l2_body) < 68:
        l2_body = l2_body + " " * (68 - len(l2_body))
    l2_norm = l2_body + _tle_checksum(l2_body)

    return l1_norm, l2_norm
# ============================================================================


def _load_tle(path: str) -> Dict[str, Satrec]:
    """
    读取"三行式"TLE（name + L1 + L2），在喂给 twoline2rv 前做"方案 A"规范化。
    """
    sats: Dict[str, Satrec] = {}
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()]
    i = 0
    while i + 2 < len(lines):
        name, l1_raw, l2_raw = lines[i].strip(), lines[i+1].strip(), lines[i+2].strip()
        sid = name if name else (l1_raw[2:7].strip() if len(l1_raw) >= 7 else f"SAT_{i//3:04d}")
        try:
            l1, l2 = _normalize_tle(name, l1_raw, l2_raw)
            sat = Satrec.twoline2rv(l1, l2)
            sats[sid] = sat
        except Exception as e:
            print(f"[ERR] normalize/parse TLE failed for '{sid}': {e}")
        i += 3
    if not sats:
        raise RuntimeError(f"No valid TLE parsed from {path}")
    print(f"[OK] TLE parsed & normalized: {len(sats)} satrecs")
    return sats


# ---------- 生成：time-major ----------
def generate_time_major(
    tle_file: str,
    out_dir: str,
    t_start: int,
    t_end: int,
    step: int = 1,
):
    """
    写入：
      out_dir/R.mmap, V.mmap (float32, shape=(T, N, 3))   —— ECEF(km), ECEF(km/s)
      out_dir/times.npy (int64, shape=(T,))
      out_dir/sids.json (list[str], shape=(N,))
      out_dir/meta_time_major.json
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    sats = _load_tle(tle_file)
    sid_list: List[str] = list(sats.keys())
    N = len(sid_list)
    times = np.arange(int(t_start), int(t_end) + 1, int(step), dtype=np.int64)
    T = len(times)

    # 预分配 memmap（float32）
    R_path = os.path.join(out_dir, "R.mmap")
    V_path = os.path.join(out_dir, "V.mmap")
    R = np.memmap(R_path, dtype="float32", mode="w+", shape=(T, N, 3))
    V = np.memmap(V_path, dtype="float32", mode="w+", shape=(T, N, 3))

    # 主循环：按时间切片生成，顺序写入
    for ti, t in enumerate(times):
        r_buf = np.full((N, 3), np.nan, dtype=np.float32)
        v_buf = np.full((N, 3), np.nan, dtype=np.float32)

        for si, sid in enumerate(sid_list):
            sat = sats[sid]
            # TEME 传播 + 容错
            try:
                r_teme, v_teme = propagate_teme_km(sat, float(t))  # km, km/s
                if (not np.all(np.isfinite(r_teme))) or (not np.all(np.isfinite(v_teme))):
                    raise ValueError("non-finite TEME state")
                # TEME → ECEF
                r_ecef, v_ecef = teme_to_ecef_km(r_teme, v_teme, float(t))  # km, km/s
                r_buf[si, :] = r_ecef.astype(np.float32)
                v_buf[si, :] = v_ecef.astype(np.float32)
            except Exception as e:
                # 单星失败，写 NaN，记录一次日志（仅首秒打印，避免刷屏）
                if ti == 0:
                    msg = str(e)
                    code = None
                    if "SGP4 error code=" in msg:
                        try:
                            code = int(msg.split("SGP4 error code=")[1].split()[0])
                        except Exception:
                            code = None
                    reason = SGP4_ERRORS.get(code, "unknown")
                    print(f"[WARN] SGP4 fail sid={sid} @t={int(t)}: code={code} {reason}")

        R[ti, :, :] = r_buf
        V[ti, :, :] = v_buf

        if (ti % max(1, T // 20)) == 0:
            filled = int(np.isfinite(r_buf).reshape(-1, 3)[:, 0].sum())
            print(f"[TMJ] {ti+1:>5d}/{T}  t={int(t)}  filled={filled}/{N}")

    # 索引与元信息
    np.save(os.path.join(out_dir, "times.npy"), times)
    with open(os.path.join(out_dir, "sids.json"), "w", encoding="utf-8") as fw:
        json.dump(sid_list, fw, ensure_ascii=False, indent=2)

    meta = {
        "layout": "time-major",
        "R_path": os.path.basename(R_path),
        "V_path": os.path.basename(V_path),
        "dtype": "float32",
        "shape": [int(T), int(N), 3],
        "times": "times.npy",     # int64 unix seconds
        "sids": "sids.json"       # list[str], length=N
    }
    with open(os.path.join(out_dir, "meta_time_major.json"), "w", encoding="utf-8") as fw:
        json.dump(_ensure_py(meta), fw, ensure_ascii=False, indent=2)

    print(f"[OK] time-major written: R={R_path}, V={V_path}")
    print(f"[OK] times.npy / sids.json / meta_time_major.json ready")


# ---------- 生成：sat-major（兼容旧版） ----------
def generate_sat_major_legacy(
    tle_file: str,
    out_dir: str,
    index_json: str,
    t_start: int,
    t_end: int,
    step: int = 1,
    elev_min_deg: float = 10.0,      # 兼容旧参数：写入索引字段
    term_csv: Optional[str] = None   # 兼容旧参数：忽略
):
    """
    与旧版一致：每星一个 .bin，index.json 记录文件、时间范围、步长等。
    数据字段：ECEF 位置（km）+ TEME 速度（km/s），elev/remain 为兼容字段。
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    sats = _load_tle(tle_file)
    times = np.arange(int(t_start), int(t_end) + 1, int(step), dtype=int)

    index = {}
    for sid, sat in sats.items():
        pos_ecef = np.zeros((len(times), 3), dtype=float)
        vel_teme = np.zeros((len(times), 3), dtype=float)

        # elev/remain 仅为兼容字段，这里统一置固定值
        elevs = np.full(len(times), -90.0, dtype=float)
        remain = np.zeros(len(times), dtype=float)
        service_windows = []

        for i, t in enumerate(times):
            try:
                r_teme, v_teme = propagate_teme_km(sat, float(t))  # TEME
                if (not np.all(np.isfinite(r_teme))) or (not np.all(np.isfinite(v_teme))):
                    raise ValueError("non-finite TEME state")
                r_ecef, _v_ecef = teme_to_ecef_km(r_teme, v_teme, float(t))  # 旧格式：位置写 ECEF，速度仍写 TEME
                pos_ecef[i, :] = r_ecef
                vel_teme[i, :] = v_teme
            except Exception as e:
                # 单星失败，留 NaN/0
                pass

        # 写二进制 .bin：<I6f2f>
        bin_file = f"{sid}.bin"
        bin_path = os.path.join(out_dir, bin_file)
        with open(bin_path, "wb") as f:
            for i in range(len(times)):
                rec = struct.pack(
                    "<I6f2f",
                    int(times[i]),
                    float(pos_ecef[i, 0]), float(pos_ecef[i, 1]), float(pos_ecef[i, 2]),
                    float(vel_teme[i, 0]), float(vel_teme[i, 1]), float(vel_teme[i, 2]),
                    float(elevs[i]), float(remain[i])
                )
                f.write(rec)

        index[sid] = {
            "file": bin_file,
            "start": int(times[0]),
            "step": int(step),
            "records": int(len(times)),
            "service_windows": service_windows,
            "elev_min": float(elev_min_deg)
        }
        print(f"[OK] {sid}: {bin_file}  N={len(times)}  [{times[0]} .. {times[-1]}]")

    # 写 index.json
    Path(index_json).parent.mkdir(parents=True, exist_ok=True)
    with open(index_json, "w", encoding="utf-8") as fw:
        json.dump(_ensure_py(index), fw, indent=2, ensure_ascii=False)
    print(f"[OK] index.json -> {index_json}")


# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser(
        description="Generate orbit table from TLE: time-major memmap (fast) and/or sat-major legacy."
    )
    ap.add_argument("--tle", type=str, required=True, help="TLE 文件路径")
    ap.add_argument("--out_dir", type=str, required=True, help="输出目录")
    ap.add_argument("--index", type=str, help="索引文件路径（sat-major 模式需要）")
    ap.add_argument("--start", type=int, required=True, help="起始时间(Unix秒)")
    ap.add_argument("--end", type=int, required=True, help="结束时间(Unix秒)")
    ap.add_argument("--step", type=int, default=1, help="时间步长(秒)")
    ap.add_argument("--elev_min", type=float, default=10.0, help="最低仰角(度) - 仅用于 sat-major 索引字段")
    ap.add_argument("--term_csv", type=str, help="终端轨迹CSV文件 - 兼容参数，实际不使用")
    ap.add_argument("--format", type=str, default="time-major",
                    choices=["time-major", "sat-major", "both"],
                    help="输出布局：time-major（推荐）、sat-major（兼容旧版）或 both")

    args = ap.parse_args()

    # 参数验证
    if not Path(args.tle).exists():
        raise SystemExit(f"TLE 文件不存在: {args.tle}")
    
    if args.format in ("sat-major", "both") and not args.index:
        raise SystemExit("当 --format 为 sat-major/both 时，必须提供 --index")
    
    if args.end <= args.start:
        raise SystemExit(f"end_time ({args.end}) 必须大于 start_time ({args.start})")

    # 生成
    if args.format in ("time-major", "both"):
        print("[RUN] generate time-major layout ...")
        generate_time_major(
            tle_file=args.tle,
            out_dir=args.out_dir,
            t_start=args.start,
            t_end=args.end,
            step=args.step,
        )

    if args.format in ("sat-major", "both"):
        print("[RUN] generate sat-major (legacy) layout ...")
        generate_sat_major_legacy(
            tle_file=args.tle,
            out_dir=args.out_dir,
            index_json=args.index,
            t_start=args.start,
            t_end=args.end,
            step=args.step,
            elev_min_deg=args.elev_min,
            term_csv=args.term_csv
        )

    print("[DONE]")


if __name__ == "__main__":
    main()