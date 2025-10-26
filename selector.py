import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging

class SatelliteSelector:
    """
    TOPSIS选星算法，自动适配查表/冷启动两种模式和动态评分因子。
    支持外部自定义权重和指标顺序，输入数据字段有则用，无则跳过。

    Attributes:
        criteria_config: 评分因子配置列表，格式为 [(指标名, 权重, 趋势, 预处理函数), ...]
        logger: 日志记录器
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化卫星选择器

        Args:
            config: 配置字典，可包含 criteria_config 自定义配置
        """
        # 默认评分因子配置: (指标名, 权重, 趋势, 预处理函数)
        # 趋势: 1=越大越好, -1=越小越好
        # 预处理函数: 对原始值进行预处理，如取绝对值
        self.criteria_config = [
            ('elevation', 0.3, 1, None),     # 仰角
            ('off_axis', 0.2, -1, None),     # 离轴角
            ('doppler_shift', 0.3, -1, abs), # 多普勒频移（取绝对值）
            ('resource_score', 0, 1, None),  # 资源得分（保留接口暂不使用）
            ('remain_service', 0.1, 1, None) # 剩余服务时间（查表有，冷启动无）
        ]

        # 支持外部自定义配置
        if config and "criteria_config" in config:
            self.criteria_config = config["criteria_config"]

        # 设置日志
        self.logger = logging.getLogger(__name__)

        # 验证配置
        self._validate_config()

    # ----------------------------
    # 配置与数据预处理
    # ----------------------------
    def _validate_config(self) -> None:
        """验证配置参数的有效性"""
        if not self.criteria_config:
            raise ValueError("评分因子配置不能为空")

        for i, item in enumerate(self.criteria_config):
            if len(item) < 3:
                raise ValueError(f"配置项 {i} 格式错误，至少需要 (指标名, 权重, 趋势)")
            name, weight, direction = item[:3]
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"配置项 {i} 的指标名必须为非空字符串")
            if not isinstance(weight, (int, float)) or weight < 0:
                raise ValueError(f"配置项 {i} 的权重必须为非负数")
            if direction not in [1, -1]:
                raise ValueError(f"配置项 {i} 的趋势必须为 1 或 -1")

    def _preprocess_value(self, value: float, preprocessor: Optional[callable]) -> float:
        """
        对指标值进行预处理

        Args:
            value: 原始值
            preprocessor: 预处理函数

        Returns:
            预处理后的值
        """
        if preprocessor is None:
            return float(value)
        try:
            return float(preprocessor(value))
        except Exception as e:
            self.logger.warning(f"预处理失败: {e}, 使用原始值")
            return float(value)

    def _extract_criteria(self, available_fields: set, mode: str) -> List[Tuple]:
        """
        根据可用字段和模式提取有效的评分因子

        Args:
            available_fields: 可用的字段集合
            mode: 运行模式

        Returns:
            有效的评分因子列表
        """
        criteria = []
        for config_item in self.criteria_config:
            name = config_item[0]
            weight = config_item[1]

            # 跳过权重为0的指标
            if weight == 0:
                continue

            # remain_service 仅标准模式才使用
            if name == "remain_service" and mode != "standard":
                continue

            # 只使用可用的字段
            if name in available_fields:
                criteria.append(config_item)

        return criteria

    def _build_decision_matrix(self, visibility_results: Dict, criteria: List[Tuple]) -> Tuple[np.ndarray, List[str]]:
        """
        构建决策矩阵

        Args:
            visibility_results: 可见性结果字典
            criteria: 评分因子列表

        Returns:
            决策矩阵和卫星ID列表的元组
        """
        sat_ids = list(visibility_results.keys())
        X = []

        for sid in sat_ids:
            feat = []
            for config_item in criteria:
                name = config_item[0]
                preprocessor = config_item[3] if len(config_item) > 3 else None

                raw_value = visibility_results[sid].get(name, 0)
                processed_value = self._preprocess_value(raw_value, preprocessor)
                feat.append(processed_value)
            X.append(feat)

        return np.array(X, dtype=np.float64), sat_ids

    def _normalize_matrix(self, X: np.ndarray) -> np.ndarray:
        """
        归一化决策矩阵（min-max 到 [0,1]）

        Args:
            X: 原始决策矩阵

        Returns:
            归一化后的矩阵
        """
        if len(X.shape) == 1:
            X = X.reshape(-1, 1)

        Xnorm = np.zeros_like(X, dtype=np.float64)

        for i in range(X.shape[1]):
            col = X[:, i]
            vmin, vmax = np.min(col), np.max(col)

            if np.abs(vmax - vmin) > 1e-10:
                Xnorm[:, i] = (col - vmin) / (vmax - vmin)
            else:
                # 所有值相同时，采用均匀分布
                Xnorm[:, i] = 0.5
                self.logger.info(f"指标 {i} 的所有值相同，设置为中等水平 0.5")

        return Xnorm

    def _apply_weights(self, Xnorm: np.ndarray, criteria: List[Tuple]) -> np.ndarray:
        """
        应用权重到归一化矩阵

        Args:
            Xnorm: 归一化矩阵
            criteria: 评分因子列表

        Returns:
            加权后的矩阵
        """
        # 提取权重并归一化
        weights = np.array([config_item[1] for config_item in criteria], dtype=np.float64)
        weight_sum = np.sum(weights)

        if weight_sum > 1e-10:
            weights = weights / weight_sum
        else:
            # 权重全为0时，采用均匀权重
            weights = np.ones_like(weights) / len(weights)
            self.logger.warning("所有权重为0，采用均匀权重")

        # 应用归一化权重
        for i, weight in enumerate(weights):
            Xnorm[:, i] *= weight

        return Xnorm

    def _calculate_topsis_scores(self, Xnorm: np.ndarray, criteria: List[Tuple]) -> np.ndarray:
        """
        计算TOPSIS得分

        Args:
            Xnorm: 加权归一化矩阵
            criteria: 评分因子列表

        Returns:
            TOPSIS得分数组（贴近度系数）
        """
        # 提取方向信息
        directions = [config_item[2] for config_item in criteria]

        # 计算理想解和负理想解
        ideal_best = np.array([
            Xnorm[:, i].max() if directions[i] == 1 else Xnorm[:, i].min()
            for i in range(len(directions))
        ])

        ideal_worst = np.array([
            Xnorm[:, i].min() if directions[i] == 1 else Xnorm[:, i].max()
            for i in range(len(directions))
        ])

        # 计算到理想解和负理想解的距离
        dist_best = np.sqrt(np.sum((Xnorm - ideal_best) ** 2, axis=1))
        dist_worst = np.sqrt(np.sum((Xnorm - ideal_worst) ** 2, axis=1))

        # 计算TOPSIS得分
        with np.errstate(divide='ignore', invalid='ignore'):
            scores = dist_worst / (dist_best + dist_worst + 1e-10)
            # 处理可能的NaN值
            scores = np.nan_to_num(scores, nan=0.0)

        return scores

    # ----------------------------
    # 对外 API
    # ----------------------------
    def rank_candidates(
        self,
        visibility_results: Dict[str, Dict[str, Any]],
        mode: str = 'standard'
    ) -> Dict[str, float]:
        """
        计算所有候选的 TOPSIS 分数（与内部选择逻辑完全一致）

        Args:
            visibility_results: {sat_id: {指标名: 值}}
            mode: 'standard' 或 'coldstart'

        Returns:
            {sat_id: score} 映射
        """
        if not visibility_results:
            return {}

        if mode not in ['standard', 'coldstart']:
            raise ValueError(f"不支持的模式: {mode}")

        # 汇总实际可用指标
        available_fields = set()
        for satellite_data in visibility_results.values():
            if not isinstance(satellite_data, dict):
                raise ValueError("卫星数据必须为字典格式")
            available_fields.update(satellite_data.keys())
        if not available_fields:
            raise ValueError("没有可用的指标数据")

        # 筛选当前可用的评分因子（不在此处打日志，避免噪声）
        criteria = self._extract_criteria(available_fields, mode)
        if not criteria:
            raise RuntimeError("没有可用的选星评分因子！")

        # 构建 + 归一化 + 加权
        X, sat_ids = self._build_decision_matrix(visibility_results, criteria)
        if X.size == 0:
            raise ValueError("决策矩阵为空")

        Xnorm = self._normalize_matrix(X)
        Xnorm = self._apply_weights(Xnorm, criteria)

        # 计算 TOPSIS 分数
        scores = self._calculate_topsis_scores(Xnorm, criteria)

        return {sid: float(score) for sid, score in zip(sat_ids, scores)}

    def select_best_satellite(
        self,
        visibility_results: Dict[str, Dict[str, Any]],
        mode: str = 'standard'
    ) -> Tuple[Optional[str], Dict[str, Dict[str, Any]]]:
        """
        选择最佳卫星

        Args:
            visibility_results: 卫星可见性结果，格式为 {sat_id: {指标名: value}}
            mode: 选择模式，'standard' 或 'coldstart'

        Returns:
            (最佳卫星ID, {卫星ID: {'score': 得分, ...原始指标...}})

        Raises:
            ValueError: 输入数据无效时
            RuntimeError: 无可用评分因子时
        """
        # 输入与模式检查
        if not visibility_results:
            self.logger.warning("可见性结果为空")
            return None, {}
        if mode not in ['standard', 'coldstart']:
            raise ValueError(f"不支持的模式: {mode}")

        # 日志需要显示实际采用的评分因子
        available_fields = set()
        for satellite_data in visibility_results.values():
            if not isinstance(satellite_data, dict):
                raise ValueError("卫星数据必须为字典格式")
            available_fields.update(satellite_data.keys())
        if not available_fields:
            raise ValueError("没有可用的指标数据")

        criteria = self._extract_criteria(available_fields, mode)
        if not criteria:
            raise RuntimeError("没有可用的选星评分因子！")
        self.logger.info(f"使用的评分因子: {[c[0] for c in criteria]}")

        try:
            # 统一用 rank_candidates 计算分数，保证与展示一致
            score_map = self.rank_candidates(visibility_results, mode=mode)
            if not score_map:
                return None, {}

            # 选择最佳
            best_sid = max(score_map.keys(), key=lambda k: score_map[k])

            # 构建结果字典（将 score 与原指标合并）
            score_dict = {}
            for sid, sat_metrics in visibility_results.items():
                score_dict[sid] = {
                    'score': float(score_map.get(sid, 0.0)),
                    **sat_metrics
                }

            self.logger.info(f"选择的最佳卫星: {best_sid}, 得分: {score_map[best_sid]:.4f}")
            return best_sid, score_dict

        except Exception as e:
            self.logger.error(f"卫星选择过程中发生错误: {e}")
            raise
