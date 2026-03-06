\
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

@dataclass
class EmotionState:
    stress: int
    energy: int
    mood: int
    confidence: int
    time_pressure: int

    def clamp(self) -> "EmotionState":
        def c(x): return max(1, min(10, int(x)))
        self.stress = c(self.stress)
        self.energy = c(self.energy)
        self.mood = c(self.mood)
        self.confidence = c(self.confidence)
        self.time_pressure = c(self.time_pressure)
        return self

    def load_index(self) -> float:
        s = (self.stress - 1) / 9
        e = 1 - (self.energy - 1) / 9
        m = 1 - (self.mood - 1) / 9
        c = 1 - (self.confidence - 1) / 9
        t = (self.time_pressure - 1) / 9
        return float(0.28*s + 0.22*e + 0.18*m + 0.18*c + 0.14*t)

    def decision_timing(self) -> Tuple[str, str]:
        idx = self.load_index()
        if idx >= 0.75:
            return ("Not ideal", "情绪负荷很高：除非紧急，否则建议先睡一觉/等24小时再做不可逆决定。")
        if idx >= 0.50:
            return ("Caution", "情绪负荷中等：可做结构化比较，但建议设置退出机制与备选。")
        return ("OK", "状态较稳：适合做长期权衡。")

    def assistant_cards(self) -> List[str]:
        tips: List[str] = []
        timing, msg = self.decision_timing()
        tips.append(f"决策时机：{timing} — {msg}")
        if self.stress >= 8:
            tips.append("压力高：更容易灾难化推理 → 做 Premortem，把担忧写成风险+对策。")
        if self.energy <= 3:
            tips.append("精力低：优先选择‘最小投入’的一步；避免今天拍板大决定。")
        if self.confidence <= 3:
            tips.append("信心低：先做信息增量动作（试学/试用/咨询）再承诺。")
        if self.time_pressure >= 8:
            tips.append("时间压力大：先确定‘最低可接受方案’，避免完美主义拖延。")
        if self.load_index() >= 0.70:
            tips.append("总体：负荷偏高 → 默认更偏‘可逆性+最小后悔’，把决定拆成 24–72h 小实验。")
        return tips

@dataclass
class ValueProfile:
    health: int
    freedom: int
    growth: int
    income: int
    def clamp(self) -> "ValueProfile":
        def c(x): return max(0, min(10, int(x)))
        self.health = c(self.health); self.freedom = c(self.freedom)
        self.growth = c(self.growth); self.income = c(self.income)
        return self

def suggest_weights_from_values(criteria: List[str], values: ValueProfile) -> Dict[str, float]:
    v = values.clamp()
    w = {c: 1.0 for c in criteria}
    for c in criteria:
        cl = c.lower()
        if "health" in cl or "burnout" in cl or "sleep" in cl:
            w[c] += 0.25 * v.health
        if "freedom" in cl or "flex" in cl or "autonomy" in cl:
            w[c] += 0.25 * v.freedom
        if "growth" in cl or "learning" in cl or "skill" in cl:
            w[c] += 0.25 * v.growth
        if "income" in cl or "money" in cl or "salary" in cl:
            w[c] += 0.25 * v.income
        if "risk" in cl:
            w[c] += 0.10 * (v.health + v.freedom)
    return w

def eisenhower(importance: int, urgency: int):
    importance = max(1, min(10, int(importance)))
    urgency = max(1, min(10, int(urgency)))
    if importance >= 6 and urgency >= 6:
        return ("Do", "重要且紧急：马上做（切块+专注）。")
    if importance >= 6 and urgency < 6:
        return ("Schedule", "重要不紧急：安排时间做（给日期/里程碑）。")
    if importance < 6 and urgency >= 6:
        return ("Delegate/Simplify", "不重要但紧急：能委派就委派；否则用最低标准快速完成。")
    return ("Eliminate", "不重要且不紧急：删除/推迟/降低优先级。")

def weighted_scoring(options: List[str], criteria: List[str], weights: Dict[str, float], scores: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    w = np.array([max(0.0, float(weights.get(c, 0.0))) for c in criteria], dtype=float)
    if w.sum() <= 0:
        w = np.ones(len(criteria), dtype=float)
    w = w / w.sum()
    out = {}
    for opt in options:
        s = np.array([float(scores.get(opt, {}).get(c, 0.0)) for c in criteria], dtype=float)
        out[opt] = float(np.dot(w, s))
    return out

def minimax_regret(options: List[str], criteria: List[str], direction: Dict[str, str], scores: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    best = {}
    for c in criteria:
        vals = [float(scores.get(o, {}).get(c, 0.0)) for o in options]
        best[c] = min(vals) if direction.get(c, "max") == "min" else max(vals) if vals else 0.0
    regrets = {o: 0.0 for o in options}
    for o in options:
        mx = 0.0
        for c in criteria:
            v = float(scores.get(o, {}).get(c, 0.0))
            if direction.get(c, "max") == "min":
                reg = max(0.0, v - best[c])
            else:
                reg = max(0.0, best[c] - v)
            mx = max(mx, reg)
        regrets[o] = float(mx)
    return regrets

def reversibility_model(options: List[str], reversible: Dict[str, bool], cost_to_reverse: Dict[str, float], emo: EmotionState) -> Dict[str, float]:
    idx = emo.load_index()
    out = {}
    for o in options:
        rev = 1.0 if reversible.get(o, True) else 0.0
        cost = max(0.0, float(cost_to_reverse.get(o, 0.0)))
        penalty = (1.2 + 1.8*idx) * (1.0 - rev)
        out[o] = float((1.0 + 0.8*rev) - 0.03*cost - penalty)
    return out

def expected_value(options: List[str], outcomes: List[str], probs: Dict[str, float], payoff: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    p = np.array([max(0.0, float(probs.get(o, 0.0))) for o in outcomes], dtype=float)
    if p.sum() <= 0:
        p = np.ones(len(outcomes), dtype=float)
    p = p / p.sum()
    out = {}
    for opt in options:
        v = np.array([float(payoff.get(opt, {}).get(outc, 0.0)) for outc in outcomes], dtype=float)
        out[opt] = float(np.dot(p, v))
    return out

def premortem_template() -> List[str]:
    return [
        "假设 6 个月后失败：最可能失败在哪里？（列 3 条）",
        "哪些关键假设如果不成立，这个决定就会变糟？",
        "哪些风险是你现在没在看（信息盲区/情绪盲区）？",
        "退出触发器：出现什么信号就立刻调整/止损？",
        "Plan B / Plan C 是什么？",
    ]

def recommend_from_rank(scores: Dict[str, float], higher_is_better: bool = True):
    items = sorted(scores.items(), key=lambda x: x[1], reverse=higher_is_better)
    return (items[0][0] if items else ""), items

def top_sensitivity(criteria: List[str], weights: Dict[str, float], scores: Dict[str, Dict[str, float]], best: str, runner_up: str) -> List[str]:
    if not best or not runner_up:
        return []
    out = []
    for c in criteria:
        w = float(weights.get(c, 1.0))
        gap = (float(scores.get(best, {}).get(c, 0.0)) - float(scores.get(runner_up, {}).get(c, 0.0))) * w
        out.append((abs(gap), c, gap))
    out.sort()
    return [f"{c}（差值*权重={gap:.2f}）" for _, c, gap in out[:2]]
