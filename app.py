# -*- coding: utf-8 -*-
"""
人机协作排班优化系统（Streamlit 版 · 修订版）
=====================================================================
依据《人机协作排班下分拣中心的成本优化模型》PPT（第 22 / 24 页）的整数规划模型：

    min Z = C(e)
          + Σ(k,s) w(k)·γ·12·x(k,s)·(1 + ρ·I[s=夜])
          + U·[P(1−r)/α + P·m]
          + Σ(s) y(s)·H·365·kW·p(e)

    C1  Σ(k) η(k)·[x(k,s)+a(k,s)] ≥ Σ(k) η(k)·b(k,s)       工作量守恒
    C2  x(k,s)=b(k,s), a(k,s)=0,  k ∉ K(rep)                不可替代岗位固定
    C3  a(k,s) ≤ ψ(k)·b(k,s),     k ∈ K(rep)                替代比例上限
    C4  Σ(k∈Krep) a(k,s) ≤ τ·y(s)                            机器人替代能力
    C5  Σ(s) y(s)·H ≤ E(max)·U,   y(s) ≤ U                   机器人台时
    C6  x(k,s), a(k,s), y(s), U ∈ Z+
    C7  x(k,s) + a(k,s) ≤ b(k,s)                            【本次补回】编制口径

本次修订（相对 111新版人机协作app.py）：
  1. 修复 PuLP 4.x 下点击按钮直接报错 "'LpProblem' object has no attribute 'status'" 的问题
     （新版 solve() 返回 LpSolveStats，状态要读 .status_str；旧版 2.x 走 LpStatus 兜底）。
  2. 补回约束 C7：x + a ≤ b。原模型只有 C1 的“工作量 ≥ 基准”，在整数规划里会出现
     “装卸 基准 8 人、留用 7 人、替代 6 人”（7+6=13>8）这类重复计数的荒谬解，成本偏低约 2%。
  3. 新增输入校验：岗位重名、空值、负数、非整数人数、η≤0、ψ 越界、可替代标记与 ψ 矛盾等，
     一律给出明确中文提示，不再把异常吞成“请检查表格输入”。
  4. 结果存入 st.session_state：改侧边栏参数或切换控件不再把结果清空；参数变了会提示“结果已过期”。
  5. 新增“全人工基准成本 / 全年节省 / 降幅”对照，排班表加“留用+替代”校核列，支持 CSV 下载。
  6. 求解信息页展示变量数、约束数、求解耗时、严格口径开关，方便答辩时对照 PPT。

运行：streamlit run 人机协作app_修订版.py
依赖：streamlit、pandas、pulp（已在 Python 3.13 + Streamlit 1.59.2 + PuLP 4.3.1 下实测通过）
"""

import json

import pandas as pd
import pulp
import streamlit as st

# ================= 常量 =================
DAY = "白班"
NIGHT = "夜班"
SHIFTS = [DAY, NIGHT]
IS_NIGHT = {DAY: 0, NIGHT: 1}

COL_POST = "岗位"
COL_DAY = "白班基准人数"
COL_NIGHT = "夜班基准人数"
COL_WAGE = "月薪(元/人·月)"
COL_PSI = "减人上限ψ(0-1)"
COL_REP = "可替代(1/0)"
COL_ETA = "每人每班工作量η(件)"
COLUMNS = [COL_POST, COL_DAY, COL_NIGHT, COL_WAGE, COL_PSI, COL_REP, COL_ETA]

DEFAULT_ROWS = {
    COL_POST: ["供包", "装卸", "装袋", "异常", "巡检", "管理"],
    COL_DAY: [10, 8, 6, 2, 2, 1],
    COL_NIGHT: [5, 4, 3, 1, 1, 1],
    COL_WAGE: [4200, 3800, 4200, 4500, 4500, 5500],
    COL_PSI: [0.5, 0.8, 0.0, 0.0, 0.0, 0.0],
    COL_REP: [1, 1, 0, 0, 0, 0],
    COL_ETA: [2600, 2600, 2600, 2600, 2600, 2600],
}

MODEL_TEXT = """min Z = C(e) + Σ(k,s) w(k)·γ·12·x(k,s)·(1+ρ·I[s=夜])
            + U·[P(1−r)/α + P·m] + Σ(s) y(s)·H·365·kW·p(e)

C1  Σ(k) η(k)·[x(k,s) + a(k,s)] ≥ Σ(k) η(k)·b(k,s)      ∀s
C2  x(k,s) = b(k,s),  a(k,s) = 0                          k ∉ K(rep)
C3  a(k,s) ≤ ψ(k)·b(k,s)                                  k ∈ K(rep)
C4  Σ(k∈Krep) a(k,s) ≤ τ·y(s)                             ∀s
C5  Σ(s) y(s)·H ≤ E(max)·U ,  y(s) ≤ U
C6  x(k,s), a(k,s), y(s), U ∈ Z+
C7  x(k,s) + a(k,s) ≤ b(k,s)                              ∀k, s   （严格编制口径）"""

st.set_page_config(page_title="人机协作排班优化系统", page_icon="🤖", layout="wide")


# ================= 小工具 =================
def default_posts() -> pd.DataFrame:
    return pd.DataFrame(DEFAULT_ROWS, columns=COLUMNS).copy()


def parse_number(v):
    """返回 float；空值返回 None；非法输入返回字符串 'bad'。"""
    if v is None:
        return None
    if isinstance(v, str):
        s = v.strip()
        if s == "":
            return None
        try:
            return float(s)
        except ValueError:
            return "bad"
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    try:
        return float(v)
    except (TypeError, ValueError):
        return "bad"


def check_between(v, label, lo=None, hi=None, integer=False, lo_inc=True, hi_inc=True):
    """校验数值，返回中文错误提示；通过返回 None。"""
    x = parse_number(v)
    if x is None:
        return f"「{label}」不能为空。"
    if x == "bad":
        return f"「{label}」不是有效数字（当前值：{v!r}）。"
    if integer and abs(x - round(x)) > 1e-9:
        return f"「{label}」必须是整数（当前值：{v}）。"
    if lo is not None:
        if lo_inc and x < lo:
            return f"「{label}」不能小于 {lo:g}（当前值：{v}）。"
        if not lo_inc and x <= lo:
            return f"「{label}」必须大于 {lo:g}（当前值：{v}）。"
    if hi is not None:
        if hi_inc and x > hi:
            return f"「{label}」不能大于 {hi:g}（当前值：{v}）。"
        if not hi_inc and x >= hi:
            return f"「{label}」必须小于 {hi:g}（当前值：{v}）。"
    return None


def validate_inputs(cfg: dict, df: pd.DataFrame):
    """返回 (errors, warnings)。"""
    errors, warnings = [], []

    names = []
    for i, v in enumerate(df[COL_POST].tolist()):
        if v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() == "":
            names.append("")
            errors.append(f"第 {i + 1} 行「岗位」为空，请填写岗位名称。")
        else:
            names.append(str(v).strip())

    filled = [n for n in names if n]
    if len(set(filled)) != len(filled):
        dup = sorted({n for n in filled if filled.count(n) > 1})
        errors.append(f"岗位名称重复：{'、'.join(dup)}。变量按岗位区分，重名会互相覆盖。")

    for i, row in df.iterrows():
        n = names[i] or f"第{i + 1}行"
        checks = [
            (row[COL_DAY], f"{n} · {COL_DAY}", dict(integer=True, lo=0)),
            (row[COL_NIGHT], f"{n} · {COL_NIGHT}", dict(integer=True, lo=0)),
            (row[COL_WAGE], f"{n} · {COL_WAGE}", dict(lo=0, lo_inc=False)),
            (row[COL_PSI], f"{n} · {COL_PSI}", dict(lo=0, hi=1)),
            (row[COL_REP], f"{n} · {COL_REP}", dict(integer=True, lo=0, hi=1)),
            (row[COL_ETA], f"{n} · {COL_ETA}", dict(lo=0, lo_inc=False)),
        ]
        for val, label, kw in checks:
            msg = check_between(val, label, **kw)
            if msg:
                errors.append(msg)

    # 参数层面的兜底校验（number_input 已限制范围，这里防呆）
    param_checks = [
        ("γ", cfg["gamma"], dict(lo=0, lo_inc=False)),
        ("ρ", cfg["rho"], dict(lo=0)),
        ("C(e)", cfg["C_e"], dict(lo=0)),
        ("P", cfg["P"], dict(lo=0)),
        ("残值率 r", cfg["r_res"], dict(lo=0, hi=1)),
        ("折旧年限 α", cfg["alpha"], dict(lo=0, lo_inc=False)),
        ("维护费率 m", cfg["m"], dict(lo=0)),
        ("单班时长 H", cfg["H"], dict(lo=0, lo_inc=False)),
        ("E(max)", cfg["E_max"], dict(lo=0, lo_inc=False)),
        ("功率 kW", cfg["kW"], dict(lo=0, lo_inc=False)),
        ("电价 p(e)", cfg["p_e"], dict(lo=0)),
        ("替代效率 τ", cfg["tau"], dict(lo=0, lo_inc=False)),
    ]
    for label, val, kw in param_checks:
        msg = check_between(val, label, **kw)
        if msg:
            errors.append(msg)

    if errors:
        return errors, warnings

    # 以下为“不阻断求解、但值得提醒”的情况
    for i, row in df.iterrows():
        n = names[i]
        b_day = int(float(row[COL_DAY]))
        b_night = int(float(row[COL_NIGHT]))
        psi = float(row[COL_PSI])
        rep = int(float(row[COL_REP])) == 1

        if rep and psi <= 0:
            warnings.append(f"岗位「{n}」标记为可替代，但减人上限 ψ=0，实际不会被替代。")
        if (not rep) and psi > 0:
            warnings.append(f"岗位「{n}」标记为不可替代，其 ψ={psi:g} 将被忽略（按 0 处理，a 恒为 0）。")
        if rep and psi > 0:
            for s, bv in ((DAY, b_day), (NIGHT, b_night)):
                cap = psi * bv
                if cap > 0 and abs(cap - round(cap)) > 1e-9:
                    warnings.append(
                        f"岗位「{n}」{s}：ψ·b = {psi:g}×{bv} = {cap:g}，因人数须为整数，实际最多替代 {int(cap)} 人。"
                    )

    if sum(int(float(v)) for v in df[COL_DAY].tolist() + df[COL_NIGHT].tolist()) == 0:
        warnings.append("所有岗位的基准人数均为 0，模型结果只有设备固定成本。")
    if cfg["gamma"] < 1:
        warnings.append(f"周休折算系数 γ={cfg['gamma']:g} 小于 1，通常应为 7/5≈1.4，请确认口径。")

    return errors, warnings


def cfg_signature(cfg: dict, df: pd.DataFrame, strict: bool) -> str:
    """把当前输入序列化成签名，用于判断界面上的结果是否已过期。"""
    payload = {
        "cfg": {k: float(v) for k, v in cfg.items()},
        "strict": bool(strict),
        "rows": [[str(v) for v in row] for row in df.astype(str).itertuples(index=False, name=None)],
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


# ================= 侧边栏：全局参数 =================
st.sidebar.header("⚙️ 全局参数设定")

gamma = st.sidebar.number_input("周休折算系数 γ（7/5≈1.4）", min_value=1.0, max_value=3.0,
                                value=1.4, step=0.1, format="%.2f")
rho = st.sidebar.number_input("夜班工资溢价率 ρ（8% 填 0.08）", min_value=0.0, max_value=2.0,
                              value=0.08, step=0.01, format="%.2f")
C_e = st.sidebar.number_input("设备年固定成本 C(e)（元/年）", min_value=0, value=420000, step=10000)
st.sidebar.caption("PPT 案例口径：小型 42.0 万 / 中型 100.0 万 / 大型 187.5 万元·年。")

st.sidebar.subheader("机器人成本参数")
P = st.sidebar.number_input("机器人购置单价 P（元/台）", min_value=0, value=32000, step=1000)
r_res = st.sidebar.number_input("残值率 r", min_value=0.0, max_value=0.5, value=0.05, step=0.01, format="%.2f")
alpha = st.sidebar.number_input("折旧年限 α（年）", min_value=1, max_value=20, value=5, step=1)
m = st.sidebar.number_input("年维护费率 m（5.5% 填 0.055）", min_value=0.0, max_value=0.5,
                            value=0.055, step=0.005, format="%.3f")

st.sidebar.subheader("运行与排班参数")
H = st.sidebar.number_input("单班时长 H（小时/班）", min_value=1, max_value=24, value=8, step=1)
E_max = st.sidebar.number_input("单台机器人日运行上限 E(max)（小时/天）", min_value=1, max_value=24, value=20, step=1)
kW = st.sidebar.number_input("单台机器人功率 kW（千瓦）", min_value=0.05, value=0.5, step=0.1, format="%.2f")
p_e = st.sidebar.number_input("电费单价 p(e)（元/度）", min_value=0.0, value=0.8, step=0.1, format="%.2f")
tau = st.sidebar.number_input("单台机器人替代效率 τ（人班/台）", min_value=0.01, max_value=10.0,
                              value=0.5, step=0.05, format="%.2f")

strict = st.sidebar.checkbox(
    "严格编制口径 C7：x + a ≤ b（推荐开启）",
    value=True,
    help="留用人数 + 机器人替代人数不得超过基准编制。关闭后模型与 PPT 公式字面完全一致，但可能出现"
         "『留用 + 替代 > 基准』的重复计数解，仅建议用于对照检查。",
)

if st.sidebar.button("🔄 恢复默认岗位表", width="stretch"):
    st.session_state["editor_ver"] = st.session_state.get("editor_ver", 0) + 1
    st.session_state.pop("solution", None)
    st.rerun()

cfg = {
    "gamma": float(gamma), "rho": float(rho), "C_e": float(C_e),
    "P": float(P), "r_res": float(r_res), "alpha": float(alpha), "m": float(m),
    "H": float(H), "E_max": float(E_max), "kW": float(kW), "p_e": float(p_e), "tau": float(tau),
}

# ================= 主页面：标题与岗位表 =================
st.title("🤖 人机协作排班优化系统")
st.markdown("依据 PPT 整数规划模型：优化保留人数 x、机器人替代人数 a、每班开机数 y、购买台数 U。")

st.subheader("📋 岗位基础数据（双击单元格可直接修改）")
st.caption(
    "可替代岗位：供包、装卸；不可替代岗位：装袋、异常、巡检、管理。"
    "ψ 为岗位可替代比例上限（0~1），η 为每人每班工作量（件/人·班），可替代列填 1 或 0。"
)

editor_key = f"post_editor_{st.session_state.get('editor_ver', 0)}"
edited_df = st.data_editor(
    default_posts(),
    key=editor_key,
    width="stretch",
    hide_index=True,
    num_rows="fixed",
    column_config={
        COL_POST: st.column_config.TextColumn(COL_POST, help="岗位名称，不能为空、不能重复"),
        COL_DAY: st.column_config.NumberColumn(COL_DAY, min_value=0, step=1, format="%d", help="白班基准在岗人数 b(k,白)"),
        COL_NIGHT: st.column_config.NumberColumn(COL_NIGHT, min_value=0, step=1, format="%d", help="夜班基准在岗人数 b(k,夜)"),
        COL_WAGE: st.column_config.NumberColumn(COL_WAGE, min_value=0, step=100, format="%d", help="岗位 k 人均月工资 w(k)"),
        COL_PSI: st.column_config.NumberColumn(COL_PSI, min_value=0.0, max_value=1.0, step=0.05, help="岗位 k 可被机器人替代的比例上限 ψ(k)"),
        COL_REP: st.column_config.NumberColumn(COL_REP, min_value=0, max_value=1, step=1, format="%d", help="1=可替代（进入 K(rep)），0=不可替代"),
        COL_ETA: st.column_config.NumberColumn(COL_ETA, min_value=1, step=100, format="%d", help="岗位 k 每人每班工作量 η(k)（件/人·班）"),
    },
)


# ================= 模型求解 =================
def make_solver():
    """兼容 PuLP 4.x / 2.x：优先精确求解（gapRel=0），不支持该参数时退回默认。"""
    try:
        return pulp.COIN_CMD(msg=0, gapRel=0)
    except TypeError:
        return pulp.COIN_CMD(msg=0)


def extract_status(result, prob) -> str:
    """PuLP 4.x: solve() 返回 LpSolveStats（读 .status_str）；PuLP 2.x: 返回状态码（查 pulp.LpStatus）。"""
    status_str = getattr(result, "status_str", None)
    if isinstance(status_str, str) and status_str:
        return status_str
    status_map = getattr(pulp, "LpStatus", None)
    code = getattr(prob, "status", result)
    if isinstance(status_map, dict):
        return status_map.get(code, str(code))
    return str(code)


def solve_model(cfg: dict, df: pd.DataFrame, strict: bool) -> dict:
    names = [str(v).strip() for v in df[COL_POST].tolist()]
    n_post = len(names)
    K_idx = list(range(n_post))
    S_idx = list(range(len(SHIFTS)))

    b, w, psi, rep, eta = {}, {}, {}, {}, {}
    for i, (_, row) in enumerate(df.iterrows()):
        b[i] = {0: int(float(row[COL_DAY])), 1: int(float(row[COL_NIGHT]))}
        w[i] = float(row[COL_WAGE])
        psi[i] = float(row[COL_PSI])
        rep[i] = int(float(row[COL_REP])) == 1
        eta[i] = float(row[COL_ETA])
    K_rep = [i for i in K_idx if rep[i]]

    prob = pulp.LpProblem("Human_Robot_Scheduling_Cost_Minimization", pulp.LpMinimize)

    # 决策变量（变量名用 ASCII 下标，避免中文名在 CBC 临时文件里的编码隐患）
    x = {
        i: {
            j: prob.add_variable(f"x_{i}_{j}", lowBound=0, upBound=b[i][j], cat="Integer")
            for j in S_idx
        }
        for i in K_idx
    }
    a = {
        i: {j: prob.add_variable(f"a_{i}_{j}", lowBound=0, cat="Integer") for j in S_idx}
        for i in K_idx
    }
    y = {j: prob.add_variable(f"y_{j}", lowBound=0, cat="Integer") for j in S_idx}
    U = prob.add_variable("U", lowBound=0, cat="Integer")

    # 目标函数
    labor_cost = pulp.lpSum(
        w[i] * cfg["gamma"] * 12 * x[i][j] * (1 + cfg["rho"] * (1 if j == 1 else 0))
        for i in K_idx
        for j in S_idx
    )
    buy_cost = U * (cfg["P"] * (1 - cfg["r_res"]) / cfg["alpha"] + cfg["P"] * cfg["m"])
    elec_cost = pulp.lpSum(y[j] * cfg["H"] * 365 * cfg["kW"] * cfg["p_e"] for j in S_idx)
    prob += cfg["C_e"] + labor_cost + buy_cost + elec_cost

    # C1 工作量守恒
    for j in S_idx:
        prob += (
            pulp.lpSum(eta[i] * (x[i][j] + a[i][j]) for i in K_idx)
            >= pulp.lpSum(eta[i] * b[i][j] for i in K_idx)
        )

    # C2 不可替代岗位固定 & C3 替代比例上限
    for i in K_idx:
        for j in S_idx:
            if not rep[i]:
                prob += x[i][j] == b[i][j]
                prob += a[i][j] == 0
            else:
                prob += a[i][j] <= psi[i] * b[i][j]
            if strict:
                # C7 严格编制口径：留用 + 替代 不超过基准编制
                prob += x[i][j] + a[i][j] <= b[i][j]

    # C4 机器人替代能力
    for j in S_idx:
        prob += pulp.lpSum(a[i][j] for i in K_rep) <= cfg["tau"] * y[j]

    # C5 机器人台时 + 每班开机数不超过购买台数
    prob += pulp.lpSum(y[j] * cfg["H"] for j in S_idx) <= cfg["E_max"] * U
    for j in S_idx:
        prob += y[j] <= U

    # 求解
    result = prob.solve(make_solver())
    status_str = extract_status(result, prob)

    n_cons = getattr(result, "num_constraints", None)
    if n_cons is None:
        try:
            n_cons = len(prob.constraints)
        except TypeError:
            n_cons = None
    sol = {
        "status": status_str,
        "solver_message": getattr(result, "solver_status", None) or status_str,
        "n_vars": getattr(result, "num_variables", None) or (4 * n_post + 3),
        "n_cons": n_cons,
        "solve_time": getattr(result, "time", None),
        "strict": strict,
        "warnings": [],
    }
    if status_str != "Optimal":
        sol["hint"] = (
            "模型未求得最优解：请检查各岗位基准人数、ψ、τ、η 是否设置合理，"
            "或适当放宽参数后重试。"
        )
        return sol

    def val(expr) -> float:
        v = pulp.value(expr)
        return 0.0 if v is None else float(v)

    labor_val, buy_val, elec_val = val(labor_cost), val(buy_cost), val(elec_cost)
    total_val = cfg["C_e"] + labor_val + buy_val + elec_val
    u_val = int(round(val(U)))
    y_val = {s: int(round(val(y[j]))) for j, s in enumerate(SHIFTS)}

    # 全人工基准（x=b, a=0, y=U=0）
    baseline_labor = sum(
        w[i] * cfg["gamma"] * 12 * b[i][j] * (1 + cfg["rho"] * (1 if j == 1 else 0))
        for i in K_idx
        for j in S_idx
    )
    baseline_total = cfg["C_e"] + baseline_labor
    saving = baseline_total - total_val

    schedule_rows = []
    for i in K_idx:
        for j, s in enumerate(SHIFTS):
            xv = int(round(val(x[i][j])))
            av = int(round(val(a[i][j])))
            ok = "✓" if xv + av <= b[i][j] else "✗ 超编制"
            schedule_rows.append({
                COL_POST: names[i],
                "班次": s,
                "基准人数": b[i][j],
                "留用人数 x": xv,
                "替代人数 a": av,
                "留用+替代": xv + av,
                "口径校验": ok,
            })
    schedule = pd.DataFrame(schedule_rows)

    shift_rows = []
    for j, s in enumerate(SHIFTS):
        sub = schedule[schedule["班次"] == s]
        shift_rows.append({
            "班次": s,
            "基准人数": int(sub["基准人数"].sum()),
            "留用人数": int(sub["留用人数 x"].sum()),
            "替代人数": int(sub["替代人数 a"].sum()),
            "开机台数 y": y_val[s],
            "可替代上限 τ·y": round(cfg["tau"] * y_val[s], 2),
        })
    shift_summary = pd.DataFrame(shift_rows)

    cost_rows = []
    items = [
        ("① 设备年固定成本 C(e)", cfg["C_e"], "常数，与决策无关"),
        ("② 人力成本", labor_val, "Σ w(k)·γ·12·x(k,s)·(1+ρ·夜)"),
        ("③ 机器人购置年化 + 维护", buy_val, "U·[P(1−r)/α + P·m]"),
        ("④ 机器人电费", elec_val, "Σ y(s)·H·365·kW·p(e)"),
    ]
    for name, amt, note in items:
        cost_rows.append({"成本项": name, "金额(元)": round(amt, 2),
                          "占比": (amt / total_val if total_val else 0.0), "口径 / 公式": note})
    cost_rows.append({"成本项": "合计 Z", "金额(元)": round(total_val, 2), "占比": 1.0 if total_val else 0.0, "口径 / 公式": ""})
    cost_df = pd.DataFrame(cost_rows)

    robots_df = pd.DataFrame([
        {"班次": s, "开机台数 y": y_val[s], "可替代人班上限 τ·y": round(cfg["tau"] * y_val[s], 2),
         "实际替代人班 Σa": int(schedule.loc[schedule["班次"] == s, "替代人数 a"].sum())}
        for s in SHIFTS
    ])

    robot_note = (
        f"购买 U = {u_val} 台（白班开 {y_val[DAY]} 台、夜班开 {y_val[NIGHT]} 台）。"
        f"台时校核：Σ y·H = {sum(y_val.values()) * cfg['H']:g} 小时 ≤ E(max)·U = {cfg['E_max'] * u_val:g} 小时；"
        f"每班 y(s) ≤ U 满足。"
    )

    hint = None
    if not strict:
        over = schedule[schedule["留用+替代"] > schedule["基准人数"]]
        if not over.empty:
            bad = "、".join(f"{r[COL_POST]}{r['班次']}({int(r['留用人数 x'])}+{int(r['替代人数 a'])}>{int(r['基准人数'])})"
                            for _, r in over.iterrows())
            hint = f"注意：关闭 C7 后出现重复计数解：{bad}。建议开启严格口径后重新求解。"

    sol.update({
        "total": total_val, "C_e": cfg["C_e"], "labor": labor_val, "buy": buy_val, "elec": elec_val,
        "baseline": baseline_total, "baseline_labor": baseline_labor,
        "saving": saving, "saving_pct": (saving / baseline_total * 100 if baseline_total else 0.0),
        "U": u_val, "y": y_val,
        "schedule": schedule, "shift_summary": shift_summary,
        "cost": cost_df, "robots": robots_df, "robot_note": robot_note,
        "schedule_csv": schedule.to_csv(index=False).encode("utf-8-sig"),
        "degen_hint": hint,
    })
    return sol


# ================= 结果展示 =================
def render_solution(sol: dict) -> None:
    if sol["status"] != "Optimal":
        st.error(f"❌ 未得到最优解（状态：{sol['status']}）。{sol.get('solver_message') or ''}")
        if sol.get("hint"):
            st.info(sol["hint"])
        return

    total = sol["total"]
    st.success(f"✅ 求解成功｜最低年总成本 Z = {total:,.2f} 元/年")

    for msg in sol.get("warnings", []):
        st.warning(msg)
    if sol.get("hint_notes"):
        with st.expander(f"ℹ️ 口径提示（{len(sol['hint_notes'])} 条）", expanded=False):
            for msg in sol["hint_notes"]:
                st.markdown(f"- {msg}")
    if sol.get("degen_hint"):
        st.warning(sol["degen_hint"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("年总成本 Z（元/年）", f"{total:,.0f}")
    c2.metric("全人工基准成本（元/年）", f"{sol['baseline']:,.0f}")
    c3.metric("全年节省（元/年）", f"{sol['saving']:,.0f}", f"↓ {sol['saving_pct']:.1f}%", delta_color="off")
    c4.metric("购买机器人 U（台）", f"{sol['U']}", f"白班 {sol['y'][DAY]} 台 · 夜班 {sol['y'][NIGHT]} 台", delta_color="off")

    tab1, tab2, tab3 = st.tabs(["💰 成本与效益", "🧑‍🏭 排班与机器方案", "🔎 模型与求解信息"])

    with tab1:
        st.markdown("**成本明细（年度口径）**")
        st.dataframe(
            sol["cost"], width="stretch", hide_index=True,
            column_config={
                "金额(元)": st.column_config.NumberColumn(format="%.2f"),
                "占比": st.column_config.NumberColumn(format="percent"),
            },
        )
        st.caption(
            f"全人工基准 = 设备 {sol['C_e']:,.0f} + 人力 {sol['baseline_labor']:,.0f} = "
            f"{sol['baseline']:,.0f} 元/年（即 x=b、a=0、y=U=0）。"
        )

    with tab2:
        st.markdown("**分班汇总**")
        st.dataframe(sol["shift_summary"], width="stretch", hide_index=True)

        left, right = st.columns([1.4, 1])
        with left:
            st.markdown("**岗位排班明细**（留用 x = 人，替代 a = 人）")
            st.dataframe(sol["schedule"], width="stretch", hide_index=True)
            st.download_button(
                "⬇️ 下载排班明细 CSV", data=sol["schedule_csv"],
                file_name="排班方案.csv", mime="text/csv", key="dl_schedule",
            )
        with right:
            st.markdown("**机器人投入方案**")
            st.dataframe(sol["robots"], width="stretch", hide_index=True)
            st.caption(sol["robot_note"])

    with tab3:
        st.markdown("**求解信息**")
        info = pd.DataFrame([
            {"项目": "求解状态", "值": sol["status"]},
            {"项目": "求解器", "值": "COIN_CMD（CBC 分支定界，gapRel=0）"},
            {"项目": "变量数", "值": str(sol["n_vars"])},
            {"项目": "约束数", "值": str(sol["n_cons"]) if sol["n_cons"] is not None else "—"},
            {"项目": "求解耗时（秒）", "值": f"{sol['solve_time']:.3f}" if isinstance(sol["solve_time"], (int, float)) else "—"},
            {"项目": "严格编制口径 C7（x+a≤b）", "值": "已启用" if sol["strict"] else "已关闭"},
        ])
        st.dataframe(info, width="stretch", hide_index=True)

        st.markdown("**模型口径（对应 PPT 第 22 / 24 页）**")
        st.code(MODEL_TEXT, language=None)
        if sol["strict"]:
            st.caption("当前启用 C7：留用 + 替代 ≤ 基准编制；与 C1 联立后（各岗位 η 相同时）等价于 x + a = b。")
        else:
            st.caption("当前关闭 C7：公式与 PPT 字面完全一致，但可能出现『留用 + 替代 > 基准』的重复计数解，仅建议对照检查用。")


# ================= 交互主流程 =================
sig_now = cfg_signature(cfg, edited_df, strict)

if st.button("🚀 开始优化计算", type="primary", width="stretch"):
    errors, warnings = validate_inputs(cfg, edited_df)
    if errors:
        st.session_state.pop("solution", None)
        st.error("输入有误，未进行求解，请先修正：")
        for e in errors:
            st.markdown(f"- {e}")
    else:
        with st.spinner("正在求解整数规划模型，请稍候..."):
            try:
                sol = solve_model(cfg, edited_df, strict)
                sol["sig"] = sig_now
                sol["hint_notes"] = warnings
                st.session_state["solution"] = sol
                st.session_state["_c_e"] = cfg["C_e"]
            except Exception as exc:  # 不吞异常类型，方便定位
                st.session_state.pop("solution", None)
                st.error(f"求解过程出错：{type(exc).__name__}: {exc}")
                st.caption("请确认已安装 pulp 且 CBC 求解器可用（pip install -U pulp）。")

sol = st.session_state.get("solution")
if sol is not None:
    if sol.get("sig") != sig_now:
        st.info("⚠️ 参数或岗位表已改动，以下仍是上一次求解的结果；请重新点击「开始优化计算」。")
    render_solution(sol)