import streamlit as st
import pulp
import pandas as pd

# ================= 页面配置 =================
st.set_page_config(page_title="人机协作优化系统", layout="wide")
st.title("🤖 人机协作排班优化系统")
st.markdown("通过输入基础参数和岗位数据，自动求解最低总成本方案。")

# ================= 侧边栏：全局参数输入 =================
st.sidebar.header("⚙️ 全局参数设定")
w_base = st.sidebar.number_input("月薪 (元)", value=5000, step=100)
gamma = st.sidebar.number_input("周休折算 (如7/5=1.4)", value=1.4, step=0.1)
rho = st.sidebar.number_input("夜班溢价 (如8%填0.08)", value=0.08, step=0.01)
C_e = st.sidebar.number_input("设备年固定摊销 (元)", value=100000, step=10000)

st.sidebar.subheader("机器成本参数")
P = st.sidebar.number_input("机器单价 (元)", value=50000, step=1000)
r = st.sidebar.number_input("残值率", value=0.05, step=0.01)
alpha = st.sidebar.number_input("折旧年限", value=5, step=1)
m = st.sidebar.number_input("维护费率", value=0.10, step=0.01)
R = st.sidebar.number_input("机器月租金 (元)", value=2000, step=100)

st.sidebar.subheader("运行与排班参数")
H = st.sidebar.number_input("每班时长 (小时)", value=10, step=1)
kW = st.sidebar.number_input("机器功率 (千瓦)", value=5, step=1)
p_e = st.sidebar.number_input("电费单价 (元/度)", value=0.8, step=0.1)

# ================= 主页面：岗位数据表格 =================
st.subheader("📋 岗位基础数据（双击单元格可直接修改）")

# 初始数据
default_data = pd.DataFrame({
    "岗位": ["供包", "装卸", "装袋"],
    "白班基准人数": [10, 8, 5],
    "夜班基准人数": [5, 4, 2],
    "减人上限(0-1)": [0.5, 0.8, 0.0],
    "替代率(台顶人)": [0.5, 0.18, 0.0]
})

# 渲染可编辑表格 (修复新版Streamlit写法)
edited_df = st.data_editor(default_data, width='stretch', hide_index=True)

# ================= 求解逻辑 =================
if st.button("🚀 开始优化计算", type="primary", width='stretch'):

    with st.spinner("正在疯狂计算中，请稍候..."):
        try:
            # 1. 解析表格数据
            K = edited_df["岗位"].tolist()
            S = ['白班', '夜班']
            is_night = {'白班': 0, '夜班': 1}

            b = {}
            psi = {}
            tau = {}
            for _, row in edited_df.iterrows():
                k = row["岗位"]
                b[k] = {'白班': int(row["白班基准人数"] or 0), '夜班': int(row["夜班基准人数"] or 0)}
                psi[k] = float(row["减人上限(0-1)"] or 0)
                tau[k] = float(row["替代率(台顶人)"] or 0)

            # 2. 建模
            prob = pulp.LpProblem("Cost_Minimization", pulp.LpMinimize)

            x = {k: {s: prob.add_variable(f"x_{k}_{s}", lowBound=0, cat='Integer') for s in S} for k in K}
            a = {k: {s: prob.add_variable(f"a_{k}_{s}", lowBound=0, cat='Integer') for s in S} for k in K}
            y = {s: prob.add_variable(f"y_{s}", lowBound=0, cat='Integer') for s in S}
            U = prob.add_variable("U", lowBound=0, cat='Integer')
            V = prob.add_variable("V", lowBound=0, cat='Integer')
            W = prob.add_variable("W", lowBound=0, upBound=1, cat='Binary')

            # 目标函数
            labor_cost = pulp.lpSum([w_base * gamma * 12 * x[k][s] * (1 + rho * is_night[s]) for k in K for s in S])
            buy_cost = U * (P * (1 - r) / alpha + P * m)
            rent_cost = V * 12 * R
            elec_cost = pulp.lpSum([y[s] * H * 365 * kW * p_e for s in S])
            prob += C_e + labor_cost + buy_cost + rent_cost + elec_cost

            # 约束条件
            for k in K:
                for s in S:
                    prob += x[k][s] + a[k][s] == b[k][s]
                    prob += a[k][s] <= psi[k] * b[k][s]
                    prob += a[k][s] <= tau[k] * y[s]
            for s in S:
                prob += y[s] <= U + V

            prob += H * len(S) <= 20
            M = 1000000
            prob += U <= M * W
            prob += V <= M * (1 - W)

            # 3. 只求解一次！
            # 把原来的这行：
            # stats = prob.solve(pulp.COIN_CMD(msg=0))

            # 改成：
            stats = prob.solve(pulp.COIN_CMD(msg=0, gapRel=0))

            # 4. 结果展示
            st.divider()

            # 3. 直接判断返回状态
            # 把原来的这行：
            # if stats.status_str == 'Optimal':

            # 改成：
            if stats.status_str in ['Optimal', 'GapLimit', 'Integer Feasible']:
                st.success(f"✅ 求解成功！最低年总成本为：**{prob.objective.value():,.2f} 元**")

                # 结果分两列展示 (注意：这段代码必须缩进到 if 成功分支里面)
                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("👨‍💼 人员排班方案")
                    res_list = []
                    for k in K:
                        for s in S:
                            xv = int(x[k][s].value() or 0)
                            av = int(a[k][s].value() or 0)
                            if xv > 0 or av > 0:
                                res_list.append({"岗位": k, "班次": s, "留用人数": xv, "机器替代人数": av})
                    st.dataframe(pd.DataFrame(res_list), width='stretch', hide_index=True)

                with col2:
                    st.subheader("🤖 机器投入方案")
                    st.metric(label="购买机器", value=f"{int(U.value() or 0)} 台")
                    st.metric(label="租赁机器", value=f"{int(V.value() or 0)} 台")

                    y_list = [{"班次": s, "开机数量": int(y[s].value() or 0)} for s in S]
                    st.dataframe(pd.DataFrame(y_list), width='stretch', hide_index=True)

            else:
                st.error(f"❌ 求解失败，状态：{stats.status_str}。请检查参数是否合理。")

        except Exception as e:
            st.error(f"💥 发生错误：{e}。请检查表格输入的数字是否规范。")