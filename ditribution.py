import pandas as pd
import numpy as np
from fitter import Fitter
import warnings
warnings.filterwarnings('ignore')

# ================== 你需要修改的两个参数 ==================
FILE_PATH = "DATA.xlsx"   # 改成你的一分一段表文件路径
FULL_SCORE = 750               # 高考满分，根据实际省份修改
# ========================================================

def parse_score(score_str, full_score):
    """将 '692以上' '100以下' 这类单元格转换为一个代表性分数"""
    if isinstance(score_str, (int, float)):
        return int(score_str)  # 正常数字分数

    s = str(score_str).strip().replace(" ", "")
    
    if "以上" in s:
        low = int(s.replace("以上", ""))
        # 区间 [low+1, full_score]，取中间值
        return (low + 1 + full_score) / 2
    elif "以下" in s:
        high = int(s.replace("以下", ""))
        # 区间 [0, high-1]，取中间值
        return (0 + high - 1) / 2
    else:
        # 纯数字字符串
        return int(s)

def load_sheet_to_scores(file_path, sheet_name, full_score):
    """读取单个工作簿，还原为带权重的分数数组"""
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    
    # 自动识别分数和人数列（假设第一列是分数，第二列是人数）
    score_col = df.columns[0]
    count_col = df.columns[1]
    
    scores_weighted = []
    for _, row in df.iterrows():
        raw_score = row[score_col]
        count = int(row[count_col])
        if count <= 0:
            continue
        
        # 将“xxx以上/以下”转为代表性分数
        score_value = parse_score(raw_score, full_score)
        # 按人数重复该分数，构建原始样本
        scores_weighted.extend([score_value] * count)
    
    return np.array(scores_weighted)

def fit_distributions(data, label):
    """使用 fitter 自动拟合多种分布并输出最优结果"""
    print(f"\n{'='*50}")
    print(f"正在分析：{label}  样本量：{len(data)}")
    
    # 选定要尝试的分布（偏正态、正态、Beta、对数正态等）
    # 注意：Beta 分布需要数据在 (0,1) 区间，这里先将分数缩放到该区间
    # 同时为了防止边界值0/1，做一点微小映射
    scaled_data = (data - data.min()) / (data.max() - data.min() + 1e-6)
    scaled_data = np.clip(scaled_data, 1e-6, 1 - 1e-6)
    
    distributions = ['skewnorm', 'beta', 'norm', 'lognorm', 'gamma', 'johnsonsu']
    
    # 对原始数据拟合无界分布（skewnorm, norm, lognorm, gamma, johnsonsu）
    # 对缩放后数据拟合 beta
    f = Fitter(data, distributions=['skewnorm', 'norm', 'lognorm', 'gamma', 'johnsonsu'])
    f.fit()
    print("\n无界分布拟合结果（误差平方和 SSE）：")
    print(f.summary())
    
    # 对 Beta 单独拟合
    f_beta = Fitter(scaled_data, distributions=['beta'])
    f_beta.fit()
    print("\nBeta 分布拟合结果（基于缩放至0-1的数据）：")
    beta_summary = f_beta.summary()
    print(beta_summary)
    
    # 合并所有结果，找出全局最优
    all_results = {}
    for dist, params in f.fitted_param.items():
        all_results[dist] = f.summary().loc[dist, 'sumsquare_error']
    if f_beta.fitted_param:
        all_results['beta'] = f_beta.summary().loc['beta', 'sumsquare_error']
    
    best_dist = min(all_results, key=all_results.get)
    print(f"\n>>> 最佳拟合分布：{best_dist}  误差：{all_results[best_dist]:.2f}")
    
    # 输出最佳分布的参数
    if best_dist == 'beta':
        print(f"缩放区间 [0,1] 上的 Beta 参数：{f_beta.fitted_param['beta']}")
        a, b, loc, scale = f_beta.fitted_param['beta']
        # 将参数转换回原始分数范围
        print(f"实际分数范围 [{data.min():.1f}, {data.max():.1f}]")
        print("对应 Beta 分布：分数 = loc + scale * X，其中 X ~ Beta(a, b)")
        print(f"loc (最小值) = {loc}, scale (范围) = {scale}")
    else:
        params = f.fitted_param[best_dist]
        print(f"分布参数（顺序对应 scipy.stats.{best_dist}.fit 返回）: {params}")

# ====================== 主程序 ======================
xls = pd.ExcelFile(FILE_PATH)
sheet_names = xls.sheet_names
print(f"检测到 {len(sheet_names)} 个工作簿：{sheet_names}")

for sheet in sheet_names:
    try:
        data_array = load_sheet_to_scores(FILE_PATH, sheet, FULL_SCORE)
        fit_distributions(data_array, label=sheet)
    except Exception as e:
        print(f"处理 {sheet} 时出错：{e}")