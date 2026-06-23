import pandas as pd
import numpy as np
from fitter import Fitter
import warnings
warnings.filterwarnings('ignore')

# ================== 你需要修改的参数 ==================
FILE_PATH = "DATA.xlsx"   # 改成你的一分一段表文件路径
FULL_SCORE = 750               # 高考满分，根据实际省份修改
RESULT_PARAM_PATH = 'ResultParam.csv' # 输出参数的CSV文件路径
FIT_TYPE = 'johnsonsu'  # 如果强制使用同一分布类型，请在这里指定（如 'skewnorm', 'norm', 'johnsonsu'）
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

def fit_distributions(data, label, given_fit_type=None):
    """
    使用 fitter 拟合偏态分布，输出最佳结果及参数。
    已移除有界 Beta，专注于 skewnorm、norm、johnsonsu。
    """
    print(f"\n{'='*50}")
    print(f"正在分析：{label}  样本量：{len(data)}")
    
    if not given_fit_type:  # 如果没有指定分布类型，则尝试所有支持的分布
        distributions = ['skewnorm', 'norm', 'johnsonsu']   
    else:
        distributions = [given_fit_type]
        
    f = Fitter(data, distributions=distributions)
    f.fit()
    
    summary_df = f.summary()
    print("\n各分布拟合误差（sumsquare_error）：")
    print(summary_df[['sumsquare_error', 'ks_statistic']])
    
    best_dist = summary_df['sumsquare_error'].idxmin()
    best_error = summary_df.loc[best_dist, 'sumsquare_error']
    best_ks = summary_df.loc[best_dist, 'ks_statistic']
    
    print(f"\n>>> 最佳拟合分布：{best_dist}")
    print(f"    误差平方和：{best_error:.8f}   KS统计量：{best_ks:.4f}")
    
    # 获取参数并转为普通 float
    params = [float(p) for p in f.fitted_param[best_dist]]
    
    if best_dist == 'skewnorm':
        a, loc, scale = params
        b = float(0)  # 默认值，实际应用中可能需要根据具体情况调整
        print("    参数列表：")
        print(f"      a (shape / 偏度) = {a:.4f}")
        print(f"      loc (location / 位置) = {loc:.2f}")
        print(f"      scale (scale / 尺度) = {scale:.2f}")
        print(f"    （a < 0 表示负偏态，即高分段集中）")
        
    elif best_dist == 'johnsonsu':
        a, b, loc, scale = params
        print("    参数列表：")
        print(f"      a (shape parameter a) = {a:.4f}")
        print(f"      b (shape parameter b) = {b:.4f}")
        print(f"      loc (location / 位置) = {loc:.2f}")
        print(f"      scale (scale / 尺度) = {scale:.2f}")
        
    elif best_dist == 'norm':
        loc, scale = params
        a = float(0)  # 正态分布没有偏度参数
        b = float(0)  # 正态分布没有第二个形状参数
        print("    参数列表：")
        print(f"      mu (mean / 均值) = {loc:.2f}")
        print(f"      sigma (std / 标准差) = {scale:.2f}")
        
    return {
        'distribution': best_dist,
        'a': a,
        'b': b,
        'loc': loc,
        'scale': scale,
    } # 返回参数字典，方便后续保存
    
def save_results_to_csv(results, file_path, line_index, year):
    """将拟合结果保存到CSV文件"""
    results['year'] = str(year)  
    results_csv = pd.read_csv(file_path, index_col='index')
    results_csv['year'] = results_csv['year'].astype(str)
    results_csv.loc[line_index] = results
    results_csv.to_csv(file_path, index=True)
    
# ====================== 主程序 ======================
xls = pd.ExcelFile(FILE_PATH)
sheet_names = xls.sheet_names
print(f"检测到 {len(sheet_names)} 个工作簿：{sheet_names}")

for sheet in sheet_names:
    try:
        data_array = load_sheet_to_scores(FILE_PATH, sheet, FULL_SCORE)

        save_results_to_csv(
            fit_distributions(data_array, label=sheet, given_fit_type=FIT_TYPE), 
            file_path=RESULT_PARAM_PATH, 
            line_index=sheet_names.index(sheet), 
            year=str(sheet)
                            )
        
    except Exception as e:
        print(f"处理 {sheet} 时出错：{e}")