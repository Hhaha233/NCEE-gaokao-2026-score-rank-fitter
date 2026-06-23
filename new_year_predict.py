import pandas as pd
import numpy as np
import function_draw as f_draw
from scipy.stats import johnsonsu
from scipy.optimize import minimize

# ==================== 全局配置（用户修改此处） ====================
HISTORY_PARAMS_FILE_PATH = "ResultParam.csv"   # 输入CSV文件路径
PREDICTION_PARAMS_FILE_PATH = "Prediction.csv"  # 输出预测参数的CSV文件路径
D_NEW = 1.07                         # 新年度的预期难度指数
ALPHA = 0.7                          # 时间衰减因子 (0<α≤1)，值越小越倾向近期
SLOPE = None                         # 难度每变化1单位，均值的变化量。None则用历史回归
FULL_SCORE = 750                     # 试卷满分，仅当SLOPE=None且无法回归时参考
DISTRIBUTION_TYPE = 'johnsonsu'      # 强制统一使用的分布族
# ================================================================

def extract_year(year_str):
    """从类似 '分数-排名2025' 的字符串中提取年份数字"""
    import re
    match = re.search(r'(\d{4})', str(year_str))
    if match:
        return int(match.group(1))
    else:
        raise ValueError(f"无法从 '{year_str}' 中提取年份")

def time_decay_weights(years, alpha):
    """生成时间衰减权重，最近一年权重最大"""
    years = np.array(years)
    t_max = years.max()
    dist = t_max - years
    raw = alpha ** dist
    return raw / raw.sum()

def johnsonsu_moments(a, b, loc, scale):
    """返回johnsonsu分布的前四阶矩: 均值, 标准差, 偏度, 超额峰度"""
    mean, var, skew, kurt = johnsonsu.stats(a, b, loc=loc, scale=scale, moments='mvsk')
    return mean, np.sqrt(var), skew, kurt  # 超额峰度

def moments_to_johnsonsu_params(target_mean, target_std, target_skew, target_kurt, init_guess):
    """
    数值优化: 寻找johnsonsu参数(a,b,loc,scale)使理论矩接近目标矩。
    target_kurt 为超额峰度 (excess kurtosis)。
    """
    def loss(params):
        a, b, loc, scale = params
        if a <= 0 or b <= 0 or scale <= 0:
            return 1e10
        try:
            m, v, s, k = johnsonsu.stats(a, b, loc=loc, scale=scale, moments='mvsk')
            std = np.sqrt(v)
            # 损失: 各阶矩的相对误差平方和，可根据需要调整权重
            err_mean = ((m - target_mean) / max(abs(target_mean), 1)) ** 2
            err_std = ((std - target_std) / max(target_std, 1e-6)) ** 2
            err_skew = (s - target_skew) ** 2
            err_kurt = (k - target_kurt) ** 2
            return err_mean + err_std + err_skew + err_kurt
        except Exception:
            return 1e10

    bounds = [(0.1, 30), (0.1, 30), (None, None), (1e-3, None)]
    # 初始猜测可以使用最近一年的参数，这里由外部传入
    res = minimize(loss, init_guess, bounds=bounds, method='L-BFGS-B',
                   options={'maxiter': 5000, 'ftol': 1e-12})
    if not res.success:
        print(f"警告: 参数优化未完全收敛: {res.message}")
    return res.x

def predict_distribution(csv_file, D_new, alpha, slope=None, full_score=750,
                         distribution='johnsonsu'):
    """
    主预测函数
    ----------
    csv_file : str, 输入CSV路径
    D_new : float, 新年度难度指数
    alpha : float, 时间衰减因子
    slope : float or None, 难度-均值线性斜率。None则用历史数据回归
    full_score : int, 试卷满分
    distribution : str, 使用的分布族名称，目前仅支持 'johnsonsu'
    -------
    returns : dict, 包含预测的分布参数、预测矩、难度调整信息等
    """
    if distribution != 'johnsonsu':
        raise NotImplementedError("目前仅支持 johnsonsu 分布")

    # 1. 读取数据
    df = pd.read_csv(csv_file)
    required_cols = {'a', 'b', 'loc', 'scale', 'year', 'difficulty'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"CSV必须包含列: {required_cols}")

    # 2. 提取年份并排序
    df['year_num'] = df['year'].apply(extract_year)
    df = df.sort_values('year_num').reset_index(drop=True)
    years = df['year_num'].values

    # 3. 计算各分布的矩
    moments = []
    for _, row in df.iterrows():
        mean, std, skew, kurt = johnsonsu_moments(row['a'], row['b'],
                                                  row['loc'], row['scale'])
        moments.append((mean, std, skew, kurt))
    df['mean'], df['std'], df['skew'], df['kurt'] = zip(*moments)

    # 4. 确定难度-均值斜率 β1
    if slope is None:
        if len(df) < 2:
            raise ValueError("数据点不足2个，无法回归斜率，请手动指定 SLOPE")
        # 线性回归： mean = intercept + slope * difficulty
        coeffs = np.polyfit(df['difficulty'], df['mean'], 1)
        beta1 = coeffs[0]
        print(f"回归得到的难度斜率 β1 = {beta1:.2f} (每单位难度变化对应的均值变化)")
    else:
        beta1 = slope

    # 5. 基准难度 D0 (历史难度均值)
    D0 = df['difficulty'].mean()
    print(f"基准难度 D0 = {D0:.4f}")

    # 6. 将历年均值调整到基准难度
    df['mean_adj'] = df['mean'] - beta1 * (df['difficulty'] - D0)

    # 7. 时间衰减权重
    weights = time_decay_weights(years, alpha)
    print("年份权重:", dict(zip(years, np.round(weights, 4))))

    # 8. 加权融合调整后的均值，以及标准差、偏度、峰度
    mean_adj_base = np.average(df['mean_adj'], weights=weights)
    # 预测年的均值：从基准难度调整到新难度
    mean_new = mean_adj_base + beta1 * (D_new - D0)

    std_new = np.average(df['std'], weights=weights)
    skew_new = np.average(df['skew'], weights=weights)
    kurt_new = np.average(df['kurt'], weights=weights)

    print("\n--- 预测矩 ---")
    print(f"均值 = {mean_new:.2f}, 标准差 = {std_new:.2f}, 偏度 = {skew_new:.4f}, 超额峰度 = {kurt_new:.4f}")

    # 9. 反求分布参数 (使用最近一年的参数作为初始猜测)
    last_row = df.iloc[-1]
    init_guess = [last_row['a'], last_row['b'], last_row['loc'], last_row['scale']]
    a_pred, b_pred, loc_pred, scale_pred = moments_to_johnsonsu_params(
        mean_new, std_new, skew_new, kurt_new, init_guess
    )

    # 10. 结果汇总
    result = {
        'distribution': distribution,
        'a': a_pred,
        'b': b_pred,
        'loc': loc_pred,
        'scale': scale_pred,
        'predicted_mean': mean_new,
        'predicted_std': std_new,
        'predicted_skewness': skew_new,
        'predicted_excess_kurtosis': kurt_new,
        'D_new': D_new,
        'D0': D0,
        'beta1': beta1
    }

    print("\n--- 预测分布参数 ---")
    print(f"a = {a_pred:.6f}, b = {b_pred:.6f}, loc = {loc_pred:.6f}, scale = {scale_pred:.6f}")
    return result

def save_results_to_csv(raw_results, file_path, line_index,col_index, year):
    """将结果保存到CSV文件"""
    raw_results['year'] = str(year) 
    output_results = {
        'distribution': raw_results['distribution'],
        'a': raw_results['a'],
        'b': raw_results['b'],
        'loc': raw_results['loc'],
        'scale': raw_results['scale'],
        'year': raw_results['year']
    } 
    results_csv = pd.read_csv(file_path, index_col=col_index)
    results_csv['year'] = results_csv['year'].astype(str)
    results_csv.loc[line_index] = output_results
    results_csv.to_csv(file_path, index=True)

# ==================== 使用示例 ====================
if __name__ == "__main__":
    # 运行前请确保 CSV_FILE 路径正确，并设置 D_NEW, ALPHA 等全局变量
    result = predict_distribution(
        csv_file=HISTORY_PARAMS_FILE_PATH,
        D_new=D_NEW,
        alpha=ALPHA,
        slope=SLOPE,
        full_score=FULL_SCORE,
        distribution=DISTRIBUTION_TYPE
    )
    
    # 保存预测结果到 CSV
    save_results_to_csv(
        raw_results=result,
        file_path=PREDICTION_PARAMS_FILE_PATH,
        line_index=0,  # 可以根据需要修改行索引
        col_index='index',
        year='2026年预测'
    )
    
    f_draw.draw(PREDICTION_PARAMS_FILE_PATH)  # 绘制预测分布曲线