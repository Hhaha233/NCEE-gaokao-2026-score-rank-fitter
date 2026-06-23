import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import pandas as pd

def draw(param_csv_path):

    # ============================================================
    # 0. 读取 CSV 文件（请将路径改为你自己的文件）
    # ============================================================
    PARAM_PATH = param_csv_path          # 修改为实际文件路径
    params_csv = pd.read_csv(PARAM_PATH)

    # 查看读取的数据结构（可选）
    print("读取的数据：")
    print(params_csv.head())

    # ============================================================
    # 1. 中文字体配置（新增，解决 Glyph missing 警告）
    # ============================================================
    plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'Arial Unicode MS']  # 支持中文的字体列表
    plt.rcParams['axes.unicode_minus'] = False   # 正常显示负号

    # ============================================================
    # 2. 参数映射：每个分布需要哪些参数
    # ============================================================
    DIST_PARAMS_MAP = {
        'norm': ['loc', 'scale'],
        'skewnorm': ['a', 'loc', 'scale'],
        'johnsonsu': ['a', 'b', 'loc', 'scale']
        # 如需添加其他分布，在这里补充对应的参数名列表
    }

    DIST_CLASS_MAP = {
        'norm': stats.norm,
        'skewnorm': stats.skewnorm,
        'johnsonsu': stats.johnsonsu
    }

    # ============================================================
    # 3. 遍历 DataFrame，生成冻结分布对象
    # ============================================================
    frozen_dists = []
    param_labels = []          # 用于图例的参数文本

    for _, row in params_csv.iterrows():
        dist_name = row['distribution']
        
        # 跳过未知分布
        if dist_name not in DIST_PARAMS_MAP or dist_name not in DIST_CLASS_MAP:
            print(f"警告：未知分布 '{dist_name}'，已跳过")
            continue
        
        # 根据映射提取所需参数（从字符串转换为浮点数）
        needed_params = DIST_PARAMS_MAP[dist_name]
        params = {p: float(row[p]) for p in needed_params}
        
        # 实例化分布
        dist_class = DIST_CLASS_MAP[dist_name]
        frozen = dist_class(**params)
        frozen_dists.append((dist_name, frozen))
        
        # 构建图例字符串（只显示实际使用的参数）
        year_info = row.get('year', '')  # 或者直接 row['year']，因为不需要兼容旧格式，但为了安全可以用get，不过既然不兼容旧格式，直接 row['year'] 也可。根据要求“不需考虑向旧格式的兼容性”，就直接用 row['year']。
        param_str = ', '.join(f'{k}={v:.3g}' for k, v in params.items())
        label = f"{dist_name} [{year_info}] ({param_str})"
        param_labels.append(label)

    # ============================================================
    # 4. 确定绘图 X 范围：第一象限 x ≥ 0，上限取各分布 99.9% 分位数
    # ============================================================
    x_min = 0.0
    x_max_candidates = []
    for name, dist in frozen_dists:
        try:
            upper = dist.ppf(0.999)
            if np.isfinite(upper) and upper > x_min:
                x_max_candidates.append(upper)
        except Exception:
            pass

    x_max = max(x_max_candidates) if x_max_candidates else 5.0
    x_max = max(x_max, x_min + 0.5)   # 保证最小宽度

    x = np.linspace(x_min, x_max, 500)

    # ============================================================
    # 5. 绘图
    # ============================================================
    plt.figure(figsize=(10, 6))
    colors = plt.cm.tab10.colors          # 使用 Tableau 10 调色板

    for idx, (name, dist) in enumerate(frozen_dists):
        y = dist.pdf(x)
        color = colors[idx % len(colors)]
        plt.plot(x, y, color=color, linewidth=2, label=param_labels[idx])

    plt.title('Rank-Score Fitted Distributions from CSV')
    plt.xlabel('Score')
    plt.ylabel('Proportion Density')
    plt.xlim(left=0)
    plt.ylim(bottom=0)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()
    
if __name__ == "__main__":
    # 示例调用
    draw("ResultParam.csv")  # 请确保 CSV 文件路径正确