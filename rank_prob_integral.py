import argparse
import pandas as pd
import numpy as np
import scipy.stats as stats
import sys

def main():
    parser = argparse.ArgumentParser(
        description='根据 CSV 中的分布参数，计算在给定区间上的概率（定积分）或同时给出预估人数'
    )
    parser.add_argument('csv_file', default='Prediction.csv', help='输入的 CSV 文件路径')
    parser.add_argument('total_population', type=int, default=0, help='总参考人数')
    parser.add_argument('--lower', type=float, default=-np.inf,
                        help='积分下限，默认 -∞')
    parser.add_argument('--upper', type=float, default=np.inf,
                        help='积分上限，默认 +∞')
    parser.add_argument('--output', '-o', default=None,
                        help='输出 CSV 文件路径，不指定则直接打印结果')
    args = parser.parse_args()

    # 读取 CSV
    df = pd.read_csv(args.csv_file)

    # 必要列检查
    required = {'distribution', 'loc', 'scale'}
    if not required.issubset(df.columns):
        print(f'CSV 文件必须包含列：{required}')
        sys.exit(1)

    probabilities = []
    range_population = []

    for idx, row in df.iterrows():
        dist_name = row['distribution'].strip()
        # 获取 scipy.stats 中对应的分布类
        if not hasattr(stats, dist_name):
            raise ValueError(f"scipy.stats 中没有名为 '{dist_name}' 的分布")

        dist_class = getattr(stats, dist_name)

        # 提取形状参数（处理可能缺失的 a, b 列）
        shapes = []
        for param in ['a', 'b']:
            if param in df.columns:
                val = row[param]
                if not pd.isna(val):
                    shapes.append(val)
                # 如果列为 NaN，说明该分布不需要这个形状参数，直接跳过
            else:
                # 列不存在也不再添加
                pass

        loc = row['loc']
        scale = row['scale']

        if pd.isna(loc) or pd.isna(scale):
            raise ValueError(f"第 {idx} 行：loc 或 scale 为 NaN")

        # 构造冻结分布
        frozen_dist = dist_class(*shapes, loc=loc, scale=scale)

        # 计算区间概率和人数（CDF 差值即定积分）
        prob = frozen_dist.cdf(args.upper) - frozen_dist.cdf(args.lower)
        probabilities.append(prob)
        range_population.append(int(prob * args.total_population))

    # 新增概率列
    df['probability'] = probabilities
    
    if args.total_population > 0:   # 仅当总人数大于 0 时才计算人数
        df['range_population'] = range_population

    # 输出结果
    if args.output:
        df.to_csv(args.output, index=False)
        print(f'结果已保存至：{args.output}')
    else:
        # 打印到控制台，不显示行索引
        print(df.to_string(index=False))

if __name__ == "__main__":
    main()