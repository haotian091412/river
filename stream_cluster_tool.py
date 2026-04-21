#!/usr/bin/env python3
"""流式聚类命令行工具 - 数据一条一条进来自动分群"""

import argparse
import csv
import sys
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir in sys.path:
    sys.path.remove(script_dir)
if '' in sys.path:
    sys.path.remove('')
if '.' in sys.path:
    sys.path.remove('.')

from river import cluster


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="流式聚类命令行工具 - 数据一条一条进来自动分群",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用 KMeans 聚类
  python stream_cluster_tool.py --input data.csv --model kmeans --features "x,y,z"

  # 使用 DenStream 聚类
  python stream_cluster_tool.py --input data.csv --model denstream --features "feature1,feature2"
        """,
    )

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="输入 CSV 文件路径（支持 stdin 用 '-' 表示）",
    )

    parser.add_argument(
        "--model",
        type=str,
        choices=["kmeans", "denstream"],
        default="kmeans",
        help="聚类模型选择：kmeans 或 denstream (默认: kmeans)",
    )

    parser.add_argument(
        "--features",
        type=str,
        required=True,
        help="指定用于聚类的特征列名，用逗号分隔（如: 'x,y,z'）",
    )

    parser.add_argument(
        "--n-clusters",
        type=int,
        default=5,
        help="KMeans 的聚类数量（仅对 kmeans 有效，默认: 5）",
    )

    parser.add_argument(
        "--halflife",
        type=float,
        default=0.5,
        help="KMeans 的 halflife 参数（仅对 kmeans 有效，默认: 0.5）",
    )

    parser.add_argument(
        "--decaying-factor",
        type=float,
        default=0.25,
        help="DenStream 的 decaying_factor 参数（仅对 denstream 有效，默认: 0.25）",
    )

    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.02,
        help="DenStream 的 epsilon 参数（仅对 denstream 有效，默认: 0.02）",
    )

    parser.add_argument(
        "--n-samples-init",
        type=int,
        default=1000,
        help="DenStream 的初始化样本数（仅对 denstream 有效，默认: 1000）",
    )

    return parser.parse_args()


def create_model(args):
    """根据参数创建聚类模型"""
    if args.model == "kmeans":
        return cluster.KMeans(
            n_clusters=args.n_clusters,
            halflife=args.halflife,
            seed=42,
        )
    elif args.model == "denstream":
        return cluster.DenStream(
            decaying_factor=args.decaying_factor,
            epsilon=args.epsilon,
            n_samples_init=args.n_samples_init,
        )
    else:
        raise ValueError(f"不支持的模型类型: {args.model}")


def stream_csv(file_path, feature_columns):
    """
    流式读取 CSV 文件，逐行返回特征数据
    不会一次性加载全部数据到内存
    """
    if file_path == "-":
        f = sys.stdin
    else:
        f = open(file_path, "r", newline="", encoding="utf-8")

    try:
        reader = csv.DictReader(f)

        for col in feature_columns:
            if col not in reader.fieldnames:
                raise ValueError(f"特征列 '{col}' 不存在于 CSV 文件中，可用列: {reader.fieldnames}")

        for row in reader:
            features = {}
            for i, col in enumerate(feature_columns):
                try:
                    value = float(row[col])
                except ValueError:
                    raise ValueError(f"特征列 '{col}' 的值 '{row[col]}' 不是有效的数值")
                features[i] = value
            yield features
    finally:
        if file_path != "-":
            f.close()


def main():
    """主函数"""
    args = parse_args()

    feature_columns = [col.strip() for col in args.features.split(",") if col.strip()]
    if not feature_columns:
        print("错误: 未指定有效的特征列", file=sys.stderr)
        sys.exit(1)

    model = create_model(args)

    print(f"模型: {args.model}", file=sys.stderr)
    print(f"特征列: {', '.join(feature_columns)}", file=sys.stderr)
    print("开始流式聚类处理...", file=sys.stderr)
    print("-" * 40, file=sys.stderr)

    sample_count = 0

    try:
        for features in stream_csv(args.input, feature_columns):
            sample_count += 1

            cluster_label = model.predict_one(features)
            print(cluster_label)

            model.learn_one(features)

    except KeyboardInterrupt:
        print(f"\n处理中断，已处理 {sample_count} 个样本", file=sys.stderr)
        sys.exit(0)
    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(1)

    print("-" * 40, file=sys.stderr)
    print(f"处理完成，共处理 {sample_count} 个样本", file=sys.stderr)


if __name__ == "__main__":
    main()
