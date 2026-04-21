#!/usr/bin/env python3
"""在线分类命令行工具 - 边跑边学的在线学习分类器

使用 River 库实现流式在线学习，支持从 CSV 流式读取，每来一条数据都走一遍完整流程：
1. 先 predict_one 做预测
2. 打印预测结果
3. 调用 learn_one 更新模型
4. 维护评估指标

支持的模型：
- logistic: Logistic Regression
- naive_bayes: Gaussian Naive Bayes

示例用法:
    python online_classifier.py --input data.csv --model logistic --target label --print-every 10
"""

import argparse
import csv
import sys

from river import linear_model
from river import metrics
from river import naive_bayes


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='在线分类命令行工具 - 边跑边学的在线学习分类器'
    )
    
    parser.add_argument(
        '--input',
        required=True,
        help='CSV 数据文件路径（必须包含 label 列)'
    )
    
    parser.add_argument(
        '--model',
        required=True,
        choices=['logistic', 'naive_bayes'],
        help='选择在线学习模型: logistic (Logistic Regression) 或 naive_bayes (Gaussian Naive Bayes)'
    )
    
    parser.add_argument(
        '--target',
        required=True,
        help='目标列名（label 列名）'
    )
    
    parser.add_argument(
        '--print-every',
        type=int,
        default=1,
        help='每多少步打印一次结果（默认值: 1）'
    )
    
    return parser.parse_args()


def create_model(model_type):
    """根据模型类型创建对应的模型"""
    if model_type == 'logistic':
        return linear_model.LogisticRegression()
    elif model_type == 'naive_bayes':
        return naive_bayes.GaussianNB()
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")


def convert_label(y):
    """
    转换标签为适当的类型，确保与模型预测结果匹配
    
    参数:
        y: 原始标签值
    
    返回:
        转换后的标签值
    """
    # 尝试转换为数值
    try:
        y_num = float(y)
        # 如果是整数，转换为int
        if y_num.is_integer():
            y_num = int(y_num)
            # 对于0/1标签，转换为布尔值以便与Logistic Regression匹配
            if y_num == 0:
                return False
            elif y_num == 1:
                return True
        return y_num
    except ValueError:
        # 如果转换失败，返回原始字符串
        return y


def stream_csv(file_path, target_col):
    """
    流式读取 CSV 文件，每次返回一行数据（不一次性读入内存
    
    参数:
        file_path: CSV 文件路径
        target_col: 目标列名
    
    生成:
        每次返回 (x, y) 元组，其中 x 是特征字典，y 是标签
    """
    with open(file_path, 'r', newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        
        # 检查目标列是否存在
        if target_col not in reader.fieldnames:
            raise ValueError(f"目标列 '{target_col}' 不存在于 CSV 文件中")
        
        for row in reader:
            # 分离特征和标签
            y = row.pop(target_col)
            
            # 转换标签类型
            y = convert_label(y)
            
            # 尝试转换数值特征
            x = {}
            for key, value in row.items():
                try:
                    # 尝试转换为数值
                    x[key] = float(value)
                except ValueError:
                    # 如果转换失败，保留原始字符串
                    x[key] = value
            
            yield x, y


def main():
    """主函数"""
    # 解析命令行参数
    args = parse_args()
    
    # 创建模型
    model = create_model(args.model)
    
    # 初始化评估指标
    accuracy = metrics.Accuracy()
    
    # 步骤计数器
    step = 0
    
    print(f"开始在线分类学习...")
    print(f"模型: {args.model}")
    print(f"数据文件: {args.input}")
    print(f"目标列: {args.target}")
    print(f"每 {args.print_every} 步打印一次")
    print("-" * 60)
    
    try:
        # 流式读取数据并进行在线学习
        for x, y in stream_csv(args.input, args.target):
            step += 1
            
            # 1. 先 predict_one 做预测
            try:
                y_pred = model.predict_one(x)
            except Exception as e:
                y_pred = None
            
            # 2. 打印预测结果（如果需要）
            if step % args.print_every == 0:
                print(f"步骤 {step}:")
                print(f"  特征: {x}")
                print(f"  真实标签: {y}")
                print(f"  预测标签: {y_pred}")
                
                # 3. 更新评估指标（如果有预测结果）
                if y_pred is not None:
                    accuracy.update(y, y_pred)
                    print(f"  当前准确率: {accuracy}")
                print("-" * 60)
            else:
                # 即使不打印，也需要更新评估指标
                if y_pred is not None:
                    accuracy.update(y, y_pred)
            
            # 4. 调用 learn_one 更新模型
            model.learn_one(x, y)
            
    except KeyboardInterrupt:
        print("\n用户中断，停止学习")
    except Exception as e:
        print(f"处理数据时发生错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # 打印最终结果
    print("=" * 60)
    print("学习完成！")
    print(f"总步骤数: {step}")
    print(f"最终准确率: {accuracy}")
    print("=" * 60)


if __name__ == "__main__":
    main()