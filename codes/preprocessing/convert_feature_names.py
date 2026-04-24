#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
转换特征名称脚本
将selected_features.txt中的特征名转换为带业务含义的格式
"""
import os
import sys
import re

# 添加项目根目录到路径
_CODES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _CODES_DIR)
sys.path.insert(0, os.path.join(_CODES_DIR, 'tools'))  # 导入 feature_name_mapping
from config import PROJECT_ROOT

from feature_name_mapping import map_feature_to_business_name, create_feature_mapping_table

def convert_selected_features_file(input_file, output_file=None):
    """
    转换特征选择结果文件，添加业务含义
    
    Args:
        input_file: 输入文件路径（selected_features.txt）
        output_file: 输出文件路径（可选，默认覆盖原文件）
    """
    if not os.path.exists(input_file):
        print(f"❌ 文件不存在: {input_file}")
        return
    
    if output_file is None:
        output_file = input_file
    
    print(f"📖 读取文件: {input_file}")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # 解析文件
    output_lines = []
    feature_list = []
    in_feature_list = False
    
    for line in lines:
        # 检查是否是特征列表行
        match = re.match(r'^(\d+)\.\s+(.+)$', line.strip())
        if match:
            in_feature_list = True
            feat_num = match.group(1)
            feat_name = match.group(2).strip()
            feature_list.append(feat_name)
            
            # 转换特征名
            business_name = map_feature_to_business_name(feat_name)
            output_lines.append(f"{feat_num}. {feat_name:50s} -> {business_name}\n")
        else:
            if in_feature_list and line.strip() == '':
                # 特征列表结束
                in_feature_list = False
            output_lines.append(line)
    
    # 写入新文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.writelines(output_lines)
    
    print(f"✅ 转换完成，已保存到: {output_file}")
    
    # 同时生成CSV映射表
    if len(feature_list) > 0:
        csv_file = output_file.replace('.txt', '_mapping.csv')
        try:
            create_feature_mapping_table(feature_list, csv_file)
            print(f"✅ 特征映射表已保存: {csv_file}")
        except Exception as e:
            print(f"⚠️  保存CSV映射表失败: {e}")


if __name__ == '__main__':
    input_file = os.path.join(PROJECT_ROOT, 'docs&figs', 'selected_features.txt')
    convert_selected_features_file(input_file)

