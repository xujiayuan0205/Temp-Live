#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
特征名称映射工具
将特征选择脚本生成的特征名（如user_profile_dim0_mean）映射到实际业务含义
"""
import re

# ==================== 特征维度映射 ====================

# 用户画像（21维）
USER_PROFILE_MAPPING = {
    0: '年龄_18_24_占比',
    1: '年龄_25_30_占比',
    2: '年龄_31_35_占比',
    3: '年龄_36_40_占比',
    4: '年龄_41_45_占比',
    5: '年龄_46_50_占比',
    6: '年龄_50+_占比',
    7: '性别_男性_占比',
    8: '性别_女性_占比',
    9: '消费能力_0_1999_占比',
    10: '消费能力_2000_3999_占比',
    11: '消费能力_4000_6999_占比',
    12: '消费能力_7000_8999_占比',
    13: '消费能力_9000+_占比',
    14: '人群标签_town_youth_占比',
    15: '人群标签_Z_占比',
    16: '人群标签_exquisite_mother_占比',
    17: '人群标签_new_white_占比',
    18: '人群标签_deep_middle_占比',
    19: '人群标签_city_blue_占比',
    20: '人群标签_city_old_占比',
}

# 选品及特征（20维）
PRODUCT_SELECTION_MAPPING = {
    0: 'Top1商品_ID编码',
    1: 'Top2商品_ID编码',
    2: 'Top3商品_ID编码',
    3: 'Top4商品_ID编码',
    4: 'Top5商品_ID编码',
    5: 'Top1商品_支付用户数占比',
    6: 'Top2商品_支付用户数占比',
    7: 'Top3商品_支付用户数占比',
    8: 'Top4商品_支付用户数占比',
    9: 'Top5商品_支付用户数占比',
    10: 'Top1商品_观看用户数占比',
    11: 'Top2商品_观看用户数占比',
    12: 'Top3商品_观看用户数占比',
    13: 'Top4商品_观看用户数占比',
    14: 'Top5商品_观看用户数占比',
    15: 'Top1商品_GPM',
    16: 'Top2商品_GPM',
    17: 'Top3商品_GPM',
    18: 'Top4商品_GPM',
    19: 'Top5商品_GPM',
}

# 直播间时序数据（25维）
LIVESTREAM_DATA_MAPPING = {
    0: 'log(GMV)',
    1: 'delta_GMV',
    2: 'GMV_rate',
    3: 'ARPU',
    4: 'GMV_acceleration',
    5: 'watch_user_cnt',
    6: 'stay_user_cnt',
    7: 'new_fans_cnt_single',
    8: 'like_cnt',
    9: 'comment_cnt',
    10: 'share_cnt',
    11: 'click_deal_rate',
    12: 'deal_fans_rate',
    13: 'watch_pay_ucnt_ratio',
    14: 'product_show_click_ucnt_ratio',
    15: 'nature_scoure',
    16: 'pay_scoure',
    17: 'qianchuan_scoure',
    18: 'video_scoure',
    19: 'focus_scoure',
    20: 'heat',
    21: 'stay_time_length_avg',
    22: 'new_fans_group_cnt',
    23: 'living_ranking',
    24: 'live_second',
}

# Event数据（12维）
EVENT_DATA_MAPPING = {
    0: 'has_luckybag',
    1: 'luckybag_type',
    2: 'luckybag_progress',
    3: 'participant_rate',
    4: 'luckybag_intensity',
    5: 'prize_value',
    6: 'targeting',
    7: 'frequency',
    8: 'event_overlap',
    9: 'conversion_lift',
    10: 'post_retention',
    11: 'failure_risk',
}

# 口播文本（5维）
SPOKEN_TEXT_MAPPING = {
    0: '核心指令',
    1: '产品相关',
    2: '价格福利',
    3: '信任保障',
    4: '互动衔接',
}

# 商品特征（20维）- 简化描述
PRODUCT_FEAT_MAPPING = {
    0: '商品ID编码',
    1: 'log(商品价格)',
    2: '商品GPM',
    3: '商品点击率',
    4: '商品支付占比',
    5: '商品观看占比',
    6: '商品库存',
    7: '商品讲解次数',
    8: '商品退款率',
    9: '商品特征_9',
    10: '商品特征_10',
    11: '商品特征_11',
    12: '商品特征_12',
    13: '商品特征_13',
    14: '商品特征_14',
    15: '商品特征_15',
    16: '商品特征_16',
    17: '商品特征_17',
    18: '商品特征_18',
    19: '商品特征_19',
}

# 全局特征（20维）- 简化描述
GLOBAL_FEAT_MAPPING = {
    0: '主播编码_1',
    1: '主播编码_2',
    2: '主播编码_3',
    3: '主播编码_4',
    4: '主播编码_5',
    5: '主播编码_6',
    6: '是否周末',
    7: '是否节假日',
    8: '开播时段_早场',
    9: '开播时段_午场',
    10: '开播时段_晚场',
    11: '开播时段_夜场',
    12: '是否黄金时段',
    13: '月份',
    14: '日期',
    15: '星期',
    16: '场次编号',
    17: '场次时长',
    18: '年份',
    19: '全局特征_19',
}


# ==================== 映射函数 ====================

def get_feature_mapping():
    """
    获取所有特征映射字典
    
    Returns:
        dict: {特征组名: {dim索引: 业务含义}}
    """
    return {
        'user_profile': USER_PROFILE_MAPPING,
        'product_selection': PRODUCT_SELECTION_MAPPING,
        'livestream_data': LIVESTREAM_DATA_MAPPING,
        'event_data': EVENT_DATA_MAPPING,
        'spoken_text': SPOKEN_TEXT_MAPPING,
        'product_feat': PRODUCT_FEAT_MAPPING,
        'global_feat': GLOBAL_FEAT_MAPPING,
    }


def parse_feature_name(feature_name):
    """
    解析特征名称，提取特征组、维度索引和统计类型
    
    Args:
        feature_name: 特征名称，如 'user_profile_dim0_mean' 或 'user_profile_feat_0'
    
    Returns:
        tuple: (特征组名, 维度索引, 统计类型, 是否为展平特征) 或 None
    """
    # 匹配模式：{group}_dim{dim}_{stat} 或 {group}_feat_{dim}
    pattern1 = r'^(\w+)_dim(\d+)_(\w+)$'
    pattern2 = r'^(\w+)_feat_(\d+)$'
    
    match1 = re.match(pattern1, feature_name)
    if match1:
        group, dim, stat = match1.groups()
        return group, int(dim), stat, False
    
    match2 = re.match(pattern2, feature_name)
    if match2:
        group, feat_idx = match2.groups()
        return group, int(feat_idx), 'value', True
    
    return None


def map_feature_to_business_name(feature_name):
    """
    将特征名称映射到业务含义
    
    Args:
        feature_name: 特征名称，如 'user_profile_dim0_mean' 或 'user_profile_feat_0'
    
    Returns:
        str: 业务含义名称，如 '年龄_18_24_占比_均值' 或 'user_profile_feat_0（展平特征）'
    """
    parsed = parse_feature_name(feature_name)
    if parsed is None:
        return feature_name  # 无法解析，返回原名
    
    group, dim_or_idx, stat, is_flattened = parsed
    
    # 获取映射字典
    mappings = get_feature_mapping()
    
    # 统计类型中文映射
    stat_map = {
        'mean': '均值',
        'max': '最大值',
        'min': '最小值',
        'last': '当前值',
        'std': '标准差',
        'trend': '趋势',
        'value': '值',
    }
    
    # 如果是展平特征（{group}_feat_{idx}），由于序列长度是动态的，无法精确映射
    # 返回原始特征名，因为这就是用户想要的"数据集中实际存在的特征名"
    if is_flattened:
        # 对于展平特征，直接返回原始名称（这就是数据集中的实际特征名）
        return feature_name
    
    # 如果是统计量特征（{group}_dim{dim}_{stat}），进行映射
    if group in mappings:
        if dim_or_idx in mappings[group]:
            business_name = mappings[group][dim_or_idx]
            stat_name = stat_map.get(stat, stat)
            return f"{business_name}_{stat_name}"
    
    # 如果找不到映射，返回原始格式
    return feature_name


def convert_feature_list(feature_list):
    """
    批量转换特征列表
    
    Args:
        feature_list: 特征名称列表
    
    Returns:
        list: 转换后的特征名称列表（业务含义）
    """
    return [map_feature_to_business_name(feat) for feat in feature_list]


def create_feature_mapping_table(feature_list, output_path=None):
    """
    创建特征映射表（原始名称 -> 业务含义）
    
    Args:
        feature_list: 特征名称列表
        output_path: 输出文件路径（可选）
    
    Returns:
        pd.DataFrame: 映射表
    """
    import pandas as pd
    
    mapping_data = []
    for feat in feature_list:
        business_name = map_feature_to_business_name(feat)
        mapping_data.append({
            '原始特征名': feat,
            '业务含义': business_name
        })
    
    df = pd.DataFrame(mapping_data)
    
    if output_path:
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"✅ 特征映射表已保存到: {output_path}")
    
    return df


if __name__ == '__main__':
    # 测试
    test_features = [
        'user_profile_dim0_mean',
        'livestream_data_dim13_last',
        'product_selection_dim2_std',
        'event_data_dim3_max',
        'global_feat_17',
        'product_feat_4',
    ]
    
    print("特征名称映射测试:")
    print("=" * 80)
    for feat in test_features:
        business_name = map_feature_to_business_name(feat)
        print(f"{feat:40s} -> {business_name}")

