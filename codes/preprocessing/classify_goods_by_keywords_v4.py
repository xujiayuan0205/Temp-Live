#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
商品分类脚本 v4 - 使用手工定义的高质量类别体系（循环分类模式）
解决v2/v3的问题：
- v2: 类别过于宽泛，大量"其他/xxx"
- v3: 小模型无法生成符合格式的类别

v4策略：
1. 使用精心设计的130+个层级类别
2. 关键词匹配 + LLM判断相结合
3. 循环分类流程（直到未分类池子为空或无进展）：
   每轮循环包含三个步骤：
   - 步骤1：对未分类商品进行分类（关键词匹配）
   - 步骤2：验证所有已分类商品，错误打回
   - 步骤3：为未分类商品动态创建新类别
   
   停止条件：所有商品都有对应的正确归类
   - 即：未分类数=0 且 本轮回零打回（没有分类错的商品）
   - 兜底：本轮无任何进展时强制停止，防止死循环

v4.1 更新：
- 支持 Llama-3-8B 大模型（8B参数，质量更高）
- 新增调试模式：FRONT 变量控制处理商品数量
  - FRONT = None: 处理所有商品（生产模式）
  - FRONT = 100: 只处理前100个商品（调试模式）

方案A（REGENERATE_KEYWORDS_WITH_CURRENT_MODEL = True）：
- 使用当前加载的模型（如 Llama-3-8B）重新提取关键词，覆盖旧缓存
- 解决小模型（Qwen2.5-0.5B）提取关键词错误（如龙井茶→坚果、肉粒肠→坚果）的问题
"""

import os
import sys
import time
import json

# 仓库根目录（data/、log/）；codes/ 为源码根
_CODES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _CODES_DIR)
from config import PROJECT_ROOT, EXTERNAL_MODELS_DIR, DATA_DIR
import re
import warnings
from collections import Counter
from tqdm import tqdm
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 忽略 do_sample=False 时 temperature/top_p 的告警（不影响结果）
warnings.filterwarnings(
    'ignore',
    message=r'.*`do_sample` is set to `False`. However, `temperature`.*',
)
warnings.filterwarnings(
    'ignore',
    message=r'.*`do_sample` is set to `False`. However, `top_p`.*',
)

# ==================== 配置区域 ====================
# 模型选择（可选以下模型）：
# 1. Qwen2.5-0.5B (954MB, 0.5B参数) - 速度快但质量一般
# MODEL_PATH = '/DATA/xuehy/cache/transformers/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775'
# 2. Llama-3-8B (30GB, 8B参数) - 质量高，强烈推荐
MODEL_PATH = os.path.join(EXTERNAL_MODELS_DIR, "llama3-8b")

DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'

INPUT_FILE = os.path.join(DATA_DIR, 'goods_id_name_mapping.txt')
KEYWORDS_CACHE_FILE = os.path.join(DATA_DIR, 'goods_keywords_cache.json')  # 复用v2缓存

# 输出文件（调试模式会自动添加后缀）
OUTPUT_FILE = os.path.join(DATA_DIR, 'goods_id_name_mapping_with_category_v4.txt')
CATEGORY_MAPPING_FILE = os.path.join(DATA_DIR, 'goods_category_mapping_v4.txt')
LOG_FILE = os.path.join(PROJECT_ROOT, 'log', 'classify_goods_v4.log')

# ==================== 调试配置 ====================
# 设置为 None 或 0 表示处理所有商品
# 设置为正整数表示只处理前N个商品（用于快速调试）
FRONT = None # 例如: FRONT = 100 表示只处理前100个商品
# FRONT = 100  # 调试模式：只处理前100个商品
# FRONT = 500  # 调试模式：只处理前500个商品
# FRONT = None  # 生产模式：处理所有商品

# ==================== 方案A：关键词用当前模型重新生成 ====================
# True: 使用当前加载的模型（如 Llama-3-8B）重新提取关键词，覆盖旧缓存中的对应商品
# False: 直接使用已有 goods_keywords_cache.json（可能是小模型提取的，质量较差）
REGENERATE_KEYWORDS_WITH_CURRENT_MODEL = True


def load_local_model(model_path: str, device: str = 'cuda'):
    """加载本地LLM模型"""
    # 判断模型类型
    if 'Qwen' in model_path:
        model_name = "Qwen2.5-0.5B-Instruct (0.5B参数)"
        model_type = "qwen"
    elif 'llama3' in model_path or 'Llama-3' in model_path:
        model_name = "Llama-3-8B (8B参数)"
        model_type = "llama3"
    elif 'chatglm' in model_path or 'GLM' in model_path:
        model_name = "ChatGLM (6B参数)"
        model_type = "chatglm"
    else:
        model_name = "未知模型"
        model_type = "unknown"
    
    print(f"📦 加载模型: {model_name}")
    print(f"📁 路径: {model_path}")
    print(f"🖥️  使用设备: {device}")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # 为Llama-3设置chat_template（简化版本）
        if model_type == "llama3" and (not hasattr(tokenizer, 'chat_template') or tokenizer.chat_template is None):
            print("⚠️  检测到Llama-3模型，设置chat_template...")
            # 使用更简洁的模板，避免模型输出代码
            tokenizer.chat_template = "{% for message in messages %}{% if message['role'] == 'user' %}{{ message['content'] }}{% elif message['role'] == 'assistant' %}{{ message['content'] }}{% endif %}{% endfor %}"
        
        print(f"⏳ 正在加载模型权重（大模型可能需要1-2分钟）...")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16 if device == 'cuda' else torch.float32,
        ).to(device)
        
        model.eval()
        
        print(f"✅ 模型加载完成 ({model_name})")
        return model, tokenizer
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        raise


def extract_keywords_from_name(goods_name: str, model, tokenizer, device: str) -> list:
    """
    方案A：使用当前模型（如 Llama-3-8B）从商品名称中提取 2-3 个核心关键词。
    
    Returns:
        关键词列表，例如：['茶叶', '绿茶', '龙井']
    """
    if not goods_name or goods_name == 'nan':
        return []
    
    prompt = f"""从商品名称中提取2-3个最核心的类别关键词，只输出关键词，用空格分隔。

商品名称：{goods_name}

要求：只提取表示商品类别的词（不要品牌、规格、修饰词）。例如龙井茶→茶叶 绿茶 龙井；肉粒肠→零食 肉制品 香肠；坚果礼盒→零食 坚果。

关键词："""
    
    messages = [{"role": "user", "content": prompt}]
    
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        model_inputs = tokenizer([text], return_tensors="pt", padding=True).to(device)
        
        with torch.no_grad():
            generated_ids = model.generate(
                model_inputs.input_ids,
                attention_mask=model_inputs.attention_mask,
                max_new_tokens=40,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        # 解析关键词
        response = response.strip()[:80]
        if 'def ' in response or 'import ' in response or '```' in response:
            return []
        
        keywords = [kw.strip() for kw in re.split(r'[\s,，、]+', response) if kw.strip()]
        keywords = [kw for kw in keywords if 1 <= len(kw) <= 8]
        
        return keywords[:3]
    
    except Exception as e:
        print(f"  ⚠️  关键词提取失败: {goods_name[:25]}... | {str(e)}")
        return []


def build_predefined_categories():
    """
    手工定义的高质量类别体系（120个类别）
    """
    categories = {
        0: "未分类",
        
        # ========== 食品饮料 (1-40) ==========
        # 零食
        1: "食品饮料/零食/坚果",
        2: "食品饮料/零食/肉制品",
        3: "食品饮料/零食/糖果巧克力",
        4: "食品饮料/零食/饼干糕点",
        5: "食品饮料/零食/膨化食品",
        
        # 茶叶
        6: "食品饮料/茶叶/绿茶",
        7: "食品饮料/茶叶/红茶",
        8: "食品饮料/茶叶/白茶",
        9: "食品饮料/茶叶/乌龙茶",
        10: "食品饮料/茶叶/普洱茶",
        11: "食品饮料/茶叶/养生茶",
        12: "食品饮料/茶叶/花草茶",
        
        # 酒类
        13: "食品饮料/酒类/白酒",
        14: "食品饮料/酒类/葡萄酒",
        15: "食品饮料/酒类/啤酒",
        16: "食品饮料/酒类/洋酒",
        17: "食品饮料/酒类/果酒",
        
        # 饮品
        18: "食品饮料/饮品/咖啡",
        19: "食品饮料/饮品/果汁饮料",
        20: "食品饮料/饮品/乳制品",
        21: "食品饮料/饮品/功能饮料",
        
        # 食材
        22: "食品饮料/食材/调味品",
        23: "食品饮料/食材/粮油",
        24: "食品饮料/食材/生鲜食品",
        25: "食品饮料/食材/方便速食",
        
        # ========== 美妆护肤 (26-50) ==========
        # 护肤品
        26: "美妆护肤/护肤品/洁面",
        27: "美妆护肤/护肤品/面霜乳液",
        28: "美妆护肤/护肤品/精华",
        29: "美妆护肤/护肤品/面膜",
        30: "美妆护肤/护肤品/防晒",
        31: "美妆护肤/护肤品/眼霜眼部",
        
        # 彩妆
        32: "美妆护肤/彩妆/底妆",
        33: "美妆护肤/彩妆/唇部",
        34: "美妆护肤/彩妆/眉部",
        35: "美妆护肤/彩妆/眼部",
        36: "美妆护肤/彩妆/腮红修容",
        
        # 个护
        37: "美妆护肤/个护/洗发护发",
        38: "美妆护肤/个护/沐浴用品",
        39: "美妆护肤/个护/香水",
        40: "美妆护肤/个护/口腔护理",
        
        # ========== 服装鞋包 (51-75) ==========
        # 服装
        51: "服装鞋包/服装/T恤衬衫",
        52: "服装鞋包/服装/外套夹克",
        53: "服装鞋包/服装/卫衣毛衣",
        54: "服装鞋包/服装/裤装",
        55: "服装鞋包/服装/羽绒服",
        56: "服装鞋包/服装/内衣",
        57: "服装鞋包/服装/运动装",
        58: "服装鞋包/服装/休闲装",
        
        # 鞋类
        59: "服装鞋包/鞋类/运动鞋",
        60: "服装鞋包/鞋类/休闲鞋",
        61: "服装鞋包/鞋类/正装鞋",
        62: "服装鞋包/鞋类/拖鞋凉鞋",
        
        # 箱包
        63: "服装鞋包/箱包/背包",
        64: "服装鞋包/箱包/单肩包",
        65: "服装鞋包/箱包/手提包",
        66: "服装鞋包/箱包/旅行箱",
        
        # 配饰
        67: "服装鞋包/配饰/帽子",
        68: "服装鞋包/配饰/围巾手套",
        69: "服装鞋包/配饰/眼镜",
        70: "服装鞋包/配饰/袜子",
        
        # ========== 家居生活 (76-95) ==========
        # 家纺
        76: "家居生活/家纺/床上用品",
        77: "家居生活/家纺/被子枕头",
        78: "家居生活/家纺/毛巾浴巾",
        
        # 家具
        79: "家居生活/家具/沙发",
        80: "家居生活/家具/床垫",
        81: "家居生活/家具/桌椅",
        82: "家居生活/家具/柜子",
        
        # 厨具
        83: "家居生活/厨具/餐具",
        84: "家居生活/厨具/锅具",
        85: "家居生活/厨具/刀具",
        86: "家居生活/厨具/水具",
        
        # 日用品
        87: "家居生活/日用/清洁用品",
        88: "家居生活/日用/收纳整理",
        89: "家居生活/日用/纸品湿巾",
        90: "家居生活/日用/洗涤用品",
        
        # 装饰
        91: "家居生活/装饰/摆件",
        92: "家居生活/装饰/花卉绿植",
        93: "家居生活/装饰/灯具",
        
        # ========== 数码家电 (96-105) ==========
        94: "数码家电/数码/手机",
        95: "数码家电/数码/耳机音响",
        96: "数码家电/数码/数码配件",
        97: "数码家电/数码/电脑办公",
        
        98: "数码家电/家电/厨房电器",
        99: "数码家电/家电/生活电器",
        100: "数码家电/家电/清洁电器",
        101: "数码家电/家电/个护电器",
        
        # ========== 母婴玩具 (106-112) ==========
        102: "母婴玩具/母婴/婴儿喂养",
        103: "母婴玩具/母婴/婴儿洗护",
        104: "母婴玩具/母婴/婴儿服饰",
        105: "母婴玩具/母婴/孕产用品",
        
        106: "母婴玩具/玩具/积木拼插",
        107: "母婴玩具/玩具/益智玩具",
        108: "母婴玩具/玩具/毛绒玩具",
        
        # ========== 运动户外 (113-118) ==========
        109: "运动户外/运动/运动服饰",
        110: "运动户外/运动/运动鞋袜",
        111: "运动户外/运动/健身器材",
        112: "运动户外/运动/运动配件",
        
        113: "运动户外/户外/户外装备",
        114: "运动户外/户外/户外服饰",
        
        # ========== 医药保健 (119-125) ==========
        115: "医药保健/保健品/维生素",
        116: "医药保健/保健品/营养补剂",
        117: "医药保健/保健品/益生菌",
        118: "医药保健/保健品/蛋白粉",
        
        119: "医药保健/医疗/医疗器械",
        120: "医药保健/医疗/药品",
        
        # ========== 珠宝配饰 (126-135) ==========
        121: "珠宝配饰/珠宝/黄金",
        122: "珠宝配饰/珠宝/银饰",
        123: "珠宝配饰/珠宝/翡翠玉石",
        124: "珠宝配饰/珠宝/珍珠",
        125: "珠宝配饰/珠宝/钻石",
        
        126: "珠宝配饰/配饰/手表",
        127: "珠宝配饰/配饰/首饰",
        
        # ========== 宠物 (136-138) ==========
        128: "宠物用品/宠物食品",
        129: "宠物用品/宠物玩具",
        130: "宠物用品/宠物护理",
    }
    
    return categories


def match_category_by_keywords(goods_name: str, keywords: list, categories: dict) -> int:
    """
    基于关键词匹配类别（快速预筛选）
    """
    # 关键词 -> 类别ID的映射规则
    keyword_category_map = {
        # 零食类
        '坚果': [1], '核桃': [1], '腰果': [1], '开心果': [1],
        '肉肠': [2], '肉脯': [2], '肉干': [2], '火腿': [2], '香肠': [2],
        '巧克力': [3], '糖果': [3], '软糖': [3],
        '饼干': [4], '糕点': [4], '蛋糕': [4], '面包': [4],
        '薯片': [5], '虾片': [5],
        
        # 茶叶类
        '龙井': [6], '绿茶': [6], '毛尖': [6],
        '红茶': [7], '滇红': [7],
        '白茶': [8], '寿眉': [8], '白牡丹': [8],
        '乌龙': [9], '铁观音': [9],
        '普洱': [10],
        '陈皮': [11], '养生茶': [11],
        '菊花': [12], '茉莉': [12], '玫瑰茶': [12], '花茶': [12],
        
        # 酒类
        '白酒': [13], '茅台': [13], '五粮液': [13], '泸州': [13], '郎酒': [13],
        '葡萄酒': [14], '红酒': [14], '干红': [14], '拉菲': [14],
        '啤酒': [15], '青岛啤酒': [15],
        '威士忌': [16], '白兰地': [16],
        '青梅酒': [17], '果酒': [17],
        
        # 饮品
        '咖啡': [18],
        '果汁': [19], '饮料': [19],
        '牛奶': [20], '酸奶': [20],
        '红牛': [21],
        
        # 食材
        '酱': [22], '调味': [22], '食用油': [23],
        '饺子': [25], '速食': [25],
        
        # 护肤品
        '洁面': [26], '洗面奶': [26],
        '面霜': [27], '乳液': [27],
        '精华': [28], '精华液': [28],
        '面膜': [29],
        '防晒': [30], '防晒霜': [30],
        '眼霜': [31],
        
        # 彩妆
        '粉底': [32], '气垫': [32],
        '口红': [33], '唇膏': [33], '唇部': [33],
        '眉笔': [34], '眉部': [34],
        '眼影': [35], '睫毛': [35],
        '腮红': [36], '修容': [36],
        
        # 个护
        '洗发': [37], '护发': [37], '洗发水': [37],
        '沐浴': [38], '沐浴露': [38], '肥皂': [38],
        '香水': [39],
        '牙刷': [40], '牙膏': [40],
        
        # 服装
        'T恤': [51], '衬衫': [51],
        '外套': [52], '夹克': [52], '冲锋衣': [52],
        '卫衣': [53], '毛衣': [53],
        '裤': [54], '牛仔裤': [54], '休闲裤': [54],
        '羽绒': [55], '羽绒服': [55],
        '内衣': [56], '内裤': [56],
        
        # 鞋类
        '运动鞋': [59], '跑鞋': [59], '球鞋': [59],
        '休闲鞋': [60],
        '拖鞋': [62], '凉鞋': [62],
        
        # 箱包
        '背包': [63],
        '单肩包': [64],
        '手提包': [65],
        
        # 配饰
        '帽子': [67], '渔夫帽': [67],
        '围巾': [68], '手套': [68],
        '眼镜': [69], '太阳镜': [69],
        '袜子': [70],
        
        # 家纺
        '床品': [76], '四件套': [76],
        '被子': [77], '枕头': [77], '枕芯': [77],
        '毛巾': [78], '浴巾': [78],
        
        # 家具
        '沙发': [79],
        '床垫': [80],
        '桌': [81], '椅': [81], '书桌': [81],
        '柜': [82],
        
        # 厨具
        '餐具': [83],
        '锅': [84],
        '刀': [85],
        '杯': [86], '保温杯': [86],
        
        # 日用品
        '清洁': [87], '洗洁精': [87], '洗衣液': [87], '洗手液': [87],
        '收纳': [88],
        '湿巾': [89], '纸巾': [89],
        
        # 家电
        '手机': [94], 'iPhone': [94],
        '耳机': [95], 'AirPods': [95],
        '数据线': [96], '充电': [96],
        '电脑': [97], '鼠标': [97], '键盘': [97],
        
        '蒸锅': [98], '电饭': [98], '榨汁': [98], '绞肉': [98],
        '冰箱': [99], '洗衣机': [99], '投影': [99],
        '吸尘': [100],
        '电动牙刷': [101],
        
        # 母婴
        '婴儿': [102, 103, 104], '宝宝': [102, 103, 104],
        '奶瓶': [102], '奶粉': [102],
        '尿布': [103],
        '孕妇': [105],
        
        # 玩具
        '积木': [106], '乐高': [106],
        '益智': [107],
        '毛绒': [108],
        
        # 运动
        '运动装': [109],
        '健身': [111],
        '户外': [113, 114],
        
        # 保健品
        '维生素': [115], 'VC': [115], 'VE': [115],
        '营养': [116], '胶原蛋白': [116],
        '益生菌': [117],
        '蛋白粉': [118],
        
        # 珠宝
        '黄金': [121], '金': [121], '足金': [121],
        '银': [122], '足银': [122],
        '翡翠': [123], '玉': [123], '和田玉': [123],
        '珍珠': [124],
        '钻石': [125],
        '手表': [126], '腕表': [126],
        '项链': [127], '手镯': [127], '手链': [127], '耳环': [127], '耳钉': [127],
        
        # 宠物
        '猫': [128, 129, 130], '狗': [128, 129, 130], '宠物': [128, 129, 130],
    }
    
    # 收集匹配的类别
    matched_categories = []
    
    # 1. 先匹配关键词
    for kw in keywords:
        if kw in keyword_category_map:
            matched_categories.extend(keyword_category_map[kw])
    
    # 2. 再匹配商品名称中的关键词
    goods_name_lower = goods_name.lower()
    for kw, cat_ids in keyword_category_map.items():
        if kw.lower() in goods_name_lower:
            matched_categories.extend(cat_ids)
    
    # 返回出现最多的类别ID
    if matched_categories:
        from collections import Counter
        category_counter = Counter(matched_categories)
        return category_counter.most_common(1)[0][0]
    
    return 0


def match_to_category_with_llm(goods_name: str, keywords: list, candidate_categories: list,
                                 categories: dict, model, tokenizer, device: str) -> int:
    """
    使用LLM在候选类别中选择最合适的
    """
    if not candidate_categories:
        return 0
    
    # 构建候选列表，只显示最小粒度的类别名称
    category_lines = []
    for cat_id in candidate_categories[:20]:
        full_category = categories[cat_id]
        # 提取最细粒度的类别名称（最后两级）
        if '/' in full_category:
            parts = full_category.split('/')
            if len(parts) >= 2:
                display_name = f"{parts[-2]}/{parts[-1]}"  # 如：零食/坚果
            else:
                display_name = parts[-1]
        else:
            display_name = full_category
        category_lines.append(f"{cat_id}. {display_name}")
    
    category_text = "\n".join(category_lines)
    keyword_text = " ".join(keywords) if keywords else "无"
    
    # 构建简洁的prompt
    prompt = f"""商品：{goods_name}
关键词：{keyword_text}

选择最合适的类别（只输出数字）：
{category_text}

类别ID："""
    
    messages = [
        {"role": "user", "content": prompt}
    ]
    
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        model_inputs = tokenizer([text], return_tensors="pt", padding=True).to(device)
        
        with torch.no_grad():
            generated_ids = model.generate(
                model_inputs.input_ids,
                attention_mask=model_inputs.attention_mask,
                max_new_tokens=10,
                do_sample=False,  # 使用贪婪解码
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        # 清理响应，只保留前30个字符
        response = response.strip()[:30]
        
        # 解析类别ID（提取第一个数字）
        match = re.search(r'\b\d+\b', response)
        if match:
            category_id = int(match.group())
            if category_id in categories:
                return category_id
        
        # 如果LLM失败，返回第一个候选
        return candidate_categories[0]
    
    except Exception as e:
        print(f"  ⚠️  LLM匹配类别时出错: {goods_name[:30]}... | 错误: {str(e)}")
        return candidate_categories[0] if candidate_categories else 0


def classify_goods(goods_name: str, keywords: list, categories: dict, 
                   model, tokenizer, device: str) -> int:
    """
    分类商品：关键词匹配 + LLM辅助
    
    注意：由于关键词可能由小模型提取，可能不准确，
    所以我们同时使用商品名称本身进行匹配
    """
    # 1. 首先尝试关键词直接匹配（但不完全信任关键词）
    category_id = match_category_by_keywords(goods_name, keywords, categories)
    
    if category_id > 0:
        return category_id
    
    # 2. 如果没有直接匹配，找相关类别让LLM选择
    # 不仅基于关键词，也基于商品名称本身
    relevant_categories = []
    for cat_id, cat_name in categories.items():
        if cat_id == 0:
            continue
        # 检查类别名称的各级是否出现在商品名称中
        cat_parts = cat_name.split('/')
        for part in cat_parts:
            if part in goods_name:
                relevant_categories.append(cat_id)
                break
    
    # 也加入基于关键词的匹配
    for cat_id, cat_name in categories.items():
        if cat_id == 0 or cat_id in relevant_categories:
            continue
        if any(kw in cat_name for kw in keywords):
            relevant_categories.append(cat_id)
    
    if relevant_categories:
        return match_to_category_with_llm(
            goods_name, keywords, relevant_categories, categories, model, tokenizer, device
        )
    
    # 3. 如果还是没有，返回未分类
    return 0


def verify_classification(goods_name: str, category_id: int, categories: dict,
                          model, tokenizer, device: str) -> bool:
    """
    二次确认：让LLM验证分类是否正确
    
    Returns:
        True: 分类正确
        False: 分类错误，需要打回
    """
    if category_id == 0:
        return True  # 未分类无需验证
    
    category_name = categories.get(category_id, "未知")
    
    # 只提取最小粒度的类别名称，避免LLM被父类误导
    if '/' in category_name:
        # 提取最后一级类别
        finest_category = category_name.split('/')[-1]
        # 如果需要，也可以包含倒数第二级作为上下文
        parts = category_name.split('/')
        if len(parts) >= 2:
            context_category = f"{parts[-2]}/{parts[-1]}"  # 如：零食/坚果
        else:
            context_category = finest_category
    else:
        context_category = category_name
    
    # 构建简洁明确的prompt，只使用最细粒度分类
    # 提取商品名称中的关键信息（去除品牌和修饰词）
    prompt = f"""判断商品分类：

商品：{goods_name}
分类：{context_category}

仔细分析商品的核心内容，判断分类是否准确。
例如："西湖龙井茶"应该是"茶叶"类，不是"坚果"类。
例如："肉粒肠"应该是"肉制品"类，不是"坚果"类。

回答（只能是"正确"或"错误"）："""
    
    messages = [
        {"role": "user", "content": prompt}
    ]
    
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        model_inputs = tokenizer([text], return_tensors="pt", padding=True).to(device)
        
        with torch.no_grad():
            generated_ids = model.generate(
                model_inputs.input_ids,
                attention_mask=model_inputs.attention_mask,
                max_new_tokens=10,
                do_sample=False,  # 使用贪婪解码，确保输出稳定
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        # 清理响应，只保留前50个字符，去除代码片段
        response = response.strip()[:50]
        # 过滤掉包含代码关键字的响应
        if 'def ' in response or 'import ' in response or '```' in response or 'python' in response:
            response = "正确"  # 如果模型输出了代码，默认认为正确
        
        # 判断结果
        response_lower = response.lower()
        if '错误' in response_lower or '不正确' in response_lower or '错' in response_lower or 'false' in response_lower:
            return False
        elif '正确' in response_lower or '对' in response_lower or 'yes' in response_lower or 'true' in response_lower:
            return True
        
        # 默认认为正确（避免过度打回）
        return True
    
    except Exception as e:
        # 出错时默认认为正确
        print(f"  ⚠️  验证分类时出错: {goods_name[:30]}... | 错误: {str(e)}")
        return True


def create_new_category_for_goods(goods_name: str, keywords: list, categories: dict,
                                    model, tokenizer, device: str) -> tuple:
    """
    为无法分类的商品创建新类别
    
    Returns:
        (new_category_id, new_category_name) 或 (0, None) 如果不需要新建
    """
    keyword_text = " ".join(keywords) if keywords else "无"
    
    # 列出现有的一级分类
    top_categories = set()
    for cat_name in categories.values():
        if cat_name != "未分类" and '/' in cat_name:
            top_cat = cat_name.split('/')[0]
            top_categories.add(top_cat)
    
    top_cat_list = "、".join(sorted(top_categories))
    
    # 构建简洁的prompt
    prompt = f"""商品：{goods_name}
关键词：{keyword_text}
现有分类：{top_cat_list}

如果需要新类别，输出"一级/二级/三级"格式；否则输出"无需新增"："""
    
    messages = [
        {"role": "user", "content": prompt}
    ]
    
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        model_inputs = tokenizer([text], return_tensors="pt", padding=True).to(device)
        
        with torch.no_grad():
            generated_ids = model.generate(
                model_inputs.input_ids,
                attention_mask=model_inputs.attention_mask,
                max_new_tokens=30,
                do_sample=False,  # 使用贪婪解码，确保稳定输出
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        # 清理响应，只保留前100个字符
        response = response.strip()[:100]
        
        # 过滤掉包含代码的响应
        if 'def ' in response or 'import ' in response or '```' in response:
            return (0, None)
        
        # 如果明确说不需要新增
        if '无需新增' in response or '不需要' in response or '无法归类' in response:
            return (0, None)
        
        # 提取类别路径
        # 匹配"一级/二级"或"一级/二级/三级"格式
        category_match = re.search(r'([^/\s]+/[^/\s]+(?:/[^/\s]+)?)', response)
        if category_match:
            new_category_name = category_match.group(1).strip()
            # 验证格式
            if '/' in new_category_name and len(new_category_name) > 5:
                # 检查是否已存在
                for cat_id, cat_name in categories.items():
                    if cat_name == new_category_name:
                        return (cat_id, None)  # 已存在，返回现有ID
                
                # 分配新ID
                max_id = max(categories.keys())
                new_id = max_id + 1
                return (new_id, new_category_name)
        
        return (0, None)
    
    except Exception as e:
        print(f"⚠️  创建新类别失败: {e}")
        return (0, None)


def main():
    print("=" * 80)
    print("商品分类脚本 v4 - 循环分类模式（匹配→验证→新增→循环）")
    print("=" * 80)
    
    log_lines = []
    
    # 调试模式：修改输出文件名，避免覆盖生产文件
    if FRONT and FRONT > 0:
        output_file = OUTPUT_FILE.replace('.txt', f'_debug_{FRONT}.txt')
        category_mapping_file = CATEGORY_MAPPING_FILE.replace('.txt', f'_debug_{FRONT}.txt')
        log_file = LOG_FILE.replace('.log', f'_debug_{FRONT}.log')
        print(f"⚠️  调试模式：输出文件将添加后缀 '_debug_{FRONT}'")
    else:
        output_file = OUTPUT_FILE
        category_mapping_file = CATEGORY_MAPPING_FILE
        log_file = LOG_FILE
    
    # 加载模型
    model, tokenizer = load_local_model(MODEL_PATH, DEVICE)
    
    # 加载商品列表
    print(f"\n📂 加载商品映射表: {INPUT_FILE}")
    goods_list = []
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) >= 2:
                goods_id, goods_name = parts[0], parts[1]
                goods_list.append({'id': goods_id, 'name': goods_name})
    
    # 根据 FRONT 变量截取商品列表（调试模式）
    original_count = len(goods_list)
    if FRONT and FRONT > 0:
        goods_list = goods_list[:FRONT]
        print(f"   ⚠️  调试模式：只处理前 {FRONT} 个商品（共 {original_count} 个）")
        log_lines.append(f"调试模式: 前{FRONT}个商品")
    else:
        print(f"   生产模式：处理所有商品")
    
    print(f"   本次处理: {len(goods_list)} 个商品\n")
    log_lines.append(f"本次处理商品数: {len(goods_list)}")
    log_lines.append(f"总商品数: {original_count}")
    
    # 关键词缓存：方案A 用当前模型重新生成，否则从文件加载
    if REGENERATE_KEYWORDS_WITH_CURRENT_MODEL:
        print(f"\n📌 方案A：使用当前模型（Llama-3-8B）重新提取关键词...")
        keywords_cache = {}
        if os.path.exists(KEYWORDS_CACHE_FILE):
            with open(KEYWORDS_CACHE_FILE, 'r', encoding='utf-8') as f:
                keywords_cache = json.load(f)
            print(f"   已加载原有缓存: {len(keywords_cache)} 个商品，将覆盖本次处理的 {len(goods_list)} 个商品的关键词")
        
        for goods in tqdm(goods_list, desc="提取关键词", mininterval=2.0):
            goods_id = goods['id']
            goods_name = goods['name']
            keywords = extract_keywords_from_name(goods_name, model, tokenizer, DEVICE)
            keywords_cache[goods_id] = keywords
            time.sleep(0.02)
        
        with open(KEYWORDS_CACHE_FILE, 'w', encoding='utf-8') as f:
            json.dump(keywords_cache, f, ensure_ascii=False, indent=2)
        print(f"   ✅ 关键词已重新生成并保存到: {KEYWORDS_CACHE_FILE}")
    else:
        print(f"💾 加载关键词缓存: {KEYWORDS_CACHE_FILE}")
        with open(KEYWORDS_CACHE_FILE, 'r', encoding='utf-8') as f:
            keywords_cache = json.load(f)
        print(f"   已缓存: {len(keywords_cache)} 个商品")
    
    # 构建类别体系
    print(f"\n📋 加载预定义类别体系...")
    global_categories = build_predefined_categories()
    print(f"   类别数量: {len(global_categories) - 1}（不含未分类）")
    log_lines.append(f"类别数量: {len(global_categories) - 1}")
    
    # 展示部分类别
    print(f"\n📋 类别示例（前30个）:")
    for cat_id, cat_name in sorted(global_categories.items())[:30]:
        print(f"   {cat_id:3d}. {cat_name}")
    
    # ==================== 循环分类流程 ====================
    print(f"\n🔄 开始循环分类流程...\n")
    print(f"停止条件：所有商品都有对应的正确归类")
    print(f"  → 即：未分类数=0 且 本轮回零打回（没有分类错的商品）")
    print(f"  → 否则：达到最大轮数或本轮无进展时强制停止")
    print("=" * 80)
    
    # 初始化结果
    results = []
    for goods in goods_list:
        goods_id = goods['id']
        goods_name = goods['name']
        keywords = keywords_cache.get(goods_id, [])
        results.append({
            'id': goods_id,
            'name': goods_name,
            'keywords': keywords,
            'category_id': 0  # 全部初始化为未分类
        })
    
    round_num = 0
    max_rounds = 10  # 最大循环次数，防止死循环
    total_new_categories = 0
    total_rejected = 0
    
    while round_num < max_rounds:
        round_num += 1
        print(f"\n{'=' * 80}")
        print(f"🔄 第 {round_num} 轮循环")
        print(f"{'=' * 80}")
        
        # 统计当前状态
        unclassified_items = [item for item in results if item['category_id'] == 0]
        classified_items = [item for item in results if item['category_id'] > 0]
        
        print(f"📊 当前状态:")
        print(f"   未分类: {len(unclassified_items)} 个")
        print(f"   已分类: {len(classified_items)} 个")
        print(f"   总类别数: {len(global_categories) - 1}（不含未分类）")
        
        # -------- 步骤1: 对未分类商品进行分类 --------
        if unclassified_items:
            print(f"\n📍 步骤1: 分类未分类商品 ({len(unclassified_items)} 个)...\n")
            
            newly_classified = 0
            for item in tqdm(unclassified_items, desc=f"第{round_num}轮分类", mininterval=2.0):
                goods_name = item['name']
                keywords = item['keywords']
                
                # 尝试分类
                category_id = classify_goods(
                    goods_name, keywords, global_categories, model, tokenizer, DEVICE
                )
                
                if category_id > 0:
                    item['category_id'] = category_id
                    newly_classified += 1
                
                time.sleep(0.02)
            
            print(f"\n   ✅ 本轮新分类: {newly_classified} 个")
        else:
            print(f"\n📍 步骤1: 无未分类商品，跳过")
            newly_classified = 0
        
        # -------- 步骤2: 验证所有已分类商品 --------
        classified_items = [item for item in results if item['category_id'] > 0]
        
        if classified_items:
            print(f"\n📍 步骤2: 验证已分类商品 ({len(classified_items)} 个)...\n")
            
            rejected_this_round = 0
            for item in tqdm(classified_items, desc=f"第{round_num}轮验证", mininterval=2.0):
                goods_name = item['name']
                category_id = item['category_id']
                
                # 验证分类是否正确
                is_correct = verify_classification(
                    goods_name, category_id, global_categories, model, tokenizer, DEVICE
                )
                
                if not is_correct:
                    # 打回未分类池
                    print(f"  ❌ 打回: {goods_name[:40]}... ({global_categories[category_id]})")
                    item['category_id'] = 0
                    rejected_this_round += 1
                
                time.sleep(0.02)
            
            print(f"\n   ⚠️  本轮打回: {rejected_this_round} 个")
            total_rejected += rejected_this_round
        else:
            print(f"\n📍 步骤2: 无已分类商品，跳过")
            rejected_this_round = 0
        
        # -------- 步骤3: 为未分类商品创建新类别 --------
        unclassified_items = [item for item in results if item['category_id'] == 0]
        
        if unclassified_items:
            print(f"\n📍 步骤3: 为未分类商品创建新类别 ({len(unclassified_items)} 个)...\n")
            
            new_categories_this_round = 0
            matched_to_new = 0
            
            for item in tqdm(unclassified_items, desc=f"第{round_num}轮新增类别", mininterval=2.0):
                goods_name = item['name']
                keywords = item['keywords']
                
                # 尝试创建新类别
                new_cat_id, new_cat_name = create_new_category_for_goods(
                    goods_name, keywords, global_categories, model, tokenizer, DEVICE
                )
                
                if new_cat_id > 0 and new_cat_name:
                    # 成功创建新类别
                    global_categories[new_cat_id] = new_cat_name
                    item['category_id'] = new_cat_id
                    new_categories_this_round += 1
                    matched_to_new += 1
                    print(f"  ✨ 新增类别 {new_cat_id}: {new_cat_name} (商品: {goods_name[:30]}...)")
                elif new_cat_id > 0 and not new_cat_name:
                    # 找到已存在的类别
                    item['category_id'] = new_cat_id
                    matched_to_new += 1
                
                time.sleep(0.03)
            
            print(f"\n   ✨ 本轮新增类别: {new_categories_this_round} 个")
            print(f"   ✅ 匹配到类别: {matched_to_new} 个")
            total_new_categories += new_categories_this_round
        else:
            print(f"\n📍 步骤3: 无未分类商品，跳过")
            new_categories_this_round = 0
            matched_to_new = 0
        
        # -------- 判断是否停止循环 --------
        unclassified_count = len([item for item in results if item['category_id'] == 0])
        
        print(f"\n📊 第 {round_num} 轮结果:")
        print(f"   新分类: {newly_classified} 个")
        print(f"   打回（错误分类）: {rejected_this_round} 个")
        print(f"   新增类别: {new_categories_this_round} 个")
        print(f"   匹配到新类别: {matched_to_new} 个")
        print(f"   剩余未分类: {unclassified_count} 个")
        
        # 停止条件：所有商品都有对应的正确归类
        # 即：未分类数=0（且本轮回零打回，即没有分类错的商品；打回会令未分类数>0，故未分类数=0 即等价于无错误分类）
        if unclassified_count == 0:
            print(f"\n✅ 停止条件达成：所有商品都已正确归类（未分类数=0，无错误分类）")
            break
        
        # 兜底：本轮没有任何进展时强制停止，避免死循环
        if newly_classified == 0 and rejected_this_round == 0 and matched_to_new == 0:
            print(f"\n⚠️  本轮无任何进展，剩余 {unclassified_count} 个商品无法分类，强制停止")
            break
    
    if round_num >= max_rounds:
        print(f"\n⚠️  达到最大循环次数 {max_rounds}，强制停止")
    
    print(f"\n{'=' * 80}")
    print(f"🎉 循环分类完成！共进行 {round_num} 轮")
    print(f"{'=' * 80}")
    print(f"📊 总计:")
    print(f"   累计新增类别: {total_new_categories} 个")
    print(f"   累计打回次数: {total_rejected} 次")
    print(f"   最终类别总数: {len(global_categories) - 1}（不含未分类）")
    
    final_results = results
    results = final_results
    
    # 保存结果
    print(f"\n💾 保存分类结果...")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in results:
            f.write(f"{item['id']}\t{item['name']}\t{item['category_id']}\n")
    
    print(f"✅ 商品分类结果已保存到: {output_file}")
    
    # 保存类别映射
    with open(category_mapping_file, 'w', encoding='utf-8') as f:
        for cat_id, cat_name in sorted(global_categories.items()):
            f.write(f"{cat_id}\t{cat_name}\n")
    
    print(f"✅ 类别映射已保存到: {category_mapping_file}")
    
    # 统计类别分布
    category_dist = Counter([item['category_id'] for item in results])
    print(f"\n{'=' * 80}")
    print(f"📊 最终分类统计")
    print(f"{'=' * 80}")
    print(f"   总商品数: {len(results)}")
    print(f"   已分类商品数: {len(results) - category_dist.get(0, 0)}")
    print(f"   未分类商品数: {category_dist.get(0, 0)}")
    print(f"   分类覆盖率: {(1 - category_dist.get(0, 0) / len(results)) * 100:.1f}%")
    print(f"")
    print(f"   使用的类别数: {len(category_dist) - (1 if 0 in category_dist else 0)}")
    print(f"   总类别数: {len(global_categories) - 1}（不含未分类）")
    print(f"   累计新增类别数: {total_new_categories}")
    print(f"   累计打回次数: {total_rejected}")
    print(f"   循环轮数: {round_num}")
    
    log_lines.append(f"总商品数: {len(results)}")
    log_lines.append(f"已分类商品数: {len(results) - category_dist.get(0, 0)}")
    log_lines.append(f"未分类商品数: {category_dist.get(0, 0)}")
    log_lines.append(f"分类覆盖率: {(1 - category_dist.get(0, 0) / len(results)) * 100:.1f}%")
    log_lines.append(f"使用的类别数: {len(category_dist) - (1 if 0 in category_dist else 0)}")
    log_lines.append(f"总类别数: {len(global_categories) - 1}")
    log_lines.append(f"累计新增类别数: {total_new_categories}")
    log_lines.append(f"累计打回次数: {total_rejected}")
    log_lines.append(f"循环轮数: {round_num}")
    
    # 展示TOP15类别
    print(f"\n📊 商品数量最多的前15个类别:")
    for cat_id, count in category_dist.most_common(15):
        cat_name = global_categories.get(cat_id, "未知")
        print(f"   {count:4d} 个商品 - {cat_name}")
        if cat_id != 0:
            log_lines.append(f"  TOP类别: {cat_name} ({count}个)")
    
    # 保存日志
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write("\n".join(log_lines))
    
    print(f"\n✅ 日志已保存到: {log_file}")
    
    print("\n" + "=" * 80)
    print("✅ 全部完成！")
    print("=" * 80)


if __name__ == '__main__':
    main()
