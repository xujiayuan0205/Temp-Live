# -*- coding: utf-8 -*-
"""
直播口播文本预处理脚本
功能：读取explain.json → 本地LLM分类 → 生成DataFrame → 保存CSV
输出：每行包含日期、时间、五个类别（0/1）、原始文本
"""

import os
import sys

_CODES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _CODES_DIR)
from config import RAW_DATA_PATH, PROCESSED_DATA_PATH, EXTERNAL_MODELS_DIR

import pandas as pd
import numpy as np
import json
import time
import re
import copy
from datetime import datetime
from tqdm import tqdm
import torch
from transformers import AutoModel, AutoTokenizer

# ==================== 配置区域 ====================
# GLM-4-9B-Chat：将下载的模型放在 data/external_models/glm-4-9b-chat/
MODEL_PATH = os.path.join(EXTERNAL_MODELS_DIR, "glm-4-9b-chat")
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# 5大核心类别（已删除"无价值类"）
CATEGORY_HIERARCHY = {
    "核心指令": ["行动指令", "催单逼单", "库存提醒"],
    "产品相关": ["产品卖点", "产品对比", "使用指导", "场景营造"],
    "价格福利": ["价格促销", "福利活动"],
    "信任保障": ["物流保障", "售后保障", "口碑背书"],
    "互动衔接": ["开场互动", "日常互动", "答疑解惑", "过渡衔接"],
}

MAIN_CATEGORIES = list(CATEGORY_HIERARCHY.keys())
NUM_CATEGORIES = len(MAIN_CATEGORIES)

# ==================== 核心函数 ====================
def load_local_model(model_path: str, device: str = 'cuda'):
    """
    加载本地GLM-4-9B-Chat模型
    
    Returns:
        model, tokenizer
    """
    print(f"📦 加载模型: {model_path}")
    print(f"🖥️  使用设备: {device}")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16 if device == 'cuda' else torch.float32,
            device_map='auto' if device == 'cuda' else None
        )
        
        if device == 'cpu':
            model = model.to(device)
        model.eval()
        
        print("✅ 模型加载完成")
        return model, tokenizer
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        raise

def extract_json_from_text(text: str) -> dict:
    """
    从模型输出文本中提取分类结果
    
    Args:
        text: 模型生成的文本（可能是5个数字格式或JSON格式）
    
    Returns:
        解析后的字典，如果失败则返回全0字典
    """
    if not text or not text.strip():
        return {cat: 0 for cat in MAIN_CATEGORIES}
    
    # 方法0: 优先尝试提取5个连续数字格式（最快格式，无分隔符）
    # 格式：10010 或 1,0,0,1,0 或 1 0 0 1 0（兼容多种格式）
    try:
        # 先尝试提取连续5个0或1（无分隔符）
        continuous_match = re.search(r'[01]{5}', text)
        if continuous_match:
            numbers = list(continuous_match.group(0))
            values = [int(n) for n in numbers[:5]]
            result = {
                MAIN_CATEGORIES[0]: values[0],
                MAIN_CATEGORIES[1]: values[1],
                MAIN_CATEGORIES[2]: values[2],
                MAIN_CATEGORIES[3]: values[3],
                MAIN_CATEGORIES[4]: values[4],
            }
            return result
        
        # 如果没有连续5个，尝试提取所有0或1（兼容带分隔符的格式）
        numbers = re.findall(r'[01]', text)
        if len(numbers) >= 5:
            # 取前5个数字
            values = [int(n) for n in numbers[:5]]
            result = {
                MAIN_CATEGORIES[0]: values[0],
                MAIN_CATEGORIES[1]: values[1],
                MAIN_CATEGORIES[2]: values[2],
                MAIN_CATEGORIES[3]: values[3],
                MAIN_CATEGORIES[4]: values[4],
            }
            return result
    except:
        pass
    
    # 方法1: 尝试直接解析整个文本（如果就是JSON）
    try:
        result = json.loads(text.strip())
        if isinstance(result, dict) and any(cat in result for cat in MAIN_CATEGORIES):
            return result
    except:
        pass
    
    # 方法2: 尝试提取被```json```包裹的JSON
    try:
        json_block_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
        if json_block_match:
            json_str = json_block_match.group(1)
            result = json.loads(json_str)
            if isinstance(result, dict) and any(cat in result for cat in MAIN_CATEGORIES):
                return result
    except:
        pass
    
    # 方法3: 查找包含所有必需键的JSON对象（支持嵌套，更健壮）
    try:
        # 找到所有可能的JSON对象开始位置
        start_indices = [i for i, char in enumerate(text) if char == '{']
        for start_idx in start_indices:
            brace_count = 0
            for i in range(start_idx, len(text)):
                if text[i] == '{':
                    brace_count += 1
                elif text[i] == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        json_str = text[start_idx:i+1]
                        try:
                            result = json.loads(json_str)
                            if isinstance(result, dict) and any(cat in result for cat in MAIN_CATEGORIES):
                                return result
                        except:
                            pass
                        break
    except:
        pass
    
    # 方法4: 尝试提取所有可能的JSON对象（支持嵌套，使用递归匹配）
    try:
        # 找到所有可能的JSON对象开始位置，然后尝试匹配完整的JSON
        start_indices = [i for i, char in enumerate(text) if char == '{']
        for start_idx in start_indices:
            # 尝试匹配完整的JSON对象（支持嵌套）
            brace_count = 0
            in_string = False
            escape_next = False
            end_idx = -1
            
            for i in range(start_idx, len(text)):
                char = text[i]
                if escape_next:
                    escape_next = False
                    continue
                if char == '\\':
                    escape_next = True
                    continue
                if char == '"' and not escape_next:
                    in_string = not in_string
                if not in_string:
                    if char == '{':
                        brace_count += 1
                    elif char == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            end_idx = i
                            break
            
            if end_idx > start_idx:
                json_str = text[start_idx:end_idx+1]
                try:
                    result = json.loads(json_str)
                    if isinstance(result, dict) and any(cat in result for cat in MAIN_CATEGORIES):
                        return result
                except:
                    continue
    except:
        pass
    
    # 方法5: 如果都失败了，尝试从文本中提取数字（更宽松的模式）
    result = {}
    for cat in MAIN_CATEGORIES:
        # 查找类似 "核心指令": 1 或 "核心指令":1 或 核心指令: 1 的模式
        # 也支持中文冒号
        patterns = [
            rf'["\']?{re.escape(cat)}["\']?\s*[:：]\s*([01])',
            rf'{re.escape(cat)}\s*[:：]\s*([01])',
            rf'["\']?{re.escape(cat)}["\']?\s*=\s*([01])',  # 也支持 = 号
        ]
        found = False
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    result[cat] = int(match.group(1))
                    found = True
                    break
                except:
                    continue
        if not found:
            result[cat] = 0
    
    return result

def classify_single_text(text: str, model, tokenizer, device: str = 'cuda', 
                        verbose: bool = False) -> tuple:
    """
    使用本地GLM-4-9B-Chat模型对单条口播文本进行LLM分类（5大类）
    
    Args:
        text: 待分类的口播文本
        model: 加载的模型
        tokenizer: 分词器
        device: 设备
        verbose: 是否打印详细时间信息（已废弃，现在总是显示时间）
    
    Returns:
        tuple: (分类结果字典, 时间统计字典)
    """
    step_times = {}  # 记录各步骤时间
    total_start = time.time()
    
    # 使用完整的prompt（不精简输入，保持完整信息）
    subcategory_examples = "\n".join([
        f"- **{main_cat}**：包含 {', '.join(subs)}"
        for main_cat, subs in CATEGORY_HIERARCHY.items()
    ])
    
    prompt = f"""分析以下直播口播文本，判断它包含哪些大类的话术。

口播文本：{text}

类别说明：
{subcategory_examples}

判断规则：
- 只要文本中出现某大类的任意一个子类关键词，该大类标记为数字1
- 如果文本全是废话、口头禅、无意义重复，则所有类别标记为数字0

请直接输出5个连续数字（0或1），无分隔符，顺序为：核心指令,产品相关,价格福利,信任保障,互动衔接
例如：10010
只输出这5个数字，不要添加任何其他文字、标点符号或解释。"""
    
    try:
        # 由于transformers版本兼容性问题（standardize_cache_format错误），
        # 直接使用手动生成方法，避免使用model.generate()和chat方法
        # 手动构建输入，避免使用有问题的tokenizer API
        
        # Tokenize步骤
        tokenize_start = time.time()
        attention_mask = None
        try:
            tokens = tokenizer.tokenize(prompt)
            token_ids = tokenizer.convert_tokens_to_ids(tokens)
            inputs = torch.tensor([token_ids], dtype=torch.long).to(device)
            # 创建attention_mask（所有位置都是1，因为没有padding）
            attention_mask = torch.ones_like(inputs).to(device)
        except Exception as e1:
            # 方法2：如果tokenize失败，尝试直接使用encode（不传递return_tensors）
            try:
                token_ids = tokenizer.encode(prompt, add_special_tokens=True)
                inputs = torch.tensor([token_ids], dtype=torch.long).to(device)
                # 创建attention_mask
                attention_mask = torch.ones_like(inputs).to(device)
            except Exception as e2:
                # 方法3：最后尝试encode_plus，但设置padding=False
                try:
                    encoded = tokenizer.encode_plus(
                        prompt,
                        add_special_tokens=True,
                        return_tensors="pt",
                        padding=False,
                        truncation=False
                    )
                    inputs = encoded['input_ids'].to(device)
                    # 如果encode_plus返回了attention_mask，使用它；否则创建全1的mask
                    if 'attention_mask' in encoded:
                        attention_mask = encoded['attention_mask'].to(device)
                    else:
                        attention_mask = torch.ones_like(inputs).to(device)
                except Exception as e3:
                    raise Exception(f"所有tokenizer方法都失败: {e1}, {e2}, {e3}")
        step_times['tokenize'] = time.time() - tokenize_start
        step_times['input_tokens'] = inputs.shape[1]  # 记录输入token数量
        
        # 获取pad_token_id和eos_token_id
        pad_token_id = tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = tokenizer.eos_token_id
        if pad_token_id is None:
            pad_token_id = 0
        
        eos_token_id = tokenizer.eos_token_id
        if eos_token_id is None:
            eos_token_id = pad_token_id
        
        # 生成回复
        # 尝试使用缓存机制提升性能，如果失败则回退到无缓存方式
        generation_start = time.time()
        with torch.no_grad():
            generated_ids = inputs.clone()
            max_new_tokens = 15  # 5个连续数字格式只需5个token，减少到15步即可
            
            forward_times = []  # 记录每次前向传播的时间
            use_cache = True  # 尝试使用缓存
            cache_failed = False  # 标记缓存是否失败
            
            # 尝试使用缓存机制生成
            try:
                past_key_values = None
                for step in range(max_new_tokens):
                    forward_start = time.time()
                    
                    if use_cache and past_key_values is not None:
                        # 使用缓存：只传入最后一个token（加速）
                        try:
                            # 只传入新生成的token
                            new_token = generated_ids[:, -1:]
                            new_mask = torch.ones((1, 1), dtype=attention_mask.dtype, device=attention_mask.device) if attention_mask is not None else None
                            
                            # 记录输入token数量（用于调试）
                            input_token_count = new_token.shape[1]  # 应该是1
                            
                            # 尝试使用缓存
                            if new_mask is not None:
                                model_outputs = model(
                                    new_token,
                                    attention_mask=new_mask,
                                    past_key_values=past_key_values,
                                    use_cache=True
                                )
                            else:
                                model_outputs = model(
                                    new_token,
                                    past_key_values=past_key_values,
                                    use_cache=True
                                )
                            
                            # 更新缓存
                            if hasattr(model_outputs, 'past_key_values'):
                                past_key_values = model_outputs.past_key_values
                            elif isinstance(model_outputs, tuple) and len(model_outputs) > 1:
                                past_key_values = model_outputs[1] if len(model_outputs) > 1 else None
                            else:
                                # 如果无法获取缓存，回退到无缓存模式
                                use_cache = False
                                cache_failed = True
                                model_inputs = generated_ids
                                if attention_mask is not None:
                                    current_mask = torch.ones((1, generated_ids.shape[1]), 
                                                             dtype=attention_mask.dtype, 
                                                             device=attention_mask.device)
                                    model_outputs = model(model_inputs, attention_mask=current_mask)
                                else:
                                    model_outputs = model(model_inputs)
                        except (TypeError, AttributeError, RuntimeError) as cache_error:
                            # 缓存失败（可能是standardize_cache_format错误），回退到无缓存模式
                            if 'standardize_cache_format' in str(cache_error) or 'past_key_values' in str(cache_error):
                                use_cache = False
                                cache_failed = True
                                # 回退到完整序列
                                model_inputs = generated_ids
                                if attention_mask is not None:
                                    current_mask = torch.ones((1, generated_ids.shape[1]), 
                                                             dtype=attention_mask.dtype, 
                                                             device=attention_mask.device)
                                    model_outputs = model(model_inputs, attention_mask=current_mask)
                                else:
                                    model_outputs = model(model_inputs)
                            else:
                                raise
                    else:
                        # 第一次调用或缓存不可用：使用完整序列
                        model_inputs = generated_ids
                        input_token_count = generated_ids.shape[1]  # 完整序列长度
                        
                        if attention_mask is not None:
                            current_mask = torch.ones((1, generated_ids.shape[1]), 
                                                     dtype=attention_mask.dtype, 
                                                     device=attention_mask.device)
                            model_outputs = model(model_inputs, attention_mask=current_mask)
                        else:
                            model_outputs = model(model_inputs)
                        
                        # 尝试获取缓存（如果支持）
                        if use_cache:
                            if hasattr(model_outputs, 'past_key_values'):
                                past_key_values = model_outputs.past_key_values
                            elif isinstance(model_outputs, tuple) and len(model_outputs) > 1:
                                past_key_values = model_outputs[1]
                            else:
                                # 模型不支持缓存，禁用缓存
                                use_cache = False
                                cache_failed = True
                    
                    forward_time = time.time() - forward_start
                    forward_times.append(forward_time)
                    
                    # 记录每步的详细信息（用于分析）
                    if step == 0:
                        step_times['first_step_time'] = forward_time
                        step_times['first_step_tokens'] = input_token_count if 'input_token_count' in locals() else generated_ids.shape[1]
                    elif step == 1 and use_cache and past_key_values is not None:
                        step_times['second_step_time'] = forward_time
                        step_times['second_step_tokens'] = input_token_count if 'input_token_count' in locals() else generated_ids.shape[1]
                    
                    # 获取logits
                    if hasattr(model_outputs, 'logits'):
                        logits = model_outputs.logits[:, -1, :]
                    elif isinstance(model_outputs, tuple):
                        logits = model_outputs[0][:, -1, :]
                    else:
                        logits = model_outputs[:, -1, :]
                    
                    # 应用temperature（降低随机性，更确定性的输出）
                    logits = logits / 0.05
                    
                    # 选择下一个token（greedy decoding）
                    next_token_id = torch.argmax(logits, dim=-1).unsqueeze(-1)
                    
                    # 添加到生成的序列
                    generated_ids = torch.cat([generated_ids, next_token_id], dim=-1)
                    
                    # 如果生成了eos_token，停止
                    if next_token_id.item() == eos_token_id:
                        break
                    
                    # 提前停止：检查是否已有5个连续数字（从第4步开始，每2步检查一次）
                    if step > 4 and step % 2 == 0:
                        decoded = tokenizer.decode(generated_ids[0][inputs.shape[1]:], skip_special_tokens=True)
                        # 优先检查连续5个0或1（无分隔符格式，最快）
                        continuous_match = re.search(r'[01]{5}', decoded)
                        if continuous_match:
                            try:
                                numbers = list(continuous_match.group(0))
                                values = [int(n) for n in numbers[:5]]
                                if all(v in [0, 1] for v in values):
                                    break  # 已有5个连续有效数字，提前停止
                            except:
                                pass
                        else:
                            # 兼容带分隔符的格式
                            numbers = re.findall(r'[01]', decoded)
                            if len(numbers) >= 5:
                                try:
                                    values = [int(n) for n in numbers[:5]]
                                    if all(v in [0, 1] for v in values):
                                        break  # 已有5个有效数字，提前停止
                                except:
                                    pass
                    
                    # 如果生成了足够的token（提前停止，避免太长）
                    if step >= 15 and next_token_id.item() in [tokenizer.eos_token_id, tokenizer.pad_token_id]:
                        break
                
                outputs = generated_ids
                step_times['generation'] = time.time() - generation_start
                step_times['generation_steps'] = len(forward_times)
                step_times['avg_forward_time'] = sum(forward_times) / len(forward_times) if forward_times else 0
                step_times['used_cache'] = use_cache and not cache_failed
                step_times['cache_failed'] = cache_failed
                
            except Exception as e:
                # 如果生成失败，返回输入（至少能解码出一些内容）
                print(f"❌ 生成失败: {str(e)[:100]}")
                outputs = inputs
                step_times['generation'] = time.time() - generation_start
                step_times['used_cache'] = False
                step_times['cache_failed'] = True
        
        # 解码输出（只取新生成的部分）
        decode_start = time.time()
        if outputs.shape[1] > inputs.shape[1]:
            generated_ids = outputs[0][inputs.shape[1]:]
            response_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        else:
            # 如果输出长度没有增加，说明可能出错了
            # 尝试解码整个输出，然后移除输入部分
            full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            input_text = tokenizer.decode(inputs[0], skip_special_tokens=True)
            if full_text.startswith(input_text):
                response_text = full_text[len(input_text):].strip()
            else:
                response_text = full_text
        step_times['decode'] = time.time() - decode_start
        
        # 提取JSON
        extract_start = time.time()
        result = extract_json_from_text(response_text)
        step_times['extract_json'] = time.time() - extract_start
        
        # 计算总时间
        step_times['total'] = time.time() - total_start
        
        # 确保包含所有5个类别
        final_result = {cat: result.get(cat, 0) for cat in MAIN_CATEGORIES}
        
        # 存储时间统计（用于后续分析）
        if not hasattr(classify_single_text, '_time_stats'):
            classify_single_text._time_stats = []
        classify_single_text._time_stats.append(step_times)
        
        # 返回结果和时间统计
        return final_result, step_times
        
    except Exception as e:
        print(f"❌ 模型推理失败: {e}")
        import traceback
        traceback.print_exc()
        error_step_times = {'total': time.time() - total_start, 'error': True, 'used_cache': False, 'cache_failed': True}
        return {cat: 0 for cat in MAIN_CATEGORIES}, error_step_times

def parse_timestamp(timestamp_str: str) -> tuple:
    """
    解析时间戳字符串，提取日期和时间
    
    输入：'2024-01-27 18:15'
    输出：('2024-01-27', '18:15')
    """
    try:
        dt = datetime.strptime(timestamp_str, '%Y-%m-%d %H:%M')
        date_str = dt.strftime('%Y-%m-%d')
        time_str = dt.strftime('%H:%M')
        return date_str, time_str
    except Exception as e:
        print(f"⚠️ 时间戳解析失败: {timestamp_str}, 错误: {e}")
        return timestamp_str.split(' ')[0] if ' ' in timestamp_str else timestamp_str, '00:00'

def process_explain_json(explain_json_path: str, model, tokenizer, 
                         output_dir: str, batch_size: int = 100, 
                         device: str = 'cuda') -> pd.DataFrame:
    """
    处理explain.json文件，生成分类结果DataFrame
    
    Args:
        explain_json_path: explain.json文件路径
        model: 加载的模型
        tokenizer: 分词器
        output_dir: 输出目录
        batch_size: 每批处理的记录数（用于进度显示）
        device: 设备
    
    Returns:
        DataFrame: 包含日期、时间、5个类别、原始文本
    """
    file_read_start = time.time()
    print(f"📖 读取文件: {explain_json_path}")
    with open(explain_json_path, 'r', encoding='utf-8') as f:
        explain_data = json.load(f)
    file_read_time = time.time() - file_read_start
    
    total_records = len(explain_data)
    print(f"📊 总记录数: {total_records}")
    print(f"⏱️  文件读取耗时: {file_read_time:.3f}s")
    
    # 准备结果列表
    results = []
    
    # 处理每条记录
    process_start = time.time()
    print(f"\n🚀 开始处理...")
    
    # 重置时间统计
    if hasattr(classify_single_text, '_time_stats'):
        classify_single_text._time_stats = []
    
    batch_times = []  # 记录每批次的处理时间
    
    for idx, (timestamp_str, text) in enumerate(explain_data.items()):
        batch_start = time.time() if idx % batch_size == 0 else None
        
        # 解析时间戳
        date_str, time_str = parse_timestamp(timestamp_str)
        
        # 分类（返回分类结果和时间统计）
        classification, step_times = classify_single_text(text, model, tokenizer, device)
        
        # 构建结果行
        row = {
            '日期': date_str,
            '时间': time_str,
            '核心指令': classification['核心指令'],
            '产品相关': classification['产品相关'],
            '价格福利': classification['价格福利'],
            '信任保障': classification['信任保障'],
            '互动衔接': classification['互动衔接'],
            '原始文本': text
        }
        results.append(row)
        
        # 进度显示（每批次显示时间和统计）
        if (idx + 1) % batch_size == 0:
            batch_time = time.time() - batch_start if batch_start else 0
            batch_times.append(batch_time)
            elapsed = time.time() - process_start
            avg_time_per_record = elapsed / (idx + 1)
            remaining_records = total_records - (idx + 1)
            estimated_remaining = avg_time_per_record * remaining_records
            
            print(f"\n📊 批次统计: 已处理 {idx + 1}/{total_records} ({100*(idx+1)/total_records:.1f}%)")
            print(f"  ⏱️  本批次耗时: {batch_time:.2f}s | "
                  f"平均每条: {avg_time_per_record:.3f}s | "
                  f"预计剩余: {estimated_remaining/60:.1f}分钟")
    
    process_time = time.time() - process_start
    
    # 构建DataFrame
    df_build_start = time.time()
    df = pd.DataFrame(results)
    df_build_time = time.time() - df_build_start
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存CSV
    save_start = time.time()
    output_path = os.path.join(output_dir, 'livestream_text_classified.csv')
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    save_time = time.time() - save_start
    
    # 打印详细时间统计
    print(f"\n{'='*70}")
    print(f"✅ 处理完成！")
    print(f"{'='*70}")
    print(f"📁 输出文件: {output_path}")
    print(f"📊 DataFrame形状: {df.shape}")
    
    # 时间统计
    print(f"\n⏱️  时间统计:")
    print(f"  文件读取: {file_read_time:.3f}s")
    print(f"  数据处理: {process_time:.2f}s ({process_time/60:.1f}分钟)")
    print(f"  DataFrame构建: {df_build_time:.3f}s")
    print(f"  文件保存: {save_time:.3f}s")
    print(f"  总耗时: {file_read_time + process_time + df_build_time + save_time:.2f}s "
          f"({(file_read_time + process_time + df_build_time + save_time)/60:.1f}分钟)")
    
    # 单条记录的平均时间统计
    if hasattr(classify_single_text, '_time_stats') and classify_single_text._time_stats:
        time_stats = classify_single_text._time_stats
        avg_tokenize = sum(s.get('tokenize', 0) for s in time_stats) / len(time_stats)
        avg_generation = sum(s.get('generation', 0) for s in time_stats) / len(time_stats)
        avg_decode = sum(s.get('decode', 0) for s in time_stats) / len(time_stats)
        avg_extract = sum(s.get('extract_json', 0) for s in time_stats) / len(time_stats)
        avg_total = sum(s.get('total', 0) for s in time_stats) / len(time_stats)
        avg_steps = sum(s.get('generation_steps', 0) for s in time_stats) / len(time_stats)
        avg_forward = sum(s.get('avg_forward_time', 0) for s in time_stats) / len(time_stats)
        
        print(f"\n📈 单条记录平均耗时:")
        print(f"  Tokenize: {avg_tokenize*1000:.1f}ms")
        print(f"  Generation: {avg_generation:.3f}s ({avg_steps:.1f}步, 平均每步{avg_forward*1000:.1f}ms)")
        print(f"  Decode: {avg_decode*1000:.1f}ms")
        print(f"  Extract JSON: {avg_extract*1000:.1f}ms")
        print(f"  总计: {avg_total:.3f}s")
    
    print(f"\n📈 类别统计:")
    for cat in MAIN_CATEGORIES:
        count = df[cat].sum()
        pct = 100 * count / len(df)
        print(f"   {cat}: {count} ({pct:.1f}%)")
    
    return df


# ==================== 主程序 ====================
if __name__ == "__main__":
    # 配置路径：explain.json 放 data/raw/，输出 CSV 写 data/processed/
    EXPLAIN_JSON_PATH = os.path.join(RAW_DATA_PATH, "explain.json")
    OUTPUT_DIR = PROCESSED_DATA_PATH
    
    print("=" * 70)
    print("🚀 直播口播文本预处理（使用本地GLM-4-9B-Chat模型）")
    print("=" * 70)
    print(f"✅ 模型路径: {MODEL_PATH}")
    print(f"✅ 设备: {DEVICE}")
    print(f"✅ 类别数量: {NUM_CATEGORIES}大类")
    print("=" * 70)
    
    # 加载本地模型
    model_load_start = time.time()
    model, tokenizer = load_local_model(MODEL_PATH, DEVICE)
    model_load_time = time.time() - model_load_start
    print(f"⏱️  模型加载耗时: {model_load_time:.2f}s ({model_load_time/60:.1f}分钟)")
    
    print("\n" + "=" * 70)
    
    # 处理explain.json
    df = process_explain_json(
        explain_json_path=EXPLAIN_JSON_PATH,
        model=model,
        tokenizer=tokenizer,
        output_dir=OUTPUT_DIR,
        batch_size=100,  # 每100条显示一次进度
        device=DEVICE
    )
    
    print("\n" + "=" * 70)
    print("📋 DataFrame预览（前5行）")
    print("=" * 70)
    print(df.head())
    
    print("\n✅ 处理完成！CSV文件已保存到:", OUTPUT_DIR)