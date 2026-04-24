"""
诊断脚本：查找可用的场次数据
"""
import pickle
import os
import sys
from collections import Counter

_CODES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _CODES_DIR)
from config import DEFAULT_PROCESSED_PKL, DATA_DIR, RAW_DATA_PATH

# 加载 processed_data.pkl 查看 session_dir 格式
data_path = DEFAULT_PROCESSED_PKL

print(f"Loading {data_path}...")
print(f"File exists: {os.path.exists(data_path)}")

if not os.path.exists(data_path):
    print("ERROR: processed_data.pkl not found!")
    exit(1)

with open(data_path, 'rb') as f:
    data = pickle.load(f)

if isinstance(data, dict) and 'samples' in data:
    samples = data['samples']
else:
    samples = data

print(f"\nTotal samples: {len(samples)}")

# 统计 session_dir 的前缀
session_dirs = [s.get('session_dir', 'unknown') for s in samples]
unique_dirs = list(set(session_dirs))

print(f"\nUnique sessions: {len(unique_dirs)}")
print(f"\nFirst 10 session_dir values:")
for d in unique_dirs[:10]:
    exists = os.path.exists(d)
    print(f"  {d} (exists: {exists})")

# 统计目录前缀
prefixes = Counter()
for d in unique_dirs:
    if '/' in d:
        prefix = d.rsplit('/', 1)[0]
        prefixes[prefix] += 1

print(f"\nDirectory prefixes (top 10):")
for prefix, count in prefixes.most_common(10):
    exists = os.path.exists(prefix)
    print(f"  {prefix}: {count} sessions (exists: {exists})")

# 检查是否有存在的目录
existing_dirs = [d for d in unique_dirs if os.path.exists(d)]
print(f"\nExisting session directories: {len(existing_dirs)}")
if existing_dirs:
    print("Examples of existing dirs:")
    for d in existing_dirs[:5]:
        print(f"  {d}")
else:
    print("WARNING: None of the session directories exist!")
    print("\nPossible locations to check:")
    possible_paths = [
        os.path.join(DATA_DIR, 'raw_sessions'),
        os.path.join(RAW_DATA_PATH, 'sessions'),
        RAW_DATA_PATH,
    ]
    for p in possible_paths:
        if os.path.exists(p):
            print(f"  EXISTS: {p}")
            subdirs = os.listdir(p)[:5]
            print(f"    Contents: {subdirs}")
        else:
            print(f"  NOT FOUND: {p}")
