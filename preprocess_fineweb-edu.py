"""
预处理并分片 fineweb-edu 数据集中的 sample-10BT 部分
"""

import os
import multiprocessing as mp

import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

global_dir = 'F:/datasets'
local_dir = 'edu_fineweb10B'
shards_dir = 'shards'
remote_name = 'sample-10BT'
shard_size = int(1e8)  # 10B // 100M = 100 shards
n_processes = max(1, os.cpu_count() // 2)

# 在硬盘中创建数据存放文件夹
DATA_CACHE_DIR = os.path.join(global_dir, local_dir)
if not os.path.exists(DATA_CACHE_DIR):
    os.makedirs(DATA_CACHE_DIR)
    print(f'Path {DATA_CACHE_DIR} created')

# 初始化 tokenizer
enc = tiktoken.get_encoding('gpt2')
endoftext = enc._special_tokens['<|endoftext|>']  # 文本结束的特殊 token

def tokenize(doc):
    """ tokenize 指定文本并以 uint16 格式返回，
    因 2 ** 16 > gpt2 的 vocab_size (50257)"""
    tokens = [endoftext]
    tokens.extend(enc.encode_ordinary(doc['text']))
    tokens_np_uint16 = np.array(tokens).astype(np.uint16)
    return tokens_np_uint16

def write_datafile(filename, tokens_np):
    """ 将 tokens 写入二进制文件 """
    np.save(filename, tokens_np)
    print(f'File {filename} Finished')

# 创建分片文件保存路径
SHARDS_DIR = DATA_CACHE_DIR + '_' + shards_dir
if not os.path.exists(SHARDS_DIR):
    os.makedirs(SHARDS_DIR)
    print(f'Path {SHARDS_DIR} created')


if __name__ == '__main__':  # Windows 环境下需要将有关 multiprocessing 的代码写在 main 下
    # 下载数据集（手动解决...）
    # fw = load_dataset('HuggingFaceFW/fineweb-edu', name=remote_name, split='train')
    fw = load_dataset(DATA_CACHE_DIR, split='train')
    print(f'Dataset from {DATA_CACHE_DIR} is loaded')

    # tokenize 所有文档并分片写入二进制文档
    with mp.Pool(n_processes) as pool:
        shard_idx = 0
        all_tokens_np = np.empty((shard_size,), dtype=np.uint16)
        tokens_count = 0
        progress_bar = None
        for tokens in pool.imap(tokenize, fw, chunksize=16):
            # 判断当前文件剩余大小是否能够写入下一个 chunk
            if tokens_count + len(tokens) < shard_size:
                # 足够写入
                all_tokens_np[tokens_count:tokens_count + len(tokens)] = tokens
                tokens_count += len(tokens)
                # 更新进度条
                if progress_bar is None:
                    progress_bar = tqdm(total=shard_size, 
                                        unit='tokens',
                                        desc=f'Shard {shard_idx}')
                    print('\n')
                progress_bar.update(len(tokens))
            else:
                # 剩余容量不足
                split = 'val' if shard_idx == 0 else 'train'  # 第一个 shard 作为验证集
                filename = os.path.join(SHARDS_DIR, f'edufineweb_{split}_{shard_idx:04d}')
                # 写入剩余容量
                remainder = shard_size - tokens_count
                all_tokens_np[tokens_count:tokens_count + remainder] = tokens[:remainder]
                progress_bar.update(remainder)
                write_datafile(filename, all_tokens_np)
                # 向缓冲中写入未写入上一个文件的剩余部分
                tokens_count = len(tokens) - remainder
                all_tokens_np[:tokens_count] = tokens[remainder:]
                shard_idx += 1
                progress_bar = None
        
        # 写入多余部分
        if tokens_count > 0:
            split = 'val' if shard_idx == 0 else 'train'  # 第一个 shard 作为验证集
            filename = os.path.join(SHARDS_DIR, f'edufineweb_{split}_{shard_idx:04d}')
            write_datafile(filename, all_tokens_np[:tokens_count])
