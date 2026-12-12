#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import hashlib
import numpy as np
import argparse
import datetime  # 💡 新增：时间戳模块

def get_file_md5(filepath):
    """计算文件的真实 MD5 散列值"""
    with open(filepath, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

def main(args):
    dataset_name = args.dataset
    num_forget_bundles = args.num_bundles
    
    train_file = os.path.join(args.data_dir, dataset_name, "user_bundle_train.txt")
    assert os.path.exists(train_file), f"🚨 [数据缺失] 找不到训练集文件: {train_file}"
        
    pairs = []
    with open(train_file, 'r') as f:
        for line in f:
            u, b = line.strip().split('\t')
            pairs.append([int(u), int(b)])
            
    pairs = np.array(pairs)
    unique_bundles = np.unique(pairs[:, 1])
    total_bundles_in_train = len(unique_bundles)
    
    GLOBAL_SEED = 2026
    np.random.seed(GLOBAL_SEED)
    
    forget_bundles = np.random.choice(unique_bundles, num_forget_bundles, replace=False)
    forget_mask = np.isin(pairs[:, 1], forget_bundles)
    forget_pairs = pairs[forget_mask]
    retain_pairs = pairs[~forget_mask]
    
    save_dir = os.path.join(args.output_dir, dataset_name)
    os.makedirs(save_dir, exist_ok=True)
    
    train_p_npy = os.path.join(save_dir, "train_p.npy")
    train_minus_p_npy = os.path.join(save_dir, "train_minus_p.npy")
    
    np.save(train_p_npy, forget_pairs)
    np.save(train_minus_p_npy, retain_pairs)
    np.save(os.path.join(save_dir, "forget_bundles.npy"), forget_bundles)
    
    np.savetxt(os.path.join(save_dir, "train_p.txt"), forget_pairs, fmt='%d\t%d')
    np.savetxt(os.path.join(save_dir, "train_minus_p.txt"), retain_pairs, fmt='%d\t%d')
    
    forget_ratio = (len(forget_pairs) / len(pairs)) * 100
    
    # 💡 追加时间戳
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    stats = {
        "dataset": dataset_name,
        "seed": GLOBAL_SEED,
        "num_bundles": int(num_forget_bundles),
        "forget_interactions": int(len(forget_pairs)),
        "retain_interactions": int(len(retain_pairs)),
        "forget_ratio_percent": float(round(forget_ratio, 2)),
        "md5_retain": get_file_md5(train_minus_p_npy),
        "md5_forget": get_file_md5(train_p_npy),
        "timestamp": current_time, 
        "generator": "generate_normal_unlearn.py"
    }
    
    with open(os.path.join(save_dir, "forget_config.json"), "w") as f:
        json.dump(stats, f, indent=4)
        
    print(f"\n✅ 隔离区构建完毕! Metadata 已写入 -> {save_dir}/forget_config.json\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Standard Unlearning Targets")
    parser.add_argument("--data-dir", default="./datasets")
    parser.add_argument("--output-dir", default="./unlearn_data")
    parser.add_argument('-d', '--dataset', type=str, default='Youshu', help="Dataset name")
    parser.add_argument('-n', '--num_bundles', type=int, default=50, help="Target bundles amount")
    args = parser.parse_args()
    main(args)