#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import scipy.sparse as sp
from torch.utils.data import DataLoader, TensorDataset
import setproctitle

# 💡 BGCN 环境核心依赖
import dataset
from model import BGCN, BGCN_Info
from config import CONFIG

def _get_global_embeddings(model):
    u_emb, b_emb = model.get_all_embeddings()
    if isinstance(u_emb, (list, tuple)):
        u_emb = torch.stack(u_emb, dim=1).mean(dim=1)
    if isinstance(b_emb, (list, tuple)):
        b_emb = torch.stack(b_emb, dim=1).mean(dim=1)
    return u_emb, b_emb

def safe_batch_forward(model, u, b):
    u_in = u.unsqueeze(1) if u.dim() == 1 else u
    b_in = b.unsqueeze(1) if b.dim() == 1 else b

    res = model(u_in, b_in)

    if isinstance(res, tuple):
        scores = res[0]
    else:
        scores = res
        
    return scores.squeeze()

def main(args):
    dataset_name = args.dataset
    if dataset_name not in CONFIG:
        raise ValueError(f"🚨 致命错误：在 config.py 中未找到数据集 {dataset_name} 的配置！")
        
    current_conf = CONFIG[dataset_name]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    SEED = 2026
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    mode_str = "Normal Unlearning (Teacher)"
    setproctitle.setproctitle(f"IFRU_{args.model}_{dataset_name}")
    print(f"🚀 初始化 IFRU Baseline (Computational Graph Edition) | Model: {args.model} | Mode: {mode_str}")

    bundle_train_data, bundle_test_data, item_data, assist_data = \
        dataset.get_dataset(current_conf, task=current_conf['eval_task'])
        
    orig_ub_graph = bundle_train_data.ground_truth_u_b 
    ui_graph = item_data.ground_truth_u_i      
    bi_graph = assist_data.ground_truth_b_i
    
    num_users = bundle_train_data.num_users
    num_bundles = bundle_train_data.num_bundles
    embed_dim = current_conf.get('embedding_size', 64)
    num_layers = current_conf.get('num_layers', 2)

    unlearn_path = f"./unlearn_data/{dataset_name}/train_p.npy"
    base_model_path = f"./final_weights/Teacher_{args.model}_{dataset_name}_Full.pth"
    save_path = f"./final_weights/IFRU_Baseline_{dataset_name}_{args.model}.pth"

    if not os.path.exists(unlearn_path):
        raise FileNotFoundError(f"🚨 找不到目标遗忘文件: {unlearn_path}")

    forget_pairs = np.load(unlearn_path)
    
    clean_u_b_lil = orig_ub_graph.tolil()
    for u, b in forget_pairs:
        clean_u_b_lil[int(u), int(b)] = 0.0
    clean_ub_graph = clean_u_b_lil.tocsr()

    def build_model():
        info = BGCN_Info(embed_dim, current_conf['decays'][0], current_conf['message_dropouts'][0], current_conf['node_dropouts'][0], num_layers)
        return BGCN(info, assist_data, [clean_ub_graph, ui_graph, bi_graph], device).to(device)

    learner_model = build_model()
    ckpt = torch.load(base_model_path, map_location=device)
    if 'model_state_dict' in ckpt:
        learner_model.load_state_dict(ckpt['model_state_dict'], strict=False)
    else:
        learner_model.load_state_dict(ckpt, strict=False)
    
    teacher_model = build_model()
    if 'model_state_dict' in ckpt:
        teacher_model.load_state_dict(ckpt['model_state_dict'], strict=False)
    else:
        teacher_model.load_state_dict(ckpt, strict=False)
        
    teacher_model.eval()
    for param in teacher_model.parameters():
        param.requires_grad = False
    
    blacklist = ['item', 'assist']
    for name, param in learner_model.named_parameters():
        if any(k in name.lower() for k in blacklist):
            param.requires_grad = False
        else:
            param.requires_grad = True
            
    learner_model.train()
    for m in learner_model.modules():
        if isinstance(m, nn.Dropout): m.p = 0.0
        elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm)): m.eval()

    u_f_arr = forget_pairs[:, 0].astype(np.int64)
    b_unhealthy_arr = forget_pairs[:, 1].astype(np.int64)
    b_hard_neg_arr = np.random.randint(0, num_bundles, size=len(u_f_arr)) 
    b_retain_arr = np.zeros_like(u_f_arr)
    
    for i, u in enumerate(u_f_arr):
        pos_items = clean_ub_graph.indices[clean_ub_graph.indptr[u]:clean_ub_graph.indptr[u+1]]
        if len(pos_items) > 0:
            b_retain_arr[i] = np.random.choice(pos_items)
        else:
            b_retain_arr[i] = 0

    forget_loader = DataLoader(
        TensorDataset(
            torch.LongTensor(u_f_arr), 
            torch.LongTensor(b_unhealthy_arr), 
            torch.LongTensor(b_hard_neg_arr),
            torch.LongTensor(b_retain_arr)
        ), 
        batch_size=1024, shuffle=True
    )

    param_backups = {}
    for name, param in learner_model.named_parameters():
        if param.requires_grad:
            param_backups[name] = param.data.clone()

    u_f_diag, b_unhealthy_diag, _, _ = next(iter(forget_loader))
    u_f_diag, b_unhealthy_diag = u_f_diag.to(device), b_unhealthy_diag.to(device)
    
    learner_model.eval()
    with torch.no_grad():
        scores_old = safe_batch_forward(learner_model, u_f_diag, b_unhealthy_diag)
    learner_model.train()

    learner_model.zero_grad()
    total_inv_loss, total_retain_loss = 0.0, 0.0
    
    for u_f, b_unhealthy, b_hard_neg, b_retain in forget_loader:
        u_f = u_f.to(device)
        b_unhealthy = b_unhealthy.to(device)
        b_hard_neg = b_hard_neg.to(device) 
        b_retain = b_retain.to(device)

        with torch.no_grad():
            teacher_retain_scores = safe_batch_forward(teacher_model, u_f, b_retain)

        with torch.enable_grad():
            pos_scores = safe_batch_forward(learner_model, u_f, b_unhealthy)
            neg_scores = safe_batch_forward(learner_model, u_f, b_hard_neg)
            learner_retain_scores = safe_batch_forward(learner_model, u_f, b_retain)

        inv_loss_bpr = torch.mean(F.logsigmoid(pos_scores - neg_scores)) * (len(u_f) / len(forget_pairs))
        retain_loss = args.alpha_retain * F.mse_loss(learner_retain_scores, teacher_retain_scores)
        
        loss = inv_loss_bpr + retain_loss
        loss.backward()
        
        total_inv_loss += inv_loss_bpr.item()
        total_retain_loss += retain_loss.item()

    torch.nn.utils.clip_grad_norm_([p for p in learner_model.parameters() if p.requires_grad], max_norm=1.0)
    
    with torch.no_grad():
        for name, param in learner_model.named_parameters():
            if param.requires_grad and param.grad is not None:
                grad = param.grad.coalesce().to_dense() if param.grad.is_sparse else param.grad
                influence_update = (args.influence_lr / args.hessian_damping) * grad
                l2_penalty = args.l2_reg * param.data * args.influence_lr
                param.data = param.data - influence_update + l2_penalty

    print("\n📊 [诊断 ①] 核心参数空间物理更新位移 (L2 Parameter Shift):")
    for name, param in learner_model.named_parameters():
        if param.requires_grad:
            p_diff = torch.norm(param.data - param_backups[name]).item()
            print(f"   [Weight Delta] {name:<35}: {p_diff:.6f}")

    print("\n📊 [诊断 ②] 拓扑流形流失率分析 (GCN Layer Smoothing Analysis):")
    learner_model.eval()
    with torch.no_grad():
        t_u_emb_old, t_b_emb_old = _get_global_embeddings(teacher_model)
        t_u_emb_new, t_b_emb_new = _get_global_embeddings(learner_model)
        
        raw_u_diff = 0.0
        if 'user_embedding.weight' in param_backups and hasattr(learner_model, 'user_embedding'):
            raw_u_diff = torch.norm(learner_model.user_embedding.weight.data - param_backups['user_embedding.weight']).item()
            
        if raw_u_diff > 0:
            print(f"   [Micro Input ] 底层 User ID Feature 移动距离: {raw_u_diff:.6f}")
        
        macro_u_diff = torch.norm(t_u_emb_new - t_u_emb_old).item()
        macro_b_diff = torch.norm(t_b_emb_new - t_b_emb_old).item()
        print(f"   [Macro Output] 传播后 User Embedding 移动距离: {macro_u_diff:.6f}")
        print(f"   [Macro Output] 传播后 Bundle Embedding 移动距离: {macro_b_diff:.6f}")
        
        if raw_u_diff > 0:
            retention_rate = (macro_u_diff / raw_u_diff) * 100
            print(f"   [Signal Rate ] 遗忘信号通过图网络的保留率 (Output/Input): {retention_rate:.4f}%")
            
        user_cos = F.cosine_similarity(t_u_emb_new, t_u_emb_old, dim=1).mean().item()
        bundle_cos = F.cosine_similarity(t_b_emb_new, t_b_emb_old, dim=1).mean().item()
        print(f"   [Cos Sim     ] User: {user_cos:.6f} | Bundle: {bundle_cos:.6f}")

    print("\n📊 [诊断 ③] 决策边界冲击测试 (Prediction Score Shift):")
    with torch.no_grad():
        scores_new = safe_batch_forward(learner_model, u_f_diag, b_unhealthy_diag)
        score_delta = torch.abs(scores_new - scores_old).mean().item()
        print(f"   [Score Delta ] 忘记样本绝对评分变化均值: {score_delta:.8f}")
        print(f"   [Score Range ] 旧得分均值: {scores_old.mean().item():.4f} -> 新得分均值: {scores_new.mean().item():.4f}")
    print("="*90 + "\n")

    print(f"✅ IFRU 运行完成！Inv-BPR: {total_inv_loss:.4f}, Retain MSE: {total_retain_loss:.4f}")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(learner_model.state_dict(), save_path)
    print(f"🎉 IFRU 权重已保存至: {save_path}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--dataset', type=str, default="MealRec+H")
    parser.add_argument('-m', '--model', type=str, default="BGCN")
    
    parser.add_argument('--hessian_damping', type=float, default=5e-3)
    parser.add_argument('--influence_lr', type=float, default=0.2)
    parser.add_argument('--l2_reg', type=float, default=1e-4)
    parser.add_argument('--alpha_retain', type=float, default=0.5)
    args = parser.parse_args()
    main(args)