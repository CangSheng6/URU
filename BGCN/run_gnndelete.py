#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import scipy.sparse as sp
import os
import argparse
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import setproctitle
import random
import copy
from itertools import cycle

import dataset as bgcn_dataset
from model import BGCN, BGCN_Info
from config import CONFIG
from gferaser_model import GFERaserModule

def compute_normalized_laplacian(csr_mat):
    row_sum = np.array(csr_mat.sum(axis=1)).flatten()
    d_inv_sqrt = np.power(row_sum, -0.5, where=row_sum > 0)
    d_inv_sqrt[row_sum == 0] = 0.0
    d_mat_row = sp.diags(d_inv_sqrt)
    
    col_sum = np.array(csr_mat.sum(axis=0)).flatten()
    define_inv_sqrt = np.power(col_sum, -0.5, where=col_sum > 0)
    define_inv_sqrt[col_sum == 0] = 0.0
    d_mat_col = sp.diags(define_inv_sqrt)
    return d_mat_row.dot(csr_mat).dot(d_mat_col)

def convert_csr_to_sparse_tensor(csr_mat):
    coo = csr_mat.tocoo()
    indices = torch.LongTensor(np.vstack((coo.row, coo.col)))
    values = torch.FloatTensor(coo.data)
    shape = torch.Size(coo.shape)
    return torch.sparse_coo_tensor(indices, values, shape)

def strict_candidate_sampling(users, num_bundles, interaction_matrix, K=50):
    users_np = users.cpu().numpy()
    candidates = np.zeros((len(users_np), K), dtype=np.int64)
    for i, u in enumerate(users_np):
        pos_items = interaction_matrix.indices[interaction_matrix.indptr[u]:interaction_matrix.indptr[u+1]]
        count = 0
        while count < K:
            neg = np.random.randint(0, num_bundles)
            if neg not in pos_items:
                candidates[i, count] = neg
                count += 1
    return torch.LongTensor(candidates)

def main(args):
    dataset_name = args.dataset
    if dataset_name not in CONFIG:
        raise ValueError(f"🚨 错误：未找到 {dataset_name} 的配置！")
        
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
    setproctitle.setproctitle(f"GNNDelete_{dataset_name}_BGCN_{'Normal'}")
    print(f"🚀 初始化顶会级 Baseline: Adapted GNNDelete on BGCN | Mode: {mode_str}...")

    bundle_train_data, bundle_test_data, item_data, assist_data = \
        bgcn_dataset.get_dataset(current_conf, task=current_conf['eval_task'])
        
    num_users = bundle_train_data.num_users
    num_bundles = bundle_train_data.num_bundles
    
    orig_ub_graph = bundle_train_data.ground_truth_u_b 
    ui_graph = item_data.ground_truth_u_i      
    bi_graph = assist_data.ground_truth_b_i

    embed_dim = current_conf.get('embedding_size', 64)
    num_layers = current_conf.get('num_layers', 2)

    unlearn_path = f"./unlearn_data/{dataset_name}/train_p.npy"
    base_model_path = f"./final_weights/Teacher_BGCN_{dataset_name}_Full.pth"
    save_filename = f"GNNDelete_Baseline_{dataset_name}_BGCN.pth"

    if not os.path.exists(unlearn_path):
        raise FileNotFoundError(f"🚨 找不到目标遗忘文件: {unlearn_path}")

    forget_pairs = np.load(unlearn_path)

    print(f"📡 正在提取底座锚点嵌入 (Base Model: {base_model_path})...")
    
    info = BGCN_Info(embed_dim, current_conf['decays'][0], current_conf['message_dropouts'][0], current_conf['node_dropouts'][0], num_layers)
    learner_model = BGCN(info, assist_data, [orig_ub_graph, ui_graph, bi_graph], device).to(device)
    
    checkpoint = torch.load(base_model_path, map_location=device)
    if "model_state_dict" in checkpoint:
        learner_model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    else:
        learner_model.load_state_dict(checkpoint, strict=False)
    learner_model.eval()

    with torch.no_grad():
        if hasattr(learner_model, 'get_all_embeddings'):
            orig_u_emb, orig_b_emb = learner_model.get_all_embeddings()
        else:
            raise RuntimeError("BGCN 未提供 get_all_embeddings() 接口！")
            
        orig_u_emb = orig_u_emb.clone().detach()
        orig_b_emb = orig_b_emb.clone().detach()
            
        orig_u_emb.requires_grad = False
        orig_b_emb.requires_grad = False

    print("🧹 正在构建 Clean Graph (物理隔离靶点数据)...")
    clean_u_b_lil = orig_ub_graph.tolil()
    for u, b in forget_pairs:
        clean_u_b_lil[int(u), int(b)] = 0.0
    clean_ub_graph = clean_u_b_lil.tocsr()

    clean_edges = np.array(clean_u_b_lil.nonzero()).T
    train_loader = DataLoader(TensorDataset(torch.LongTensor(clean_edges[:, 0]), 
                                            torch.LongTensor(clean_edges[:, 1])), 
                              batch_size=1024, shuffle=True)
    
    forget_loader = DataLoader(TensorDataset(torch.LongTensor(forget_pairs[:, 0]), 
                                             torch.LongTensor(forget_pairs[:, 1])), 
                               batch_size=1024, shuffle=True)

    filter_module = GFERaserModule(dim=embed_dim).to(device)

    for name, param in filter_module.named_parameters():
        if 'weight' in name and param.dim() > 1:
            torch.nn.init.xavier_uniform_(param)
        elif 'bias' in name:
            torch.nn.init.zeros_(param)

    optimizer = optim.Adam(filter_module.parameters(), lr=args.lr, weight_decay=1e-5)

    u_deg = np.asarray(clean_ub_graph.sum(axis=1)).flatten()
    b_deg = np.asarray(clean_ub_graph.sum(axis=0)).flatten()

    u_deg = (u_deg - u_deg.min()) / (u_deg.max() - u_deg.min() + 1e-8)
    b_deg = (b_deg - b_deg.min()) / (b_deg.max() - b_deg.min() + 1e-8)

    print("⚡ 正在预计算静态图流形上下文...")
    norm_lap_clean = compute_normalized_laplacian(clean_ub_graph)
    norm_clean_adj_tensor = convert_csr_to_sparse_tensor(norm_lap_clean).to(device)
    
    with torch.no_grad():
        u_ctx_static = torch.sparse.mm(norm_clean_adj_tensor, orig_b_emb)
        b_ctx_static = torch.sparse.mm(norm_clean_adj_tensor.t(), orig_u_emb)
        static_u_input = torch.cat([orig_u_emb, u_ctx_static], dim=1).detach()
        static_b_input = torch.cat([orig_b_emb, b_ctx_static], dim=1).detach()

    print(f"🌟 GNNDelete 启动: LR={args.lr}, λ_ngh={args.lambda_ngh}, λ_del={args.lambda_del}")

    best_loss = float('inf')
    best_epoch = -1
    best_state_dict = None
    patience_counter = 0

    for epoch in range(args.epochs):
        filter_module.train()
        total_bpr, total_ngh, total_del = 0, 0, 0
        forget_iter = cycle(forget_loader)

        for data in train_loader:
            optimizer.zero_grad()
            
            filt_u_emb, filt_b_emb, _ = filter_module(static_u_input, static_b_input)

            res_scale = current_conf.get("residual_scale", 0.12)
            final_u_emb = orig_u_emb + res_scale * filt_u_emb
            final_b_emb = orig_b_emb + res_scale * filt_b_emb

            users = data[0].to(device) 
            pos_bundles = data[1].to(device)
            neg_bundles = strict_candidate_sampling(users, num_bundles, clean_ub_graph, K=1).squeeze().to(device)
            
            u_e = final_u_emb[users]
            b_p = final_b_emb[pos_bundles]
            b_n = final_b_emb[neg_bundles]
            
            pos_scores = torch.sum(u_e * b_p, dim=1)
            neg_scores = torch.sum(u_e * b_n, dim=1)
            loss_bpr = -torch.mean(F.logsigmoid(pos_scores - neg_scores))

            loss_ngh = F.mse_loss(final_u_emb[users], orig_u_emb[users]) + \
                       F.mse_loss(final_b_emb[pos_bundles], orig_b_emb[pos_bundles])

            f_data = next(forget_iter)
            u_f, b_f = f_data[0].to(device), f_data[1].to(device)
            
            scores_del = torch.sum(final_u_emb[u_f] * final_b_emb[b_f], dim=1).unsqueeze(1) # [B, 1]
            
            candidate_b_f = strict_candidate_sampling(u_f, num_bundles, clean_ub_graph, K=50).to(device)
            scores_neg_f = torch.sum(final_u_emb[u_f].unsqueeze(1) * final_b_emb[candidate_b_f], dim=2) # [B, 50]
            
            loss_del = torch.mean(F.softplus(scores_del - scores_neg_f + args.margin))

            total_loss = loss_bpr + args.lambda_ngh * loss_ngh + args.lambda_del * loss_del
            total_loss.backward() 
            optimizer.step()
            
            total_bpr += loss_bpr.item()
            total_ngh += loss_ngh.item()
            total_del += loss_del.item()
        
        avg_bpr = total_bpr / len(train_loader)
        avg_ngh = total_ngh / len(train_loader)
        avg_del = total_del / len(train_loader)
        
        print(f"Epoch {epoch+1:02d} | BPR: {avg_bpr:.4f} | L_ngh(Local): {avg_ngh:.4f} | L_del(Margin): {avg_del:.4f}")

        current_metric = avg_bpr + args.lambda_del * avg_del + 0.1 * avg_ngh
        
        if current_metric < best_loss:
            best_loss = current_metric
            best_epoch = epoch
            best_state_dict = copy.deepcopy(filter_module.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= args.patience:
            print(f"\n🛑 触发早停! 最佳轮次锁定在第 {best_epoch+1} 轮。")
            break

    save_dir = "./final_weights"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, save_filename)
    torch.save(best_state_dict, save_path)
    print(f"\n✅ {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Top-Tier Adapted GNNDelete Baseline (BGCN)")
    parser.add_argument('-d', '--dataset', type=str, default='MealRec+H')
    
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--patience', type=int, default=20)
    
    parser.add_argument('--margin', type=float, default=0.5)
    parser.add_argument('--lambda_ngh', type=float, default=1.0)
    parser.add_argument('--lambda_del', type=float, default=1.0)

    args = parser.parse_args()
    main(args)