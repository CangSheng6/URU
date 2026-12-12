#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import scipy.sparse as sp
import os
import yaml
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
import time

from utility import Datasets
from models.MultiCBR import MultiCBR
from gferaser_model import GFERaserModule

def compute_fast_ranks(score_func, eval_pairs, batch_size=2048):
    eval_subset = eval_pairs[:50] if len(eval_pairs) > 50 else eval_pairs
    ranks = np.zeros(len(eval_subset)) 
    
    for i in range(0, len(eval_subset), batch_size):
        batch_pairs = eval_subset[i:i+batch_size]
        u_batch, b_batch = batch_pairs[:, 0], batch_pairs[:, 1]
        uniq_u, inverse_indices = np.unique(u_batch, return_inverse=True)
        if len(uniq_u) == 0: continue
        scores = score_func(uniq_u)
        target_scores = scores[inverse_indices, b_batch]
        batch_scores = scores[inverse_indices]
        batch_ranks = (batch_scores > target_scores.view(-1, 1)).sum(dim=1) + 1
        ranks[i:i+batch_size] = batch_ranks.cpu().numpy()
    return ranks

def compute_utility_metrics_fast(score_func, test_pairs, utility_mask_indices, num_bundles, top_k=20):
    unique_users = np.unique(test_pairs[:, 0])
    np.random.seed(2026) 
    sample_users = np.random.choice(unique_users, min(256, len(unique_users)), replace=False)
    
    ground_truth = {u:[] for u in sample_users}
    for u, b in test_pairs: 
        if u in ground_truth: ground_truth[u].append(b)
        
    recalls = []
    batch_size = 512
    mask_dict = {}
    for u, b in utility_mask_indices:
        if u in sample_users:
            if u not in mask_dict: mask_dict[u] = []
            mask_dict[u].append(b)

    for i in range(0, len(sample_users), batch_size):
        u_batch = sample_users[i:i+batch_size]
        scores = score_func(u_batch)
        for j, u in enumerate(u_batch):
            if u in mask_dict: scores[j, mask_dict[u]] = -float('inf')
        for j, user_idx in enumerate(u_batch):
            pos_bundles = ground_truth[user_idx]
            if not pos_bundles: continue
            _, top_indices = torch.topk(scores[j], top_k)
            top_indices = top_indices.cpu().numpy()
            recalls.append(np.isin(top_indices, pos_bundles).sum() / len(pos_bundles))
    return np.mean(recalls) if recalls else 0.0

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
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    SEED = 2026
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    mode_str = "Normal Unlearning (Teacher)"
    setproctitle.setproctitle(f"GNNDelete_{dataset_name}_MultiCBR_{'Normal'}")
    print(f"🚀 初始化顶会级 Baseline: Adapted GNNDelete on MultiCBR | Mode: {mode_str}...")

    conf = yaml.safe_load(open("./config.yaml"))[dataset_name]
    conf["dataset"] = dataset_name
    conf["model"] = "MultiCBR"
    conf["device"] = device
    
    dataset_orig = Datasets(conf)
    
    conf["num_users"] = dataset_orig.num_users
    conf["num_bundles"] = dataset_orig.num_bundles
    conf["num_items"] = dataset_orig.num_items
    num_bundles = dataset_orig.num_bundles

    conf["embedding_size"] = conf["embedding_sizes"][0]
    conf["l2_reg"] = conf["l2_regs"][0]
    conf["num_layers"] = conf["num_layerss"][0]
    conf["UB_ratio"] = conf["UB_ratios"][0]
    conf["UI_ratio"] = conf["UI_ratios"][0]
    conf["BI_ratio"] = conf["BI_ratios"][0]
    conf["c_lambda"] = conf["c_lambdas"][0]
    conf["c_temp"] = conf["c_temps"][0]

    unlearn_path = f"./unlearn_data/{dataset_name}/train_p.npy"
    base_model_path = f"./final_weights/Teacher_MultiCBR_{dataset_name}_Full.pth"
    save_filename = f"GNNDelete_Baseline_{dataset_name}_MultiCBR.pth"

    if not os.path.exists(unlearn_path):
        raise FileNotFoundError(f"🚨 找不到目标遗忘文件: {unlearn_path}")

    forget_pairs = np.load(unlearn_path)

    base_unlearn_dir = f"./unlearn_data/{dataset_name}"

    train_minus_p = np.load(f"{base_unlearn_dir}/train_minus_p.npy")
    forget_bundles = np.load(f"{base_unlearn_dir}/forget_bundles.npy")
        
    test_pairs, _ = dataset_orig.get_ub("test")
    test_pairs = np.array(test_pairs)
    test_forget_mask = np.isin(test_pairs[:, 1], forget_bundles)
    test_minus_p = test_pairs[~test_forget_mask]
    utility_mask_indices = np.vstack([train_minus_p, forget_pairs])

    print(f"📡 正在提取底座锚点嵌入 (Base Model: {base_model_path})...")
    learner_model = MultiCBR(conf, dataset_orig.graphs).to(device)
    
    checkpoint = torch.load(base_model_path, map_location=device)
    if "model_state_dict" in checkpoint:
        learner_model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    else:
        learner_model.load_state_dict(checkpoint, strict=False)
    learner_model.eval()

    with torch.no_grad():
        rs = learner_model.get_multi_modal_representations(test=True)
        users_feature, bundles_feature = rs[0], rs[1]
        
        if isinstance(users_feature, list):
            orig_u_emb = torch.stack(users_feature, dim=1).mean(dim=1).clone().detach()
            orig_b_emb = torch.stack(bundles_feature, dim=1).mean(dim=1).clone().detach()
        else:
            orig_u_emb = users_feature.clone().detach()
            orig_b_emb = bundles_feature.clone().detach()
            
        orig_u_emb.requires_grad = False
        orig_b_emb.requires_grad = False

    print("🧹 正在构建 Clean Graph...")
    orig_ub_graph, ui_graph, bi_graph = dataset_orig.graphs
    clean_u_b_lil = orig_ub_graph.tolil()
    for u, b in forget_pairs:
        clean_u_b_lil[int(u), int(b)] = 0.0
    clean_ub_graph = clean_u_b_lil.tocsr()

    clean_edges = np.array(clean_u_b_lil.nonzero()).T

    num_workers_config = 4 if os.name != 'nt' else 0
    train_loader = DataLoader(TensorDataset(torch.LongTensor(clean_edges[:, 0]), 
                                            torch.LongTensor(clean_edges[:, 1])), 
                              batch_size=1024, shuffle=True,
                              num_workers=num_workers_config, pin_memory=True, 
                              persistent_workers=True if num_workers_config > 0 else False)
    
    forget_loader = DataLoader(TensorDataset(torch.LongTensor(forget_pairs[:, 0]), 
                                             torch.LongTensor(forget_pairs[:, 1])), 
                               batch_size=1024, shuffle=True,
                               num_workers=num_workers_config, pin_memory=True, 
                               persistent_workers=True if num_workers_config > 0 else False)

    filter_module = GFERaserModule(dim=conf["embedding_size"]).to(device)

    for name, param in filter_module.named_parameters():
        if 'weight' in name and param.dim() > 1:
            torch.nn.init.xavier_uniform_(param)
        elif 'bias' in name:
            torch.nn.init.zeros_(param)

    optimizer = optim.Adam(filter_module.parameters(), lr=args.lr, weight_decay=1e-5)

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

    gnn_epochs, gnn_recalls, gnn_ranks = [], [], []

    start_time = time.time()
    
    for epoch in range(args.epochs):
        filter_module.train()
        total_bpr, total_ngh, total_del = 0, 0, 0
        forget_iter = cycle(forget_loader)

        for data in train_loader:
            optimizer.zero_grad()
            
            filt_u_emb, filt_b_emb, _ = filter_module(static_u_input, static_b_input)

            res_scale = conf.get("residual_scale", 0.12)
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

        if (epoch + 1) % 10 == 0 or epoch == 0:
            filter_module.eval()
            with torch.no_grad():
                f_u_eval, f_b_eval, _ = filter_module(static_u_input, static_b_input)
                res_scale = conf.get("residual_scale", 0.12)
                final_u = F.normalize(orig_u_emb + res_scale * f_u_eval, p=2, dim=1) 
                final_b = F.normalize(orig_b_emb + res_scale * f_b_eval, p=2, dim=1)
                
                def eval_score_func(u_tensor): return torch.matmul(final_u[u_tensor], final_b.T)

                avg_ep_rank = np.mean(compute_fast_ranks(eval_score_func, forget_pairs))
                ep_recall = compute_utility_metrics_fast(eval_score_func, test_minus_p, utility_mask_indices, num_bundles)
                
                gnn_epochs.append(epoch + 1)
                gnn_recalls.append(round(ep_recall, 4))
                gnn_ranks.append(round(avg_ep_rank, 1))
                print(f"  👉 [探针反馈] Recall@20: {ep_recall:.4f} | Target Rank: {avg_ep_rank:.1f}")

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

    print("\n" + "🔥"*25)
    print(f"gnn_epochs = {gnn_epochs}")
    print(f"gnn_recall = {gnn_recalls}")
    print(f"gnn_rank = {gnn_ranks}")
    print("🔥"*25 + "\n")

    end_time = time.time()
    total_time_seconds = end_time - start_time
    total_time_minutes = total_time_seconds / 60
    
    peak_memory_gb = 0.0
    if torch.cuda.is_available():
        peak_memory_gb = torch.cuda.max_memory_allocated(device=device) / (1024 ** 3)

    trainable_params = sum(p.numel() for p in filter_module.parameters() if p.requires_grad)

    print("="*60)
    print(f" ⚙️ 可训练参数量 (Trainable Params) : {trainable_params / 1e6:.4f} M")
    print(f" 💾 峰值物理显存 (Peak GPU Memory)  : {peak_memory_gb:.2f} GB")
    print(f" ⏱️ 实际运行总耗时 (Wall-Clock Time): {total_time_minutes:.2f} 分钟 ({total_time_seconds:.2f} 秒)")
    print("="*60 + "\n")

    save_dir = "./final_weights"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, save_filename)
    torch.save(best_state_dict, save_path)
    print(f"\n✅ {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Top-Tier Adapted GNNDelete Baseline (MultiCBR)")
    parser.add_argument('-d', '--dataset', type=str, default='MealRec+H')
    
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--patience', type=int, default=20)
    
    parser.add_argument('--margin', type=float, default=0.5)
    parser.add_argument('--lambda_ngh', type=float, default=1.0)
    parser.add_argument('--lambda_del', type=float, default=1.0)

    args = parser.parse_args()
    main(args)