#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import scipy.sparse as sp
import json
import os
import yaml
import argparse
import torch
import torch.nn as nn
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
from gferaser_model import GFERaserModule, info_nce_loss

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

class URUModule(nn.Module):
    def __init__(self, dim, num_bundles, lambda_bi, lambda_js, forget_weight, hard_k, tau, margin):
        super(URUModule, self).__init__()
        self.num_bundles = num_bundles
        self.lambda_bi = lambda_bi
        self.lambda_js = lambda_js
        self.forget_weight = forget_weight
        self.hard_k = hard_k
        self.tau = tau
        self.rank_margin = margin

    def forward(self, final_u_emb, final_b_emb, orig_u_emb, orig_b_emb, expected_b_emb, 
                users, pos_bundles, u_f, b_f, epoch_hard_neg_indices, forget_user_to_idx, push_mode, ablation='full'):

        u_e = final_u_emb[users]
        b_p = final_b_emb[pos_bundles]
        loss_rep_base = info_nce_loss(u_e, orig_u_emb[users].detach()) + info_nce_loss(b_p, orig_b_emb[pos_bundles].detach())

        if ablation == 'wo_rep':
            loss_rep_base = loss_rep_base * 0.0
        
        if expected_b_emb is not None:
            forget_mask = torch.zeros(self.num_bundles, dtype=torch.bool, device=final_b_emb.device)
            forget_mask[b_f] = True  
            keep_mask = ~forget_mask
            
            stable_b_new = final_b_emb[keep_mask]
            stable_b_old = expected_b_emb[keep_mask]

            num_samples = min(256, stable_b_new.size(0))
            sample_indices = torch.randperm(stable_b_new.size(0), device=final_b_emb.device)[:num_samples]
            
            b_new_sampled = F.normalize(stable_b_new[sample_indices], dim=1)
            b_old_sampled = F.normalize(stable_b_old[sample_indices], dim=1)
            
            sim_matrix_new = torch.matmul(b_new_sampled, b_new_sampled.t())
            sim_matrix_old = torch.matmul(b_old_sampled, b_old_sampled.t())
            
            loss_local_bi = F.mse_loss(sim_matrix_new, sim_matrix_old.detach())
            
            if ablation == 'wo_bi':
                loss_local_bi = loss_local_bi * 0.0
                
            loss_geometry = loss_rep_base + self.lambda_bi * loss_local_bi
        else:
            loss_geometry = loss_rep_base

        q_u = final_u_emb[u_f]               
        k_pos = final_b_emb[b_f]             
        
        cache_row_indices = torch.LongTensor([forget_user_to_idx[u.item()] for u in u_f]).to(final_u_emb.device)
        hard_neg_ids = epoch_hard_neg_indices[cache_row_indices]          
        k_neg = final_b_emb[hard_neg_ids]    
        
        if push_mode == 'sq':
            q_u = q_u + torch.randn_like(q_u) * 1e-3
            k_pos = k_pos + torch.randn_like(k_pos) * 1e-3
            k_neg = k_neg + torch.randn_like(k_neg) * 1e-3
        
        s_forget = torch.sum(q_u * k_pos, dim=1).unsqueeze(1)    
        s_neg = torch.sum(q_u.unsqueeze(1) * k_neg, dim=2)        

        with torch.no_grad():
            top_k_anchor = min(10, s_neg.size(1))
            s_anchor_virtual = torch.topk(s_neg, k=top_k_anchor, dim=1)[0].mean(dim=1).unsqueeze(1)

        loss_rank_forget = self.tau * F.softplus((s_forget - s_anchor_virtual + self.rank_margin) / self.tau)
        loss_forget_push = torch.mean(self.forget_weight * loss_rank_forget)

        if ablation == 'wo_rank':
            loss_forget_push = loss_forget_push * 0.0

        sim_u = F.cosine_similarity(final_u_emb[u_f], orig_u_emb[u_f].detach())
        sim_b = F.cosine_similarity(final_b_emb[b_f], orig_b_emb[b_f].detach())
        loss_align = torch.mean((1.0 - sim_u) + (1.0 - sim_b))

        if ablation == 'wo_js':
            loss_align = loss_align * 0.0
        
        loss_forget_total = loss_forget_push + self.lambda_js * loss_align

        return loss_geometry, loss_forget_total, s_forget.mean(), s_anchor_virtual.mean()


def main(args):
    dataset_name = args.dataset
    setproctitle.setproctitle(f"URU_Framework_{dataset_name}_MultiCBR")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    SEED = args.seed
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.backends.cudnn.deterministic = True

    conf = yaml.safe_load(open("./config.yaml"))[dataset_name]
    conf["dataset"] = dataset_name
    conf["model"] = "MultiCBR"
    conf["device"] = device
    
    dataset = Datasets(conf)
    conf["num_users"] = dataset.num_users
    conf["num_bundles"] = dataset.num_bundles
    conf["num_items"] = dataset.num_items
    num_bundles = dataset.num_bundles
    
    base_unlearn_dir = f"./unlearn_data/{dataset_name}"

    forget_pairs = np.load(os.path.join(base_unlearn_dir, "train_p.npy"))
    teacher_path = os.path.join("./final_weights", f"Teacher_MultiCBR_{dataset_name}_Full.pth")
    
    if not os.path.exists(teacher_path):
        raise FileNotFoundError(f"找不到基座 Teacher 权重：{teacher_path}")
    
    clean_ub_graph = dataset.graphs[0] 
    clean_graphs = dataset.graphs
    retain_pairs = np.array(clean_ub_graph.nonzero()).T

    norm_lap = compute_normalized_laplacian(clean_ub_graph)
    norm_ub_adj_tensor = convert_csr_to_sparse_tensor(norm_lap).to(device)

    train_minus_p = np.load(f"{base_unlearn_dir}/train_minus_p.npy")
    forget_bundles = np.load(f"{base_unlearn_dir}/forget_bundles.npy")
    test_pairs, _ = dataset.get_ub("test")
    test_pairs = np.array(test_pairs)
    test_forget_mask = np.isin(test_pairs[:, 1], forget_bundles)
    test_minus_p = test_pairs[~test_forget_mask]
    utility_mask_indices = np.vstack([train_minus_p, forget_pairs])

    print("\n" + "="*50)
    print("🕵️ [自检 3] 确认图谱索引，寻找 B-I 图")
    for i, g in enumerate(dataset.graphs):
        print(f"  Graph [{i}] shape: {g.shape}")
    print(f"  期望的 B-I 图形状应为: ({num_bundles}, {conf['num_items']})")
    print("="*50 + "\n")

    try:
        bi_graph = dataset.graphs[2] 
        bi_coo = bi_graph.tocoo()
        bi_indices = torch.LongTensor(np.vstack((bi_coo.row, bi_coo.col))).to(device)
        bi_values = torch.FloatTensor(bi_coo.data).to(device)
        bi_sparse = torch.sparse_coo_tensor(bi_indices, bi_values, bi_graph.shape).to(device)
        
        row_sum = torch.sparse.sum(bi_sparse, dim=1).to_dense()
        col_sum = torch.sparse.sum(bi_sparse, dim=0).to_dense()
        
        d_inv_sqrt_b = torch.pow(row_sum + 1e-8, -0.5)
        d_inv_sqrt_i = torch.pow(col_sum + 1e-8, -0.5)
        
        symmetric_normalized_values = bi_values * d_inv_sqrt_b[bi_indices[0]] * d_inv_sqrt_i[bi_indices[1]]
        normalized_bi_sparse = torch.sparse_coo_tensor(bi_indices, symmetric_normalized_values, bi_graph.shape).to(device)
    except Exception as e:
        print(f"⚠️ 提示: 无法在 MultiCBR 中解析 B-I 拓扑算子: {e}。")
        normalized_bi_sparse = None
    
    conf["embedding_size"] = conf["embedding_sizes"][0]
    conf["l2_reg"] = conf["l2_regs"][0]
    conf["num_layers"] = conf["num_layerss"][0]
    conf["UB_ratio"] = conf["UB_ratios"][0]
    conf["UI_ratio"] = conf["UI_ratios"][0]
    conf["BI_ratio"] = conf["BI_ratios"][0]
    conf["c_lambda"] = conf["c_lambdas"][0]
    conf["c_temp"] = conf["c_temps"][0]

    learner_model = MultiCBR(conf, clean_graphs).to(device)

    teacher_path = os.path.join("./final_weights", f"Teacher_MultiCBR_{dataset_name}_Full.pth")
        
    if not os.path.exists(teacher_path):
        raise FileNotFoundError(f"找不到基座 Teacher 权重：{teacher_path}")
        
    checkpoint = torch.load(teacher_path, map_location=device)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    
    # 捕获 load_state_dict 的返回信息
    load_msg = learner_model.load_state_dict(state_dict, strict=True)
    learner_model.eval()

    print("\n" + "="*50)
    print("🕵️ [自检 4] 确认 Teacher 权重加载情况")
    print(f"  Missing keys: {len(load_msg.missing_keys)} 个 (前 3 个: {load_msg.missing_keys[:3]})")
    print(f"  Unexpected keys: {len(load_msg.unexpected_keys)} 个 (前 3 个: {load_msg.unexpected_keys[:3]})")
    print("="*50 + "\n")

    with torch.no_grad():
        print("\n" + "="*50)
        print("🕵️ [自检 1] 确认特征提取接口")
        has_multi = hasattr(learner_model, "get_multi_modal_representations")
        has_prop = hasattr(learner_model, "propagate")
        print(f"  Has get_multi_modal_representations: {has_multi}")
        print(f"  Has propagate: {has_prop}")

        if has_multi:
            orig_u_emb, orig_b_emb = learner_model.get_multi_modal_representations(test=True)
        elif has_prop:
            rs = learner_model.propagate(test=True)
            orig_u_emb, orig_b_emb = rs[0], rs[1]
        else:
            raise AttributeError("❌ learner_model 找不到提取特征的合法接口！")

        if isinstance(orig_u_emb, list) or isinstance(orig_u_emb, tuple):
            orig_u_emb = torch.stack(orig_u_emb, dim=1).mean(dim=1)
            orig_b_emb = torch.stack(orig_b_emb, dim=1).mean(dim=1)

        orig_u_emb, orig_b_emb = orig_u_emb.detach(), orig_b_emb.detach()

        print("\n🕵️ [自检 2] 确认输出的 Embedding 尺寸")
        print(f"  orig_u_emb: {orig_u_emb.shape} | 预期: [{conf['num_users']}, {conf['embedding_size']}]")
        print(f"  orig_b_emb: {orig_b_emb.shape} | 预期: [{num_bundles}, {conf['embedding_size']}]")
        print("="*50 + "\n")

    num_workers_config = 4 if os.name != 'nt' else 0
    train_loader = DataLoader(TensorDataset(torch.LongTensor(retain_pairs[:, 0]), 
                                            torch.LongTensor(retain_pairs[:, 1])), 
                              batch_size=1024, shuffle=True,
                              num_workers=num_workers_config, pin_memory=True, 
                              persistent_workers=True if num_workers_config > 0 else False)
                              
    forget_loader = DataLoader(TensorDataset(torch.LongTensor(forget_pairs[:, 0]), 
                                             torch.LongTensor(forget_pairs[:, 1])), 
                               batch_size=1024, shuffle=True,
                               num_workers=num_workers_config, pin_memory=True, 
                               persistent_workers=True if num_workers_config > 0 else False)

    filter_module = GFERaserModule(dim=conf["embedding_size"], ablation=args.ablation).to(device)
    optimizer = optim.Adam(filter_module.parameters(), lr=args.lr, weight_decay=1e-5)

    uru_framework = URUModule(
        dim=conf["embedding_size"],
        num_bundles=num_bundles,
        lambda_bi=args.lambda_bi,
        lambda_js=args.lambda_js,
        forget_weight=args.forget_weight,
        hard_k=args.hard_k,
        tau=args.tau,
        margin=args.margin
    ).to(device)
    
    save_interval = 5

    run_tag = args.ablation.upper()
    suffix = f"_rank{args.lambda_rank}"

    unique_forget_users = np.unique(forget_pairs[:, 0])
    forget_user_to_idx = {user: idx for idx, user in enumerate(unique_forget_users)}

    print("⚡ 预构建 Hard Mining 专属 GPU 掩码...")
    hard_mining_mask = torch.zeros((len(unique_forget_users), num_bundles), dtype=torch.bool, device=device)
    for i, u_idx in enumerate(unique_forget_users):
        pos_items = clean_ub_graph.indices[clean_ub_graph.indptr[u_idx]:clean_ub_graph.indptr[u_idx+1]]
        u_forget_items = forget_pairs[forget_pairs[:, 0] == u_idx, 1]
        if len(pos_items) > 0: hard_mining_mask[i, pos_items] = True
        if len(u_forget_items) > 0: hard_mining_mask[i, u_forget_items] = True

    train_minus_p = np.load(f"{base_unlearn_dir}/train_minus_p.npy")
    forget_bundles = np.load(f"{base_unlearn_dir}/forget_bundles.npy")
    test_pairs, _ = dataset.get_ub("test")
    test_pairs = np.array(test_pairs)
    test_forget_mask = np.isin(test_pairs[:, 1], forget_bundles)
    test_minus_p = test_pairs[~test_forget_mask]
    utility_mask_indices = np.vstack([train_minus_p, forget_pairs])
    
    print("⚡ 正在预计算静态图流形上下文...")
    with torch.no_grad():
        u_ctx_static = torch.sparse.mm(norm_ub_adj_tensor, orig_b_emb)
        b_ctx_static = torch.sparse.mm(norm_ub_adj_tensor.t(), orig_u_emb)
        static_u_input = torch.cat([orig_u_emb, u_ctx_static], dim=1).detach()
        static_b_input = torch.cat([orig_b_emb, b_ctx_static], dim=1).detach()

        try:
            if hasattr(learner_model, 'items_feature'): 
                orig_i_emb = learner_model.items_feature.detach()
            elif hasattr(learner_model, 'item_embedding'): 
                orig_i_emb = learner_model.item_embedding.weight.detach()
            else: 
                orig_i_emb = learner_model.embedding_dict['item_emb'].detach()
                
            orig_i_emb_norm = F.normalize(orig_i_emb, dim=-1)
            
            if normalized_bi_sparse is not None:
                expected_b_emb = F.normalize(torch.sparse.mm(normalized_bi_sparse, orig_i_emb_norm), p=2, dim=1, eps=1e-6).detach()
            else:
                expected_b_emb = None
        except Exception as e:
            print(f"⚠️ 提示: 无法推导底层几何关系矩阵期望形式 ({e})。")
            expected_b_emb = None
    
    print(f"🚀 框架定型: Unified Residual Unlearning (URU) on MultiCBR")
    print(f"🔧 固化参数矩阵: lr={args.lr}, FW={args.forget_weight}, K={args.hard_k}, Tau={args.tau}")
    start_time = time.time()

    probe_epochs, probe_recalls, probe_ranks = [], [], []
    
    for epoch in range(args.epochs):
        filter_module.train()
        total_bpr, total_rank, total_rep, total_push = 0, 0, 0, 0
        total_pos_sim, total_neg_sim = 0, 0 
        forget_iter = cycle(forget_loader)

        total_telemetry = {k: 0.0 for k in ["alpha_u", "alpha_b", "gate_u", "gate_b", "f_mag_u", "g_mag_u", "res_u", "res_b"]}

        with torch.no_grad():
            filt_u_eval, filt_b_eval, _ = filter_module(static_u_input, static_b_input)
            res_scale = args.res_scale
            current_final_u = (orig_u_emb + res_scale * filt_u_eval).detach()
            current_final_b = (orig_b_emb + res_scale * filt_b_eval).detach()
            f_u_tensor = torch.LongTensor(unique_forget_users).to(device)
            sample_size = min(2000, num_bundles)
            bundle_subset = torch.randperm(num_bundles, device=device)[:sample_size]
            subset_student_scores = torch.matmul(current_final_u[f_u_tensor], current_final_b[bundle_subset].t())
            full_student_scores = torch.full((len(unique_forget_users), num_bundles), -float('inf'), device=device)
            full_student_scores[:, bundle_subset] = subset_student_scores

            full_student_scores.masked_fill_(hard_mining_mask, -float('inf'))
            
            _, epoch_hard_neg_indices = torch.topk(full_student_scores, args.hard_k, dim=1)

        for data in train_loader:
            optimizer.zero_grad()

            filt_u_emb, filt_b_emb, batch_telemetry = filter_module(static_u_input, static_b_input)

            for k in total_telemetry.keys():
                total_telemetry[k] += batch_telemetry[k]
            
            res_scale = args.res_scale
            final_u_emb = orig_u_emb + res_scale * filt_u_emb
            final_b_emb = orig_b_emb + res_scale * filt_b_emb
            
            users = data[0].to(device) 
            pos_bundles = data[1].to(device)
            neg_bundles = strict_candidate_sampling(users, num_bundles, clean_ub_graph, K=1).squeeze().to(device)

            f_data = next(forget_iter)
            u_f, b_f = f_data[0].to(device), f_data[1].to(device)
            
            u_e = final_u_emb[users]
            b_p = final_b_emb[pos_bundles]
            b_n = final_b_emb[neg_bundles]

            loss_bpr = -torch.mean(F.logsigmoid(torch.sum(u_e * b_p, dim=1) - torch.sum(u_e * b_n, dim=1)))
            
            candidate_k = strict_candidate_sampling(users, num_bundles, clean_ub_graph, K=args.hard_k).to(device)
            with torch.no_grad():
                teacher_scores = torch.sum(orig_u_emb[users].unsqueeze(1) * orig_b_emb[candidate_k], dim=2)
                teacher_probs = F.softmax(teacher_scores / 0.5, dim=1)
            student_scores = torch.sum(u_e.unsqueeze(1) * final_b_emb[candidate_k], dim=2)
            student_log_probs = F.log_softmax(student_scores / 0.5, dim=1)
            loss_rank = F.kl_div(student_log_probs, teacher_probs, reduction='batchmean')

            if args.ablation == 'wo_kd':
                loss_rank = loss_rank * 0.0
            
            loss_behavior = loss_bpr + args.lambda_rank * loss_rank

            loss_geometry, loss_forget_total, batch_forget_score, batch_anchor_score = uru_framework(
                final_u_emb, final_b_emb, orig_u_emb, orig_b_emb, expected_b_emb,
                users, pos_bundles, u_f, b_f, epoch_hard_neg_indices, forget_user_to_idx, args.push_mode,
                args.ablation
            )

            scaled_loss_geometry = args.lambda_rep * loss_geometry

            total_loss = loss_behavior + scaled_loss_geometry + loss_forget_total
            total_loss.backward() 
            optimizer.step()
            
            total_bpr += loss_bpr.item()
            total_rank += loss_rank.item()
            total_rep += scaled_loss_geometry.item()
            total_push += loss_forget_total.item()

            total_pos_sim += batch_forget_score.item()
            total_neg_sim += batch_anchor_score.item()
            
        avg_bpr = total_bpr / len(train_loader)
        avg_rank = total_rank / len(train_loader)
        avg_rep = total_rep / len(train_loader)
        avg_push = total_push / len(train_loader)

        avg_forget_score = total_pos_sim / len(train_loader)
        avg_anchor_score = total_neg_sim / len(train_loader)
        
        avg_tel = {k: v / len(train_loader) for k, v in total_telemetry.items()}
        current_metric = 0.5 * avg_bpr + 0.3 * avg_push + 0.2 * avg_rep 
        
        print(f"Epoch {epoch+1:02d} | Metric: {current_metric:.4f} | BPR: {avg_bpr:.4f} | KD: {avg_rank:.4f} | Push: {avg_push:.4f} | Geometry: {avg_rep:.4f}")
        print(f"      ↳ Scores | Forget: {avg_forget_score:.3f} | Anchor: {avg_anchor_score:.3f}")

        if (epoch + 1) % 5 == 0 or epoch == 0:
            filter_module.eval()
            with torch.no_grad():
                f_u_eval, f_b_eval, _ = filter_module(static_u_input, static_b_input)
                final_u = orig_u_emb + args.res_scale * f_u_eval
                final_b = orig_b_emb + args.res_scale * f_b_eval
                
                def eval_score_func(u_tensor): return torch.matmul(final_u[u_tensor], final_b.T)
                
                avg_ep_rank = np.mean(compute_fast_ranks(eval_score_func, forget_pairs))
                ep_recall = compute_utility_metrics_fast(eval_score_func, test_minus_p, utility_mask_indices, num_bundles)
                
                probe_epochs.append(epoch + 1)
                probe_recalls.append(round(ep_recall, 4))
                probe_ranks.append(round(avg_ep_rank, 1))
                print(f"  👉 [探针] Epoch {epoch+1:02d} | Recall@20: {ep_recall:.4f} | Rank: {avg_ep_rank:.1f}")
        
        with torch.no_grad():
            orig_u_norm_t = orig_u_emb.norm(dim=1).mean().item()
            delta_u_norm_t = filt_u_eval.norm(dim=1).mean().item()
            print(f"      ↳ [Probe] Orig U-Norm: {orig_u_norm_t:.4f} | Filter Δ-Norm: {delta_u_norm_t:.4f} | 物理位移占比: {(delta_u_norm_t/orig_u_norm_t)*100:.2f}%")

        if (epoch + 1) % save_interval == 0 or (epoch + 1) == args.epochs:
            folder_name = f"{dataset_name}_rank{args.lambda_rank}_rep{args.lambda_rep}"
            save_dir = os.path.join("./final_weights", folder_name)
            os.makedirs(save_dir, exist_ok=True)

            ckpt_name = f"MultiCBR_URU_{run_tag}_seed{args.seed}_ep{epoch+1}.pth"
            ckpt_path = os.path.join(save_dir, ckpt_name)

            torch.save({
                "epoch": epoch + 1,
                "model_state": filter_module.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "args": vars(args)
            }, ckpt_path)
            
            print(f"  💾 [Checkpoint] 已成功固化第 {epoch+1} 轮完整状态至: {ckpt_path}")

    end_time = time.time()
    total_time_seconds = end_time - start_time
    total_time_minutes = total_time_seconds / 60

    peak_memory_gb = torch.cuda.max_memory_allocated(device=device) / (1024 ** 3)
    trainable_params = sum(p.numel() for p in filter_module.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in learner_model.parameters()) + sum(p.numel() for p in filter_module.parameters())

    print("\n" + "="*60)
    print("="*60)
    print(f" ⏱️ 实际运行耗时 (Wall-Clock Time): {total_time_minutes:.2f} 分钟 ({total_time_seconds:.2f} 秒)")
    print(f" 💾 峰值物理显存 (Peak GPU Memory)  : {peak_memory_gb:.2f} GB")
    print(f" ⚙️ 可训练参数量 (Trainable Params) : {trainable_params / 1e6:.4f} M (占总参数 {trainable_params/total_params*100:.2f}%)")
    print("-" * 60)
    print(f"uru_epochs = {probe_epochs}")
    print(f"uru_recall = {probe_recalls}")
    print(f"uru_rank = {probe_ranks}")
    print("="*60 + "\n")

    print(f"\n✅ 达到设定总轮次 ({args.epochs})，所有 Checkpoint 固化完毕！请运行 eval 脚本寻找 Pareto 最优点。")

    os.makedirs("./runs/configs", exist_ok=True)
    config_file_name = f"MultiCBR_{dataset_name}_rank{args.lambda_rank}_rep{args.lambda_rep}_{run_tag}_seed{args.seed}.json"
    config_save_path = os.path.join("./runs/configs", config_file_name)
    with open(config_save_path, 'w', encoding='utf-8') as f:
        json.dump(vars(args), f, indent=4, ensure_ascii=False)
    print(f"✅ 实验配置已留档至: {config_save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="URU Residual Filter Training (MultiCBR)")

    parser.add_argument('-d', '--dataset', type=str, default='MealRec+H', choices=['MealRec+H', 'Youshu', 'NetEase'])
    parser.add_argument('--seed', type=int, default=2026, help="Global random seed")
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--push_mode', type=str, default='sq')
    parser.add_argument('--ablation', type=str, default='full', choices=['full', 'wo_rank', 'wo_kd', 'wo_rep', 'wo_bi', 'wo_js', 'wo_forget', 'wo_graph', 'wo_gate'])

    parser.add_argument('--tau', type=float, default=0.5)          
    parser.add_argument('--alpha_topo', type=float, default=0.1)  

    parser.add_argument('--lambda_rank', type=float, default=None)
    parser.add_argument('--lambda_rep', type=float, default=None)
    parser.add_argument('--lambda_bi', type=float, default=None)
    parser.add_argument('--lambda_js', type=float, default=None)
    parser.add_argument('--margin', type=float, default=None)
    parser.add_argument('--forget_weight', type=float, default=None)
    parser.add_argument('--hard_k', type=int, default=None)
    parser.add_argument('--res_scale', type=float, default=None)

    args = parser.parse_args()

    multicbr_configs = {
        'MealRec+H': {
            'lambda_rank': 0.70, 'lambda_rep': 0.10, 'lambda_bi': 0.08, 'lambda_js': 0.02,
            'margin': 0.5, 'forget_weight': 0.20, 'hard_k': 100, 'res_scale': 0.05
        },
        'Youshu': {
            'lambda_rank': 0.15, 'lambda_rep': 0.12, 'lambda_bi': 0.08, 'lambda_js': 0.02,
            'margin': 5.0, 'forget_weight': 4.00, 'hard_k': 150, 'res_scale': 0.05
        },
        'NetEase': {
            'lambda_rank': 0.25, 'lambda_rep': 0.10, 'lambda_bi': 0.05, 'lambda_js': 0.02,
            'margin': 0.5, 'forget_weight': 0.20, 'hard_k': 200, 'res_scale': 0.06
        }
    }

    if args.dataset in multicbr_configs:
        target_config = multicbr_configs[args.dataset]
        for key, value in target_config.items():
            if getattr(args, key) is None:
                setattr(args, key, value)
    else:
        print(f"⚠️ 警告：未找到 {args.dataset} 的预设配置，请确保参数已从命令行完全传入！")

    main(args)