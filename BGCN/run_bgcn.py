#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import scipy.sparse as sp
import json
import os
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

import dataset
from model import BGCN, BGCN_Info
from config import CONFIG
from gferaser_model import GFERaserModule, info_nce_loss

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
    def __init__(self, dim, num_bundles, lambda_bi, lambda_js, forget_weight, hard_k, tau, margin=1.0):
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
    if dataset_name not in CONFIG:
        raise ValueError(f"🚨 致命错误：在 config.py 中未找到数据集 {dataset_name} 的配置！")
    current_conf = CONFIG[dataset_name]
    
    setproctitle.setproctitle(f"URU_Framework_{dataset_name}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    SEED = args.seed
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.backends.cudnn.deterministic = True

    bundle_train_data, bundle_test_data, item_data, assist_data = \
        dataset.get_dataset(current_conf, task=current_conf['eval_task'])
            
    num_bundles = assist_data.num_bundles
    
    base_unlearn_dir = f"./unlearn_data/{dataset_name}"
    forget_pairs = np.load(os.path.join(base_unlearn_dir, "train_p.npy"))

    clean_ub_graph = bundle_train_data.ground_truth_u_b 
    retain_pairs = np.array(clean_ub_graph.nonzero()).T

    norm_lap = compute_normalized_laplacian(clean_ub_graph)
    norm_ub_adj_tensor = convert_csr_to_sparse_tensor(norm_lap).to(device)
    
    u_degrees = torch.from_numpy(np.array(clean_ub_graph.sum(axis=1))).float().view(-1, 1).to(device)
    b_degrees = torch.from_numpy(np.array(clean_ub_graph.sum(axis=0))).float().view(-1, 1).to(device)

    info = BGCN_Info(64, current_conf['decays'][0], current_conf['message_dropouts'][0], current_conf['node_dropouts'][0], 2)
    ui_graph = item_data.ground_truth_u_i      
    bi_graph = assist_data.ground_truth_b_i
    learner_model = BGCN(info, assist_data, [clean_ub_graph, ui_graph, bi_graph], device).to(device)
    
    teacher_path = os.path.join("./final_weights", f"Teacher_{args.model}_{dataset_name}_Full.pth")
    checkpoint = torch.load(teacher_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        learner_model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    else:
        learner_model.load_state_dict(checkpoint, strict=True)

    print("⚡ 正在从 BGCN 预计算静态图流形上下文...")
    with torch.no_grad():
        orig_u_emb, orig_b_emb = learner_model.get_all_embeddings()
        orig_u_emb, orig_b_emb = orig_u_emb.detach(), orig_b_emb.detach()

        expected_b_emb = F.normalize(orig_b_emb, p=2, dim=1, eps=1e-6).detach()

    train_loader = DataLoader(TensorDataset(torch.LongTensor(retain_pairs[:, 0]), 
                                            torch.LongTensor(retain_pairs[:, 1])), 
                              batch_size=1024, shuffle=True)
                              
    forget_loader = DataLoader(TensorDataset(torch.LongTensor(forget_pairs[:, 0]), 
                                             torch.LongTensor(forget_pairs[:, 1])), 
                               batch_size=1024, shuffle=True)

    embed_dim = 64
    
    filter_module = GFERaserModule(dim=embed_dim).to(device)
    optimizer = optim.Adam(filter_module.parameters(), lr=args.lr, weight_decay=1e-5)

    if not hasattr(args, 'ablation'):
        args.ablation = 'full'
        
    uru_framework = URUModule(
        dim=embed_dim,
        num_bundles=num_bundles,
        lambda_bi=args.lambda_bi,
        lambda_js=args.lambda_js,
        forget_weight=args.forget_weight,
        hard_k=args.hard_k,
        tau=args.tau,
        margin=args.margin
    ).to(device)

    save_interval = 5

    unique_forget_users = np.unique(forget_pairs[:, 0])
    forget_user_to_idx = {user: idx for idx, user in enumerate(unique_forget_users)}
    
    print("⚡ 正在预计算静态图流形上下文...")
    with torch.no_grad():
        u_ctx_static = torch.sparse.mm(norm_ub_adj_tensor, orig_b_emb)
        b_ctx_static = torch.sparse.mm(norm_ub_adj_tensor.t(), orig_u_emb)
        static_u_input = torch.cat([orig_u_emb, u_ctx_static], dim=1).detach()
        static_b_input = torch.cat([orig_b_emb, b_ctx_static], dim=1).detach()
    
    print(f"🚀 框架定型: Unified Residual Unlearning (URU) | Backbone-Compatible Paradigm")
    print(f"🔧 固化参数矩阵: lr={args.lr}, FW={args.forget_weight}, λ_bi={args.lambda_bi}, K={args.hard_k}")

    run_tag = args.ablation.upper()

    for epoch in range(args.epochs):
        filter_module.train()
        total_bpr, total_rank, total_rep, total_push = 0, 0, 0, 0
        total_pos_sim, total_neg_sim = 0, 0 
        forget_iter = cycle(forget_loader)

        total_telemetry = {k: 0.0 for k in ["alpha_u", "alpha_b", "gate_u", "gate_b", "f_mag_u", "g_mag_u", "res_u", "res_b"]}

        with torch.no_grad():
            filt_u_eval, filt_b_eval, _ = filter_module(static_u_input, static_b_input)

            delta_u_eval = filt_u_eval
            delta_b_eval = filt_b_eval
            
            delta_u_prop_eval = torch.sparse.mm(norm_ub_adj_tensor, delta_b_eval)
            delta_b_prop_eval = torch.sparse.mm(norm_ub_adj_tensor.t(), delta_u_eval)
            
            res_scale = args.res_scale
            
            current_final_u = (orig_u_emb + res_scale * filt_u_eval).detach()
            current_final_b = (orig_b_emb + res_scale * filt_b_eval).detach()
            
            f_u_tensor = torch.LongTensor(unique_forget_users).to(device)

            full_student_scores = torch.matmul(current_final_u[f_u_tensor], current_final_b.t())
            
            for i, u_idx in enumerate(unique_forget_users):
                pos_items = clean_ub_graph.indices[clean_ub_graph.indptr[u_idx]:clean_ub_graph.indptr[u_idx+1]]
                full_student_scores[i, pos_items] = -float('inf')
                u_forget_items = forget_pairs[forget_pairs[:, 0] == u_idx, 1]
                full_student_scores[i, u_forget_items] = -float('inf')
            
            _, epoch_hard_neg_indices = torch.topk(full_student_scores, args.hard_k, dim=1)

        for data in train_loader:
            optimizer.zero_grad()

            filt_u_emb, filt_b_emb, batch_telemetry = filter_module(static_u_input, static_b_input)

            for k in total_telemetry.keys():
                total_telemetry[k] += batch_telemetry[k]

            delta_u = filt_u_emb
            delta_b = filt_b_emb
            
            delta_u_prop = torch.sparse.mm(norm_ub_adj_tensor, delta_b)
            delta_b_prop = torch.sparse.mm(norm_ub_adj_tensor.t(), delta_u)
            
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
        print(f"      ↳ Status | Alpha[U:{avg_tel['alpha_u']:.3f}] | Gate[U:{avg_tel['gate_u']:.3f}] | ResNorm[U:{avg_tel['res_u']:.3f} B:{avg_tel['res_b']:.3f}]")

        if (epoch + 1) % save_interval == 0 or (epoch + 1) == args.epochs:
            save_dir = os.path.join("./final_weights", dataset_name)
            os.makedirs(save_dir, exist_ok=True)
            
            ckpt_name = f"{args.model}_URU_{run_tag}_seed{args.seed}_ep{epoch+1}.pth"
            ckpt_path = os.path.join(save_dir, ckpt_name)

            torch.save({
                "epoch": epoch + 1,
                "model_state": filter_module.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "args": vars(args)
            }, ckpt_path)
            
            print(f"  💾 [Checkpoint] 已成功固化第 {epoch+1} 轮完整状态至: {ckpt_path}")

    print(f"\n✅ 达到设定总轮次 ({args.epochs})，所有 Checkpoint 固化完毕！请运行 eval 脚本寻找 Pareto 最优点。")

    os.makedirs("./runs/configs", exist_ok=True)
    run_tag_final = args.ablation.upper()
        
    config_file_name = f"{args.model}_{dataset_name}_{run_tag_final}_seed{args.seed}.json"
    config_save_path = os.path.join("./runs/configs", config_file_name)
    with open(config_save_path, 'w', encoding='utf-8') as f:
        json.dump(vars(args), f, indent=4, ensure_ascii=False)
    print(f"✅ 实验配置已留档至: {config_save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="URU Residual Filter Training (BGCN)")

    parser.add_argument('-m', '--model', type=str, default='BGCN')
    parser.add_argument('-d', '--dataset', type=str, default='MealRec+H', choices=['MealRec+H', 'Youshu', 'NetEase'])
    parser.add_argument('--seed', type=int, default=2026, help="Global random seed")
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--push_mode', type=str, default='sq')
    parser.add_argument('--ablation', type=str, default='full', choices=['full', 'wo_rank', 'wo_kd', 'wo_rep', 'wo_bi', 'wo_js', 'wo_forget', 'wo_graph', 'wo_gate'])

    parser.add_argument('--margin', type=float, default=1.0)
    parser.add_argument('--tau', type=float, default=1.0)

    parser.add_argument('--lambda_rank', type=float, default=None)
    parser.add_argument('--lambda_rep', type=float, default=None)
    parser.add_argument('--lambda_bi', type=float, default=None)
    parser.add_argument('--lambda_js', type=float, default=None)
    parser.add_argument('--forget_weight', type=float, default=None)
    parser.add_argument('--hard_k', type=int, default=None)
    parser.add_argument('--res_scale', type=float, default=None)

    args = parser.parse_args()

    bgcn_configs = {
        'MealRec+H': {
            'lambda_rank': 0.08, 'lambda_rep': 0.10, 'lambda_bi': 0.020, 'lambda_js': 0.001,
            'forget_weight': 0.50, 'hard_k': 50, 'res_scale': 0.03
        },
        'Youshu': {
            'lambda_rank': 0.08, 'lambda_rep': 0.08, 'lambda_bi': 0.015, 'lambda_js': 0.02,
            'forget_weight': 0.80, 'hard_k': 50, 'res_scale': 0.05
        },
        'NetEase': {
            'lambda_rank': 0.03, 'lambda_rep': 0.05, 'lambda_bi': 0.050, 'lambda_js': 0.05,
            'forget_weight': 0.15, 'hard_k': 20, 'res_scale': 0.15
        }
    }

    if args.dataset in bgcn_configs:
        target_config = bgcn_configs[args.dataset]
        for key, value in target_config.items():
            if getattr(args, key) is None:
                setattr(args, key, value)
    else:
        print(f"⚠️ 警告：未找到 {args.dataset} 的预设配置，请确保参数已从命令行完全传入！")

    main(args)