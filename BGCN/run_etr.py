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
import time
import json  

import dataset as bgcn_dataset
from model import BGCN, BGCN_Info
from config import CONFIG

def compute_target_scores(score_func, eval_pairs, batch_size=2048):
    scores = []
    for i in range(0, len(eval_pairs), batch_size):
        batch_pairs = eval_pairs[i:i+batch_size]
        u_batch, b_batch = batch_pairs[:, 0], batch_pairs[:, 1]
        uniq_u, inverse_indices = np.unique(u_batch, return_inverse=True)
        if len(uniq_u) == 0: continue
        batch_all_scores = score_func(uniq_u)
        target_scores = batch_all_scores[inverse_indices, b_batch]
        scores.extend(target_scores.cpu().tolist())
    return np.mean(scores) if scores else 0.0

def compute_fast_ranks(score_func, eval_pairs, batch_size=2048):
    ranks = np.zeros(len(eval_pairs)) 
    for i in range(0, len(eval_pairs), batch_size):
        batch_pairs = eval_pairs[i:i+batch_size]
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

def get_eval_score_func(model):
    model.eval()
    with torch.no_grad():
        u_e_test, b_e_test = model.get_all_embeddings()
    def score_func(u_tensor):
        return torch.matmul(u_e_test[u_tensor], b_e_test.T)
    return score_func

def set_train_frozen_state(model):
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()
        if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout1d, torch.nn.Dropout2d, torch.nn.Dropout3d, torch.nn.AlphaDropout)):
            m.eval()

def main(args):
    dataset_name = args.dataset
    if dataset_name not in CONFIG:
        raise ValueError(f"🚨 错误：未找到 {dataset_name} 的配置！")
        
    current_conf = CONFIG[dataset_name]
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
    setproctitle.setproctitle(f"ETRFIM_{dataset_name}_BGCN_{'Normal'}")
    
    print(f"🚀 初始化 Baseline: ETR-FIM on BGCN | Mode: {mode_str}...")

    bundle_train_data, bundle_test_data, item_data, assist_data = bgcn_dataset.get_dataset(current_conf, task=current_conf['eval_task'])

    num_users = bundle_train_data.num_users
    num_bundles = bundle_train_data.num_bundles
    
    embed_dim = current_conf.get('embedding_sizes', [64])[0] if 'embedding_sizes' in current_conf else current_conf.get('embedding_size', 64)
    num_layers = current_conf.get('num_layerss', [2])[0] if 'num_layerss' in current_conf else current_conf.get('num_layers', 2)

    unlearn_path = f"./unlearn_data/{dataset_name}/train_p.npy"
    base_model_path = f"./final_weights/Teacher_BGCN_{dataset_name}_Full.pth"
    save_filename = f"ETRFIM_Baseline_{dataset_name}_BGCN.pth"

    forget_pairs = np.load(unlearn_path)
    
    test_pairs = np.array(bundle_test_data.ground_truth_u_b.nonzero()).T
    forget_set = set(map(tuple, forget_pairs.tolist()))
    test_minus_p = np.array([x for x in test_pairs if tuple(x) not in forget_set])
    
    print(f"  ↳ [Data Tracking] Removed forget test edges: {len(test_pairs) - len(test_minus_p)}")
    
    base_unlearn_dir = f"./unlearn_data/{dataset_name}"
    train_minus_p_path = f"{base_unlearn_dir}/train_minus_p.npy"
    train_minus_p = np.load(train_minus_p_path)
    utility_mask_indices = train_minus_p 

    print("🧹 正在构建 Clean Graph (物理隔离靶点数据)...")
    orig_ub_graph = bundle_train_data.ground_truth_u_b 
    ui_graph = item_data.ground_truth_u_i      
    bi_graph = assist_data.ground_truth_b_i

    clean_u_b_lil = orig_ub_graph.tolil()
    for u, b in forget_pairs:
        clean_u_b_lil[int(u), int(b)] = 0.0
    clean_ub_graph = clean_u_b_lil.tocsr()
    clean_edges = np.array(clean_u_b_lil.nonzero()).T
    
    clean_graphs = [clean_ub_graph, ui_graph, bi_graph]
    
    info = BGCN_Info(embed_dim, current_conf['decays'][0], current_conf['message_dropouts'][0], current_conf['node_dropouts'][0], num_layers)
    learner_model = BGCN(info, assist_data, clean_graphs, device).to(device)
    
    checkpoint = torch.load(base_model_path, map_location=device)
    if "model_state_dict" in checkpoint:
        learner_model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    else:
        learner_model.load_state_dict(checkpoint, strict=False)

    num_workers_config = 4 if os.name != 'nt' else 0
    retain_loader = DataLoader(TensorDataset(torch.LongTensor(clean_edges[:, 0]), torch.LongTensor(clean_edges[:, 1])), 
                               batch_size=1024, shuffle=True, num_workers=num_workers_config)
    forget_loader = DataLoader(TensorDataset(torch.LongTensor(forget_pairs[:, 0]), torch.LongTensor(forget_pairs[:, 1])), 
                               batch_size=1024, shuffle=True, num_workers=num_workers_config)
    
    eval_func = get_eval_score_func(learner_model)
    rank_before = np.mean(compute_fast_ranks(eval_func, forget_pairs))
    score_before = compute_target_scores(eval_func, forget_pairs)
    print(f"\n🎯 [Target Rank BEFORE Erase]: {rank_before:.1f} | [Target Score BEFORE]: {score_before:.4f}")

    start_time = time.time()

    print(f"\n" + "="*50)
    print(f"🔪 [Stage 1.1] 估计 Empirical Fisher Statistics 生成掩码 (Ratio={args.mask_ratio})")
    
    set_train_frozen_state(learner_model)
    fim_forget = {name: torch.zeros_like(param) for name, param in learner_model.named_parameters() if param.requires_grad}
    for data in forget_loader:
        learner_model.zero_grad()
        users, pos_bundles = data[0].to(device), data[1].to(device)
        
        neg_bundles = strict_candidate_sampling(users, num_bundles, clean_ub_graph, K=1).to(device)
        pos_out = learner_model(users.unsqueeze(1), pos_bundles.unsqueeze(1))
        neg_out = learner_model(users.unsqueeze(1), neg_bundles)
        
        pos_scores = pos_out[0].squeeze() if isinstance(pos_out, tuple) else pos_out.squeeze()
        neg_scores = neg_out[0].squeeze() if isinstance(neg_out, tuple) else neg_out.squeeze()
        
        loss = -torch.mean(F.logsigmoid(pos_scores - neg_scores))
        loss.backward()
        for name, param in learner_model.named_parameters():
            if param.requires_grad and param.grad is not None:
                fim_forget[name] += param.grad.pow(2) / len(forget_loader)

    fim_retain = {name: torch.zeros_like(param) for name, param in learner_model.named_parameters() if param.requires_grad}
    sampled_retain_batches = 0
    max_retain_batches = max(len(forget_loader) * 3, 100) 
    
    for data in retain_loader:
        if sampled_retain_batches >= max_retain_batches: break
        learner_model.zero_grad()
        users, pos_bundles = data[0].to(device), data[1].to(device)
        
        neg_bundles = strict_candidate_sampling(users, num_bundles, clean_ub_graph, K=1).to(device)
        pos_out = learner_model(users.unsqueeze(1), pos_bundles.unsqueeze(1))
        neg_out = learner_model(users.unsqueeze(1), neg_bundles)
        
        pos_scores = pos_out[0].squeeze() if isinstance(pos_out, tuple) else pos_out.squeeze()
        neg_scores = neg_out[0].squeeze() if isinstance(neg_out, tuple) else neg_out.squeeze()
        
        loss = -torch.mean(F.logsigmoid(pos_scores - neg_scores))
        loss.backward()
        for name, param in learner_model.named_parameters():
            if param.requires_grad and param.grad is not None:
                fim_retain[name] += param.grad.pow(2) 
        sampled_retain_batches += 1

    print(f"  ↳ Empirical Fisher retain samples: {sampled_retain_batches} batches / {len(retain_loader)} total")
    for name in fim_retain:
        if sampled_retain_batches > 0:
            fim_retain[name] /= sampled_retain_batches

    all_scores = []
    param_score_dict = {}
    with torch.no_grad():
        for name, param in learner_model.named_parameters():
            if param.requires_grad:
                score = fim_forget[name] / (fim_retain[name] + 1e-8)
                param_score_dict[name] = score
                all_scores.append(score.flatten())
                
        all_scores_tensor = torch.cat(all_scores)
        
        q999 = torch.quantile(all_scores_tensor, 0.999)
        all_scores_tensor = torch.clamp(all_scores_tensor, max=q999)
        for name in param_score_dict:
            param_score_dict[name] = torch.clamp(param_score_dict[name], max=q999)

        k = int(args.mask_ratio * all_scores_tensor.size(0))
        threshold = torch.topk(all_scores_tensor, k).values[-1] if k > 0 else float('inf')
            
        param_mask = {}
        total_edited_params = 0
        for name, param in learner_model.named_parameters():
            if param.requires_grad:
                mask = (param_score_dict[name] >= threshold).float()
                param_mask[name] = mask
                total_edited_params += int(mask.sum().item())
                
    print(f"✅ Mask 生成: {total_edited_params} params ({args.mask_ratio*100}%)")
    
    print("  ↳ [FIM Distribution Check] Layers with >0 masked parameters:")
    for name, mask in param_mask.items():
        if mask.sum() > 0:
            active_count = mask.sum().item()
            layer_total = mask.numel()
            ratio = (active_count / layer_total) * 100
            print(f"      - {name}: {int(active_count)} / {layer_total} ({ratio:.3f}%)")

    print(f"\n🔪 [Stage 1.2] 执行 Parameter Editing (Erase Epochs={args.erase_epochs})")
    
    optimizer_erase = optim.SGD(learner_model.parameters(), lr=args.lr_erase)
    
    before_erase_state = {name: param.clone().detach() for name, param in learner_model.named_parameters() if param.requires_grad}

    for erase_ep in range(args.erase_epochs):
        set_train_frozen_state(learner_model)
        for data in forget_loader:
            optimizer_erase.zero_grad()
            users, pos_bundles = data[0].to(device), data[1].to(device)
            
            neg_bundles = strict_candidate_sampling(users, num_bundles, clean_ub_graph, K=1).to(device)
            pos_out = learner_model(users.unsqueeze(1), pos_bundles.unsqueeze(1))
            neg_out = learner_model(users.unsqueeze(1), neg_bundles)
            
            pos_scores = pos_out[0].squeeze() if isinstance(pos_out, tuple) else pos_out.squeeze()
            neg_scores = neg_out[0].squeeze() if isinstance(neg_out, tuple) else neg_out.squeeze()
                
            loss_erase = -torch.mean(F.logsigmoid(neg_scores - pos_scores)) 
            loss_erase.backward()
            
            with torch.no_grad():
                for name, param in learner_model.named_parameters():
                    if param.grad is not None:
                        param.grad *= param_mask[name]
                        
            optimizer_erase.step()

    unchanged, total_frozen = 0, 0
    with torch.no_grad():
        for name, param in learner_model.named_parameters():
            if name in param_mask:
                frozen = (param_mask[name] == 0)
                diff = torch.abs(param - before_erase_state[name])
                unchanged += torch.sum(diff[frozen] < 1e-12).item()
                total_frozen += torch.sum(frozen).item()
    print(f"  ↳ [Mask Integrity Check] Unchanged non-target parameters: {(unchanged / (total_frozen + 1e-8)) * 100:.6f}%")
            
    eval_func = get_eval_score_func(learner_model)
    rank_after_erase = np.mean(compute_fast_ranks(eval_func, forget_pairs))
    score_after_erase = compute_target_scores(eval_func, forget_pairs)
    
    print(f"🎯 [Target Rank AFTER Erase]: {rank_after_erase:.1f} | [Target Score AFTER]: {score_after_erase:.4f}")
    print(f"📈 [Forgetting Rank Gain] : {rank_after_erase - rank_before:.2f}")
    print(f"📉 [Target Score Drop]    : {score_before - score_after_erase:.4f}")

    erase_state = {name: param.clone().detach() for name, param in learner_model.named_parameters() if param.requires_grad}
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"\n🛠️ [Stage 2] 全局微调恢复 (Fixed Epochs={args.rectify_epochs}, No Early Stop)")
    optimizer_rectify = optim.Adam(learner_model.parameters(), lr=args.lr_rectify, weight_decay=1e-5)
    
    curve_epochs, curve_recalls, curve_ranks, curve_scores = [], [], [], []

    for epoch in range(args.rectify_epochs):
        set_train_frozen_state(learner_model)
        total_loss = 0
        for data in retain_loader:
            optimizer_rectify.zero_grad()
            users, pos_bundles = data[0].to(device), data[1].to(device)
            
            neg_bundles = strict_candidate_sampling(users, num_bundles, clean_ub_graph, K=1).to(device)
            pos_out = learner_model(users.unsqueeze(1), pos_bundles.unsqueeze(1))
            neg_out = learner_model(users.unsqueeze(1), neg_bundles)
            
            pos_scores = pos_out[0].squeeze() if isinstance(pos_out, tuple) else pos_out.squeeze()
            neg_scores = neg_out[0].squeeze() if isinstance(neg_out, tuple) else neg_out.squeeze()
                
            loss_bpr = -torch.mean(F.logsigmoid(pos_scores - neg_scores))
            loss_bpr.backward() 
            
            optimizer_rectify.step()
            total_loss += loss_bpr.item()
            
        avg_loss = total_loss / len(retain_loader)
        
        eval_func = get_eval_score_func(learner_model)
        avg_ep_rank = np.mean(compute_fast_ranks(eval_func, forget_pairs))
        ep_score = compute_target_scores(eval_func, forget_pairs)
        ep_recall = compute_utility_metrics_fast(eval_func, test_minus_p, utility_mask_indices, num_bundles)
        
        curve_epochs.append(epoch + 1)
        curve_recalls.append(round(ep_recall, 4))
        curve_ranks.append(round(avg_ep_rank, 1))
        curve_scores.append(round(ep_score, 4))
        
        print(f"Epoch {epoch+1:03d} | L_BPR: {avg_loss:.4f} | Recall: {ep_recall:.4f} | Rank: {avg_ep_rank:.1f} | Score: {ep_score:.4f}")
        
    end_time = time.time()
    rectify_params = sum(p.numel() for p in learner_model.parameters() if p.requires_grad)

    param_shift = 0
    for name, param in learner_model.named_parameters():
        if param.requires_grad:
            param_shift += torch.sum((param.detach() - erase_state[name]) ** 2)
    param_shift = torch.sqrt(param_shift)

    curve_data = {
        "epoch": curve_epochs,
        "recall": curve_recalls,
        "rank": curve_ranks,
        "score": curve_scores
    }
    os.makedirs("./results", exist_ok=True)
    json_path = f"./results/ETRFIM_{dataset_name}_BGCN_curve.json"
    with open(json_path, "w") as f:
        json.dump(curve_data, f, indent=4)
    print(f"\n✅ [Success] Persistence Curve 数据已保存至: {json_path}")

    print("\n" + "="*60)
    print("📋TABLE 4: EFFICIENCY ANALYSIS DATA (ETR-FIM)")
    print("="*60)
    print(f" 🔪 Edited Params (Erase)     : {total_edited_params / 1e6:.6f} M")
    print(f" 🛠️ Edited Params (Rectify)   : {rectify_params / 1e6:.4f} M (Full Backbone Updated)")
    print(f" ⏱️ Offline Time (Total)      : {(end_time - start_time) / 60:.2f} mins")
    print(f" 📈 Recovery Parameter Shift  : {param_shift.item():.4f} (L2 dist: Erase -> Final)")
    print("="*60 + "\n")

    save_dir = "./final_weights"
    os.makedirs(save_dir, exist_ok=True)
    torch.save(learner_model.state_dict(), os.path.join(save_dir, save_filename))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Top-Tier Standard ETR-FIM Baseline (BGCN)")
    parser.add_argument('-d', '--dataset', type=str, default='MealRec+H')
    
    parser.add_argument('--mask_ratio', type=float, default=0.003)
    parser.add_argument('--erase_epochs', type=int, default=3)
    parser.add_argument('--lr_erase', type=float, default=5e-4)
    
    parser.add_argument('--rectify_epochs', type=int, default=20)
    parser.add_argument('--lr_rectify', type=float, default=3e-4)

    args = parser.parse_args()
    main(args)