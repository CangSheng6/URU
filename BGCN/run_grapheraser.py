#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import copy
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import scipy.sparse as sp
from torch.utils.data import DataLoader, TensorDataset
import setproctitle

try:
    from utility import Datasets
except ImportError:
    pass

try:
    from models.CrossCBR import CrossCBR
except ImportError:
    CrossCBR = None

try:
    from models.MultiCBR import MultiCBR
except ImportError:
    MultiCBR = None

try:
    from model import BGCN, BGCN_Info
    import dataset as bgcn_dataset
    from config import CONFIG
    from loss import BPRLoss
except ImportError:
    BGCN = None
    BPRLoss = None


def get_shard_data(full_lil_matrix, user_indices):
    shard_matrix = sp.lil_matrix(full_lil_matrix.shape)
    for u in user_indices:
        shard_matrix.rows[u] = copy.deepcopy(full_lil_matrix.rows[u])
        shard_matrix.data[u] = copy.deepcopy(full_lil_matrix.data[u])
    return shard_matrix.tocsr()

def get_shard_bi_graph(full_bi_lil, active_bundles):
    shard_bi_matrix = sp.lil_matrix(full_bi_lil.shape)
    for b in active_bundles:
        shard_bi_matrix.rows[b] = copy.deepcopy(full_bi_lil.rows[b])
        shard_bi_matrix.data[b] = copy.deepcopy(full_bi_lil.data[b])
    return shard_bi_matrix.tocsr()

def strict_negative_sampling(users, num_bundles, interaction_matrix):
    users_np = users.cpu().numpy()
    neg_bundles = np.zeros(len(users_np), dtype=np.int64)
    for i, u in enumerate(users_np):
        pos_items = interaction_matrix.indices[interaction_matrix.indptr[u]:interaction_matrix.indptr[u+1]]

        if len(pos_items) >= num_bundles - 1:
            candidate = np.setdiff1d(np.arange(num_bundles), pos_items, assume_unique=True)
            neg_bundles[i] = np.random.choice(candidate) if len(candidate) > 0 else 0
            continue
            
        while True:
            neg = np.random.randint(0, num_bundles)
            if neg not in pos_items:
                neg_bundles[i] = neg
                break
    return torch.LongTensor(neg_bundles)

@torch.no_grad()
def fast_shard_eval(u_emb, b_emb, val_pairs_clean, shard_users, train_mask_csr, k=20):
    if len(val_pairs_clean) == 0: return 0.0
    shard_users_set = set(shard_users.tolist())
    
    user2pos = {}
    for u, b in val_pairs_clean:
        if u in shard_users_set:
            if u not in user2pos: user2pos[u] = []
            user2pos[u].append(b)
            
    if not user2pos: return 0.0

    users_list = list(user2pos.keys())
    u_t = torch.LongTensor(users_list).to(u_emb.device)
    scores = torch.matmul(u_emb[u_t], b_emb.T)

    for idx, u in enumerate(users_list):
        train_items = train_mask_csr.indices[train_mask_csr.indptr[u]:train_mask_csr.indptr[u+1]]
        scores[idx, train_items] = -float('inf')

    _, top_indices = torch.topk(scores, k, dim=1)
    top_indices = top_indices.cpu().numpy()

    recalls = []
    for idx, u in enumerate(users_list):
        pos = user2pos[u]
        hits = np.isin(top_indices[idx], pos).sum()
        recalls.append(hits / len(pos))
        
    return np.mean(recalls)

def main(args):
    dataset_name = args.dataset
    setproctitle.setproctitle(f"GraphEraser_Baseline_{dataset_name}_{args.model}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    SEED = 2026
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"🚀 正在初始化 GraphEraser-style SISA Baseline on {args.model} | Dataset: {dataset_name}...")

    conf = {}
    assist_data = None
    val_pairs = []
    
    if args.model in ["CrossCBR", "MultiCBR"]:
        conf = yaml.safe_load(open("./config.yaml"))[dataset_name]
        conf["dataset"] = dataset_name
        conf["model"] = args.model
        conf["device"] = device
        
        dataset_orig = Datasets(conf)
        num_users = dataset_orig.num_users
        num_bundles = dataset_orig.num_bundles
        conf["num_users"] = num_users
        conf["num_bundles"] = num_bundles
        conf["num_items"] = dataset_orig.num_items
        
        orig_ub_graph, ui_graph, bi_graph = dataset_orig.graphs
        val_pairs, _ = dataset_orig.get_ub("tune")
        
        conf["embedding_size"] = conf["embedding_sizes"][0]
        conf["l2_reg"] = args.l2_reg
        conf["num_layers"] = conf["num_layerss"][0]
        conf["c_lambda"] = conf["c_lambdas"][0]
        conf["c_temp"] = conf["c_temps"][0]
        
        if args.model == "CrossCBR":
            conf["item_level_ratio"] = conf["item_level_ratios"][0]
            conf["bundle_level_ratio"] = conf["bundle_level_ratios"][0]
            conf["bundle_agg_ratio"] = conf["bundle_agg_ratios"][0]
        elif args.model == "MultiCBR":
            conf["UB_ratio"] = conf["UB_ratios"][0]
            conf["UI_ratio"] = conf["UI_ratios"][0]
            conf["BI_ratio"] = conf["BI_ratios"][0]
            
    elif args.model == "BGCN":
        dataset_name = args.dataset
        if dataset_name not in CONFIG:
            raise ValueError(f"🚨 致命错误：在 config.py 中未找到数据集 {dataset_name} 的配置！")
        current_conf = CONFIG[dataset_name]

        task_type = current_conf.get('eval_task', 'tune')
        bundle_train_data, bundle_test_data, item_data, assist_data = \
            bgcn_dataset.get_dataset(current_conf, task=task_type)
            
        num_users = bundle_train_data.num_users
        num_bundles = bundle_train_data.num_bundles
        
        orig_ub_graph = bundle_train_data.ground_truth_u_b
        ui_graph = item_data.ground_truth_u_i
        bi_graph = assist_data.ground_truth_b_i
        
        if hasattr(bundle_test_data, 'U_B_pairs'):
            val_pairs = bundle_test_data.U_B_pairs
        elif hasattr(bundle_test_data, 'test_pairs'):
            val_pairs = bundle_test_data.test_pairs
        else:
            val_pairs = []
    else:
        raise ValueError(f"❌ 不支持的模型类型: {args.model}")

    unlearn_path = f"./unlearn_data/{dataset_name}/train_p.npy"
    forget_pairs = np.load(unlearn_path)
    forget_pairs_set = set(tuple(x) for x in forget_pairs)

    clean_u_b_lil = orig_ub_graph.tolil()
    for u, b in forget_pairs:
        clean_u_b_lil[int(u), int(b)] = 0.0
        
    clean_ub_graph = clean_u_b_lil.tocsr()
    
    clean_pairs = []
    for u in range(num_users):
        pos_bundles = clean_ub_graph.indices[clean_ub_graph.indptr[u]:clean_ub_graph.indptr[u+1]]
        for b in pos_bundles:
            clean_pairs.append([u, b])
            
    val_pairs_clean = [(u, b) for u, b in val_pairs if (u, b) not in forget_pairs_set]
    print(f"✅ 物理净化完成！底层靶点已切断，验证集已剥离靶点。")

    all_users = np.random.permutation(num_users)
    user_shards = np.array_split(all_users, args.num_shards)

    partition_dir = f"./partition/{dataset_name}"
    os.makedirs(partition_dir, exist_ok=True)
    partition_path = os.path.join(partition_dir, f"{args.model}_K{args.num_shards}_partition.npy")
    np.save(partition_path, np.array(user_shards, dtype=object), allow_pickle=True)
    
    user2shard = {int(u): shard_id for shard_id, u_array in enumerate(user_shards) for u in u_array}
    affected_shards = set(user2shard[int(u)] for u, b in forget_pairs)
        
    print(f"🔍 SISA 靶点分析：遗忘集分布在 {len(affected_shards)} / {args.num_shards} 个分片中。Partition 已存至 {partition_path}")

    ensemble_state_dicts = {}
    shard_statistics = {}

    teacher_path = f"./final_weights/Teacher_{args.model}_{dataset_name}_Full.pth"
    if not os.path.exists(teacher_path):
        raise FileNotFoundError(f"🚨 找不到 Teacher 权重 {teacher_path}！")
        
    bi_lil = bi_graph.tolil()

    checkpoint = torch.load(teacher_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    teacher_conf = checkpoint.get("config", {})

    for shard_id in range(args.num_shards):
        print(f"\n" + "="*60)
        current_user_shard = user_shards[shard_id]
        
        shard_ub_graph = get_shard_data(clean_u_b_lil, current_user_shard)
        shard_ui_graph = get_shard_data(ui_graph.tolil(), current_user_shard)
        
        active_bundles = np.unique(shard_ub_graph.nonzero()[1])
        shard_bi_graph = get_shard_bi_graph(bi_lil, active_bundles)

        shard_statistics[f"shard_{shard_id}"] = {
            "num_users": len(current_user_shard),
            "num_edges": shard_ub_graph.nnz,
            "num_bundles": len(active_bundles),
            "affected": shard_id in affected_shards
        }
        
        if args.model == "MultiCBR":
            shard_model = MultiCBR(conf, [shard_ub_graph, shard_ui_graph, shard_bi_graph]).to(device)
        elif args.model == "BGCN":
            emb_size = teacher_conf.get("embedding_size", current_conf.get("embedding_size", 64))
            num_layers = teacher_conf.get("num_layers", 2)
            
            decays = current_conf.get('decays', [0.0])[0]
            msg_drop = current_conf.get('message_dropouts', [0.0])[0]
            node_drop = current_conf.get('node_dropouts', [0.0])[0]
            
            info = BGCN_Info(emb_size, decays, msg_drop, node_drop, num_layers)
            shard_model = BGCN(info, assist_data, [shard_ub_graph, shard_ui_graph, shard_bi_graph], device).to(device)
            
        load_msg = shard_model.load_state_dict(state_dict, strict=False)

        critical_keys = ["user_embedding", "bundle_embedding", "item_embedding"]
        bad_missing = [k for k in load_msg.missing_keys if any(x in k for x in critical_keys)]
        
        if len(bad_missing) > 0:
            raise RuntimeError(f"🚨 Shard [{shard_id}] 致命错误: 核心嵌入层参数缺失！\n缺失详情: {bad_missing}")
        elif len(load_msg.missing_keys) > 0 or len(load_msg.unexpected_keys) > 0:
            print(f"⚠️ Shard [{shard_id}] 权重辅助字段不匹配 (属正常现象): Missing {len(load_msg.missing_keys)} | Unexpected {len(load_msg.unexpected_keys)}")
        
        def extract_embeddings_safe(m):
            with torch.no_grad():
                if args.model == "BGCN":
                    u, b = m.get_all_embeddings()
                    if hasattr(m, 'items_feature'):
                        i = m.items_feature
                    elif hasattr(m, 'item_embedding'):
                        i = m.item_embedding.weight
                    else:
                        i = m.embedding_dict['item_emb']
                elif args.model == "MultiCBR":
                    u, b = m.get_multi_modal_representations(test=True)
                    i = m.items_feature if hasattr(m, 'items_feature') else m.item_embedding.weight
                elif args.model == "CrossCBR":
                    rs = m.propagate(test=True)
                    u = rs[0][-1] if isinstance(rs[0], list) else rs[0]
                    b = rs[1][-1] if isinstance(rs[1], list) else rs[1]
                    i = m.items_feature if hasattr(m, 'items_feature') else m.item_embedding.weight
            return u, b, i

        if shard_id not in affected_shards:
            print(f"🟢 Shard [{shard_id}] 为安全分片 (无靶点)，直接继承 Teacher 表征。")
            shard_model.eval()
            u_e, b_e, i_e = extract_embeddings_safe(shard_model)
            
            ensemble_state_dicts[f"shard_{shard_id}"] = {
                "u_emb": u_e.cpu(),
                "b_emb": b_e.cpu(),
                "i_emb": i_e.cpu(),
                "user_ids": current_user_shard.tolist(),
                "state_dict": copy.deepcopy(shard_model.state_dict())
            }
            continue
            
        print(f"🔥 Shard [{shard_id}] 🔴 [受损重训] - 启动 SISA 局部微调...")
        
        shard_pairs = [pair for pair in clean_pairs if pair[0] in current_user_shard]
        shard_loader = DataLoader(
            TensorDataset(torch.LongTensor([p[0] for p in shard_pairs]), 
                          torch.LongTensor([p[1] for p in shard_pairs])),
            batch_size=args.batch_size, shuffle=True, drop_last=False, pin_memory=True
        )
        
        optimizer = torch.optim.Adam(shard_model.parameters(), lr=args.lr)
        
        best_recall = -1.0 
        patience = 0
        best_state = None
        
        for epoch in range(args.shard_epochs):
            shard_model.train()
            total_loss = 0.0

            if args.model == "BGCN" and BPRLoss is not None:
                loss_func = BPRLoss('mean')
            
            for users, pos_bundles in shard_loader:
                users = users.to(device)
                pos_bundles = pos_bundles.to(device)
                neg_bundles = strict_negative_sampling(users, num_bundles, shard_ub_graph).to(device)
                
                optimizer.zero_grad()
                for param in shard_model.parameters(): param.requires_grad = True
                
                with torch.enable_grad():
                    if args.model == "BGCN":
                        users_input = users.unsqueeze(1) if users.dim() == 1 else users
                        bundles_input = torch.stack([pos_bundles, neg_bundles], dim=1)

                        modelout = shard_model(users_input, bundles_input)
                        loss = loss_func(modelout, batch_size=len(users))
                    else:
                        loss = None
                        try:
                            if hasattr(shard_model, 'cal_loss'):
                                res = shard_model.cal_loss(users, pos_bundles, neg_bundles)
                                loss = res[0] if isinstance(res, tuple) else res
                        except Exception:
                            pass
                            
                        if loss is None:
                            if hasattr(shard_model, 'get_multi_modal_representations'):
                                u_emb, b_emb = shard_model.get_multi_modal_representations(test=False)
                            else:
                                rs = shard_model.propagate(test=False)
                                u_emb = rs[0][-1] if isinstance(rs[0], list) else rs[0]
                                b_emb = rs[1][-1] if isinstance(rs[1], list) else rs[1]
                                
                            pos_scores = torch.sum(u_emb[users] * b_emb[pos_bundles], dim=1)
                            neg_scores = torch.sum(u_emb[users] * b_emb[neg_bundles], dim=1)
                            bpr_loss = -torch.mean(F.logsigmoid(pos_scores - neg_scores))
                            
                            u_e_batch, pos_e, neg_e = u_emb[users], b_emb[pos_bundles], b_emb[neg_bundles]
                            reg_loss = (1/2) * (u_e_batch.norm(2).pow(2) + pos_e.norm(2).pow(2) + neg_e.norm(2).pow(2)) / len(users)
                            
                            loss = bpr_loss + args.l2_reg * reg_loss
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(shard_model.parameters(), max_norm=5.0)
                optimizer.step()
                total_loss += loss.item()
                
            avg_loss = total_loss / len(shard_loader)

            shard_model.eval()
            u_e_eval, b_e_eval, _ = extract_embeddings_safe(shard_model)
            current_recall = fast_shard_eval(u_e_eval, b_e_eval, val_pairs_clean, current_user_shard, shard_ub_graph)
            
            print(f"   Epoch {epoch:02d} | Loss: {avg_loss:.4f} | Local Recall@20: {current_recall:.4f}")
                
            if current_recall > best_recall:
                best_recall = current_recall
                patience = 0
                best_state = copy.deepcopy(shard_model.state_dict())
            else:
                patience += 1
                if patience >= args.patience:
                    print(f"   🛑 触发早停! Shard {shard_id} 锁定最佳 Recall@20: {best_recall:.4f}")
                    break

        final_state = copy.deepcopy(best_state) if best_state else copy.deepcopy(shard_model.state_dict())
        shard_model.load_state_dict(final_state)
            
        shard_model.eval()
        u_e, b_e, i_e = extract_embeddings_safe(shard_model)
            
        ensemble_state_dicts[f"shard_{shard_id}"] = {
            "u_emb": u_e.cpu(),
            "b_emb": b_e.cpu(),
            "i_emb": i_e.cpu(),
            "user_ids": current_user_shard.tolist(),
            "state_dict": final_state
        }
        print(f"✅ Shard [{shard_id}] 隔离微调并提取特征完成！")

    save_package = {
        "config": {
            "num_shards": args.num_shards,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "epochs": args.shard_epochs,
            "patience": args.patience
        },
        "shard_statistics": shard_statistics, 
        "state_dicts": ensemble_state_dicts,
        "user2shard": user2shard,         
        "affected_shards": list(affected_shards)
    }
    
    save_path = f"./final_weights/GraphEraser_Baseline_{args.dataset}_{args.model}.pth"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(save_package, save_path)
    print(f"\n🎉 GraphEraser-style SISA(K={args.num_shards}) 已保存至: {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GraphEraser-style SISA Retraining Baseline")
    parser.add_argument('--model', type=str, default="BGCN", choices=["MultiCBR", "BGCN"])
    parser.add_argument('-d', '--dataset', type=str, default="MealRec+H")
    
    parser.add_argument('--num_shards', type=int, default=5)
    parser.add_argument('--shard_epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=20)
    
    parser.add_argument('--batch_size', type=int, default=2048)
    parser.add_argument('--lr', type=float, default=5e-4) 
    parser.add_argument('--l2_reg', type=float, default=1e-4)
    args = parser.parse_args()
    main(args)