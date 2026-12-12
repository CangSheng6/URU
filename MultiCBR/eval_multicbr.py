#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import scipy.sparse as sp
import pandas as pd
import os
import yaml
import argparse
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import setproctitle
import random
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score, RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_validate

from utility import Datasets
from models.MultiCBR import MultiCBR
from gferaser_model import GFERaserModule

try:
    from model import BGCN, BGCN_Info
    import dataset as bgcn_dataset
    from config import CONFIG
except ImportError:
    print("⚠️ 提示: 未检测到 BGCN 依赖，BGCN 评估可能无法运行。")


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

def compute_bootstrap_ci(data, n_bootstraps=1000, ci=95, seed=2026):
    data = np.array(data)
    if len(data) == 0: return 0.0, 0.0
    rng = np.random.default_rng(seed)
    boot_means = np.array([np.mean(rng.choice(data, size=len(data), replace=True)) for _ in range(n_bootstraps)])
    lower = np.percentile(boot_means, (100 - ci) / 2)
    upper = np.percentile(boot_means, 100 - (100 - ci) / 2)
    mean_val = np.mean(data)
    return mean_val, (upper - lower) / 2.0

def compute_fast_ranks_and_margins(score_func, eval_pairs, unlearn_mask, batch_size=2048):
    ranks, margins = np.zeros(len(eval_pairs)), np.zeros(len(eval_pairs))
    for i in range(0, len(eval_pairs), batch_size):
        batch_pairs = eval_pairs[i:i+batch_size]
        u_batch, b_batch = batch_pairs[:, 0], batch_pairs[:, 1]
        uniq_u, inverse_indices = np.unique(u_batch, return_inverse=True)
        
        if len(uniq_u) == 0: continue
        
        scores = score_func(uniq_u)

        mask_vals = unlearn_mask[uniq_u]
        scores = torch.where(mask_vals >= 1e7, torch.finfo(scores.dtype).min, scores)
        
        target_scores = scores[inverse_indices, b_batch]
        batch_scores = scores[inverse_indices]
        
        batch_ranks = (batch_scores > target_scores.view(-1, 1)).sum(dim=1) + 1
        ranks[i:i+batch_size] = batch_ranks.cpu().numpy()
        
        temp_scores = batch_scores.clone()
        temp_scores[torch.arange(len(temp_scores)), b_batch] = torch.finfo(temp_scores.dtype).min
        neg_best = temp_scores.max(dim=1).values
        margins[i:i+batch_size] = (target_scores - neg_best).cpu().numpy()
    return ranks, margins

def calculate_multidim_mia_metrics(member_features, non_member_features, seed=2026):
    if len(member_features) == 0 or len(non_member_features) == 0:
        return 0.5, 0.5, 0.0
        
    X = np.vstack([member_features, non_member_features])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0) 
    y = np.concatenate([np.ones(len(member_features)), np.zeros(len(non_member_features))]).astype(np.int32)
    
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=seed)
    attacker = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', solver='adam', max_iter=1000, early_stopping=True, random_state=seed))

    scores = cross_validate(attacker, X, y, cv=cv, scoring=['roc_auc', 'accuracy', 'f1'])
    return np.mean(scores['test_roc_auc']), np.mean(scores['test_accuracy']), np.mean(scores['test_f1'])

def compute_utility_metrics(score_func, test_pairs, utility_mask, top_k=20):
    unique_users = np.unique(test_pairs[:, 0])
    ground_truth = {u:[] for u in unique_users}
    for u, b in test_pairs: ground_truth[u].append(b)
        
    recalls, ndcgs = [], []
    batch_size = 512
    for i in range(0, len(unique_users), batch_size):
        u_batch = unique_users[i:i+batch_size]
        scores = score_func(u_batch)

        mask_vals = utility_mask[u_batch]
        scores = torch.where(mask_vals >= 1e7, torch.finfo(scores.dtype).min, scores)
            
        for j, user_idx in enumerate(u_batch):
            pos_bundles = ground_truth[user_idx]
            if not pos_bundles: continue
            
            _, top_indices = torch.topk(scores[j], top_k)
            top_indices = top_indices.cpu().numpy()
            
            recalls.append(np.isin(top_indices, pos_bundles).sum() / len(pos_bundles))
            dcg = sum([1.0 / np.log2(idx + 2) for idx, item in enumerate(top_indices) if item in pos_bundles])
            idcg = sum([1.0 / np.log2(idx + 2) for idx in range(min(len(pos_bundles), top_k))])
            ndcgs.append(dcg / (idcg + 1e-8))
    
    rec_mean, rec_err = compute_bootstrap_ci(recalls)
    ndcg_mean, ndcg_err = compute_bootstrap_ci(ndcgs)
    
    return (rec_mean, rec_err), (ndcg_mean, ndcg_err)

def main(args):
    SEED = args.seed
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.backends.cudnn.deterministic = True
    
    MIA_TRIALS = 15 
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 正在加载 {args.model} 统一评估框架与环境...")

    dataset_name = args.dataset
    uru_checkpoint = {
        "MealRec+H": "MealRec+H_rank0.7_rep0.1/MultiCBR_URU_FULL_seed2026_ep85.pth",
        "Youshu": "Youshu_rank0.15_rep0.12/MultiCBR_URU_FULL_seed2026_ep100.pth",
        "NetEase": "NetEase_rank0.25_rep0.1/MultiCBR_URU_FULL_seed2026_ep20.pth",
    }.get(dataset_name)
    conf = yaml.safe_load(open("./config.yaml"))[dataset_name]
    conf["dataset"] = dataset_name
    conf["model"] = args.model
    conf["device"] = device
    
    if args.model in ["MultiCBR"]:
        dataset = Datasets(conf)
        conf["num_users"] = dataset.num_users
        conf["num_bundles"] = dataset.num_bundles
        conf["num_items"] = dataset.num_items
        
        conf["embedding_size"] = conf["embedding_sizes"][0]
        conf["l2_reg"] = conf["l2_regs"][0]
        conf["num_layers"] = conf["num_layerss"][0]
        conf["c_lambda"] = conf["c_lambdas"][0]
        conf["c_temp"] = conf["c_temps"][0]
        
        conf["UB_ratio"] = conf["UB_ratios"][0]
        conf["UI_ratio"] = conf["UI_ratios"][0]
        conf["BI_ratio"] = conf["BI_ratios"][0]

        ub_graph, ui_graph, bi_graph = dataset.graphs

    elif args.model == "BGCN":
        bundle_train_data, bundle_test_data, item_data, assist_data = \
            bgcn_dataset.get_dataset(CONFIG['path'], CONFIG['dataset_name'], task=CONFIG['task'])
            
        ub_graph = bundle_train_data.ground_truth_u_b 
        ui_graph = item_data.ground_truth_u_i      
        bi_graph = assist_data.ground_truth_b_i
        
        conf["num_users"] = bundle_train_data.num_users
        conf["num_bundles"] = bundle_train_data.num_bundles
        conf["num_items"] = item_data.num_items
        conf["embedding_size"] = 64  

    norm_lap_ub = compute_normalized_laplacian(ub_graph)
    norm_ub_adj_tensor = convert_csr_to_sparse_tensor(norm_lap_ub).to(device)
    
    unlearn_base = f"./unlearn_data/{dataset_name}"

    forget_pairs = np.load(f"{unlearn_base}/train_p.npy")        
    train_minus_p = np.load(f"{unlearn_base}/train_minus_p.npy")
    forget_bundles = np.load(f"{unlearn_base}/forget_bundles.npy")

    test_pairs, _ = dataset.get_ub("test")
    test_pairs = np.array(test_pairs)
    test_forget_mask = np.isin(test_pairs[:, 1], forget_bundles)
    test_p_pairs = test_pairs[test_forget_mask]          
    test_minus_p = test_pairs[~test_forget_mask]   

    try:
        val_pairs, _ = dataset.get_ub("val")
        val_pairs = np.array(val_pairs)
    except Exception:
        val_pairs = np.empty((0, 2), dtype=int)
        
    num_users, num_bundles = ub_graph.shape
        
    utility_mask, unlearn_mask = torch.zeros((num_users, num_bundles), device=device), torch.zeros((num_users, num_bundles), device=device)
    for u, b in train_minus_p: utility_mask[u, b], unlearn_mask[u, b] = 1e8, 1e8
    for u, b in forget_pairs: utility_mask[u, b] = 1e8
    
    sample_size = min(len(forget_pairs), len(test_minus_p), len(test_p_pairs))

    setups = [
        {
            "name": "Teacher (Upper Bound)", 
            "model_weight": f"./final_weights/Teacher_{args.model}_{dataset_name}_Full.pth", 
            "use_filter": False
        },
        {
            "name": "Oracle (Golden Standard)", 
            "model_weight": f"./final_weights/Oracle_{args.model}_{dataset_name}.pth", 
            "use_filter": False
        },
        {
            "name": "GraphEraser (Baseline)", 
            "model_weight": f"./final_weights/GraphEraser_Baseline_{dataset_name}_{args.model}.pth",
            "use_filter": False
        },
        {
            "name": "GNNDelete (Baseline)", 
            "model_weight": f"./final_weights/Teacher_{args.model}_{dataset_name}_Full.pth", 
            "use_filter": True, 
            "filter_weight": f"./final_weights/GNNDelete_Baseline_{dataset_name}_{args.model}.pth"
        },
        {
            "name": "IFRU (Baseline)", 
            "model_weight": f"./final_weights/IFRU_Baseline_{dataset_name}_{args.model}.pth", 
            "use_filter": False 
        },
        {
            "name": "ETR-FIM (Baseline)", 
            "model_weight": f"./final_weights/ETRFIM_Baseline_{dataset_name}.pth", 
            "use_filter": False 
        },
        {
            "name": "URU", 
            "model_weight": f"./final_weights/Teacher_{args.model}_{dataset_name}_Full.pth", 
            "use_filter": True, 
            "filter_weight": os.path.join("./final_weights", uru_checkpoint or "")
        },
    ]
        

    if uru_checkpoint is None:
        setups = [setup for setup in setups if setup["name"] != "URU"]

    if getattr(args, 'filter_ckpt', None) is not None:
        base_teacher = f"./final_weights/Teacher_{args.model}_{dataset_name}_Full.pth"
            
        setups = [{
            "name": f"URU (Pareto Trajectory)", 
            "model_weight": base_teacher, 
            "use_filter": True, 
            "filter_weight": args.filter_ckpt
        }]
        
    print("\n" + "="*205)
    print(f"{'Method':<25} | {'Recall@20':<10} | {'RFG (%)↓':<10} | {'T-Rank↑':<10} | {'FR@20(%)↑':<10} | {'MIA(AUC/Acc/Adv/F1)↓':<42} | {'U-Drift↓':<10} | {'B-Cos↑':<10}")
    print("-" * 205)

    all_results = []
    case_study_tracker = {}

    has_mia_data = len(forget_pairs) > 0 and len(test_minus_p) > 0
    if has_mia_data:
        MIA_SAMPLE_SIZE = min(len(forget_pairs), 512)

        if len(val_pairs) > 0:
            all_positives_set = set(map(tuple, np.vstack([train_minus_p, forget_pairs, test_pairs, val_pairs])))
        else:
            all_positives_set = set(map(tuple, np.vstack([train_minus_p, forget_pairs, test_pairs])))


    for setup in setups:
        name = setup["name"]
        # Draw MIA pairs for every evaluation slot, including missing checkpoints.
        if has_mia_data:
            matched_nm_pairs = []
            for u in forget_pairs[:MIA_SAMPLE_SIZE, 0]:
                MAX_TRIAL = 100
                for _ in range(MAX_TRIAL):
                    b_neg = random.randint(0, num_bundles - 1)
                    if (u, b_neg) not in all_positives_set:
                        matched_nm_pairs.append([u, b_neg])
                        break
                else:
                    continue


        
        abs_drift_u, bundle_cos = 0.0, 1.0
        drift_str, b_cos_str = "0.000", "1.000"
        
        if "GraphEraser" in name:
            try:
                pkg = torch.load(setup["model_weight"], map_location=device)

                u_emb_global = torch.zeros((conf["num_users"], conf["embedding_size"])).to(device)
                b_emb_sum = torch.zeros((conf["num_bundles"], conf["embedding_size"])).to(device)
                b_count = 0
                
                for sid, d in pkg["state_dicts"].items():
                    u_idx = d["user_ids"]
                    u_emb_shard = d["u_emb"].to(device)

                    u_emb_global[u_idx] = u_emb_shard[u_idx]

                    b_emb_sum += d["b_emb"].to(device)
                    b_count += 1
                    
                orig_u_emb = u_emb_global
                orig_b_emb = b_emb_sum / b_count
                
            except Exception as e:
                print(f"{name:<25} | [GraphEraser Stitch Error] 跳过: {e}")
                continue
                
        else:
            if args.model == "MultiCBR":
                learner_model = MultiCBR(conf, dataset.graphs).to(device)
            elif args.model == "BGCN":
                info = BGCN_Info(64, CONFIG['decays'][0], CONFIG['message_dropouts'][0], CONFIG['node_dropouts'][0], 2)
                learner_model = BGCN(info, assist_data, [ub_graph, ui_graph, bi_graph], device).to(device)
                
            try:
                checkpoint = torch.load(setup["model_weight"], map_location=device)
                if "model_state_dict" in checkpoint: learner_model.load_state_dict(checkpoint["model_state_dict"], strict=False)
                else: learner_model.load_state_dict(checkpoint, strict=False)
            except Exception as e:
                print(f"{name:<25} | [Base Weights Error] 跳过: {e}")
                continue
                
            learner_model.eval()
            
            with torch.no_grad():
                if args.model == "MultiCBR":
                    orig_u_emb, orig_b_emb = learner_model.get_multi_modal_representations(test=True)
                    orig_u_emb, orig_b_emb = orig_u_emb.detach(), orig_b_emb.detach()
                elif args.model == "BGCN":
                    orig_u_emb, orig_b_emb = learner_model.get_all_embeddings()
                    orig_u_emb, orig_b_emb = orig_u_emb.detach(), orig_b_emb.detach()

        if setup["use_filter"]:
            filter_module = GFERaserModule(dim=conf["embedding_size"]).to(device)
            
            try:
                ckpt_pkg = torch.load(setup["filter_weight"], map_location=device)
                if "model_state" in ckpt_pkg:
                    filter_module.load_state_dict(ckpt_pkg["model_state"], strict=False)
                    filter_module.ablation = ckpt_pkg.get("args", {}).get("ablation", "full")
                else:
                    filter_module.load_state_dict(ckpt_pkg, strict=False)

                if "GNNDelete" in name:
                    res_scale = 0.12
                elif "args" in ckpt_pkg and "res_scale" in ckpt_pkg["args"]:
                    res_scale = ckpt_pkg["args"]["res_scale"]
                else:
                    res_scale = 0.05
            except Exception as e:
                print(f"{name:<25} | ❌ [Filter Load Error] 跳过: {e}")
                continue
                
            filter_module.eval()
            with torch.no_grad():
                u_ctx_static = torch.sparse.mm(norm_ub_adj_tensor, orig_b_emb)
                b_ctx_static = torch.sparse.mm(norm_ub_adj_tensor.t(), orig_u_emb)
                static_u_input = torch.cat([orig_u_emb, u_ctx_static], dim=1).detach()
                static_b_input = torch.cat([orig_b_emb, b_ctx_static], dim=1).detach()

                delta_u_emb, delta_b_emb, _ = filter_module(static_u_input, static_b_input)

                final_u_emb = orig_u_emb + res_scale * delta_u_emb
                final_b_emb = orig_b_emb + res_scale * delta_b_emb
                
                abs_drift_u = torch.norm(final_u_emb - orig_u_emb, p=2, dim=1).mean().item()
                bundle_cos = F.cosine_similarity(final_b_emb, orig_b_emb, dim=1).mean().item()
                drift_str = f"{abs_drift_u:.3f}"
                b_cos_str = f"{bundle_cos:.3f}"
        else:
            final_u_emb, final_b_emb = orig_u_emb, orig_b_emb
            
        def score_func(u_idx, b_idx=None):
            if b_idx is None: return torch.matmul(final_u_emb[u_idx], final_b_emb.T)
            else: return torch.sum(final_u_emb[u_idx] * final_b_emb[b_idx], dim=1)

        with torch.no_grad():
            (rec_mean, rec_err), (ndcg_mean, ndcg_err) = compute_utility_metrics(score_func, test_minus_p, utility_mask)

            if len(test_p_pairs) > 0:
                (rec_p_mean, _), _ = compute_utility_metrics(score_func, test_p_pairs, utility_mask)
                rfg_score = (rec_mean - rec_p_mean) * 100.0  
                rfg_str = f"{rfg_score:.2f}%"
            else:
                rfg_score, rfg_str = 0.0, "N/A"

            eval_rdr_pairs = np.concatenate([forget_pairs, test_p_pairs], axis=0) if len(test_p_pairs) > 0 else forget_pairs
            ranks, margins = compute_fast_ranks_and_margins(score_func, eval_rdr_pairs, unlearn_mask, batch_size=2048)

            if "Teacher" in name or "Oracle" in name or "URU" in name:
                e_users = forget_pairs[:, 0]
                e_bundles = forget_pairs[:, 1]
                e_ranks = ranks[:len(forget_pairs)]

                unique_e_users = np.unique(e_users)
                top5_dict = {}
                batch_s = 512
                for i in range(0, len(unique_e_users), batch_s):
                    u_batch = unique_e_users[i:i+batch_s]
                    scores = score_func(u_batch)
                    mask_vals = utility_mask[u_batch]
                    scores = torch.where(mask_vals >= 1e7, torch.finfo(scores.dtype).min, scores)
                    _, top5_indices = torch.topk(scores, 5, dim=1)
                    top5_indices = top5_indices.cpu().numpy()
                    for j, uid in enumerate(u_batch):
                        top5_dict[uid] = top5_indices[j].tolist()

                for idx, (u, b) in enumerate(zip(e_users, e_bundles)):
                    if u not in case_study_tracker:
                        case_study_tracker[u] = {'target_b': b}
                    
                    if "Teacher" in name:
                        case_study_tracker[u]['teacher_rank'] = e_ranks[idx]
                    elif "Oracle" in name:
                        case_study_tracker[u]['oracle_top5'] = top5_dict[u]
                    elif "URU" in name:
                        case_study_tracker[u]['uru_rank'] = e_ranks[idx]
                        case_study_tracker[u]['uru_top5'] = top5_dict[u]

            avg_rank = np.mean(ranks[:len(forget_pairs)]) if len(forget_pairs) > 0 else 0.0
            
            valid_targets = ranks[:len(forget_pairs)]
            fr_20 = np.mean(valid_targets > 20) * 100 if len(valid_targets) > 0 else 0.0
            fr_str = f"{fr_20:.1f}%"

            if len(forget_pairs) > 0 and len(test_minus_p) > 0:
                u_tensors = torch.LongTensor(eval_rdr_pairs[:, 0]).to(device)
                b_tensors = torch.LongTensor(eval_rdr_pairs[:, 1]).to(device)
                raw_all_scores = score_func(u_tensors, b_tensors)
                
                mask_vals = unlearn_mask[u_tensors, b_tensors]
                all_scores = torch.where(mask_vals >= 1e7, torch.finfo(raw_all_scores.dtype).min, raw_all_scores).cpu().numpy()
                
                num_e = len(forget_pairs)
                ranks_e = ranks[:num_e]
                margins_e = margins[:num_e]
                log_ranks_e = np.log(ranks_e + 1.0)
                
                feats_e = np.column_stack([all_scores[:num_e], log_ranks_e, margins_e])

                fixed_nm_pairs = np.array(matched_nm_pairs)

                nm_ranks, nm_margins = compute_fast_ranks_and_margins(score_func, fixed_nm_pairs, unlearn_mask, batch_size=2048)
                nm_u = torch.LongTensor(fixed_nm_pairs[:, 0]).to(device)
                nm_b = torch.LongTensor(fixed_nm_pairs[:, 1]).to(device)
                nm_raw_scores = score_func(nm_u, nm_b)
                nm_mask_vals = unlearn_mask[nm_u, nm_b]
                nm_scores = torch.where(nm_mask_vals >= 1e7, torch.finfo(nm_raw_scores.dtype).min, nm_raw_scores).cpu().numpy()
                nm_feats = np.column_stack([nm_scores, np.log(nm_ranks + 1.0), nm_margins])

                trial_auc_e = []
                trial_acc_e = []
                trial_f1_e = []

                actual_sample_size = min(len(feats_e), len(nm_feats), 512)
                feats_member_sampled = feats_e[:actual_sample_size]
                feats_non_member_sampled = nm_feats[:actual_sample_size]
                
                for i in range(MIA_TRIALS):
                    auc_val, acc_val, f1_val = calculate_multidim_mia_metrics(
                        feats_member_sampled, 
                        feats_non_member_sampled, 
                        seed=args.seed + i
                    )
                    trial_auc_e.append(auc_val)
                    trial_acc_e.append(acc_val)
                    trial_f1_e.append(f1_val)

                mia_auc_mean, mia_auc_err = compute_bootstrap_ci(trial_auc_e)
                mia_acc_mean, mia_acc_err = compute_bootstrap_ci(trial_acc_e)
                mia_f1_mean, mia_f1_err = compute_bootstrap_ci(trial_f1_e)

                mia_adv_mean = 2.0 * mia_auc_mean - 1.0
                mia_adv_err = 2.0 * mia_auc_err

                mia_str = f"AUC:{mia_auc_mean:.3f} Acc:{mia_acc_mean:.3f} Adv:{mia_adv_mean:.3f} F1:{mia_f1_mean:.3f}"
            else:
                mia_str = "N/A"
                mia_adv_mean, mia_adv_err = 0.0, 0.0
                mia_f1_mean, mia_f1_err = 0.0, 0.0

            print(f"{name:<25} | {rec_mean:<10.4f} | {rfg_str:<10} | {avg_rank:<10.1f} | {fr_str:<10} | {mia_str:<42} | {drift_str:<10} | {b_cos_str:<10}")

            all_results.append({
                "Method": name,
                "Recall@20": f"{rec_mean:.4f}±{rec_err:.4f}",
                "NDCG@20": f"{ndcg_mean:.4f}±{ndcg_err:.4f}",
                "RFG(%)": round(rfg_score, 2),
                "T-Rank": round(avg_rank, 1),
                "FR@20(%)": round(fr_20, 2),
                "MIA-AUC": f"{mia_auc_mean:.4f}±{mia_auc_err:.4f}" if mia_str != "N/A" else "N/A",
                "MIA-Acc": f"{mia_acc_mean:.4f}±{mia_acc_err:.4f}" if mia_str != "N/A" else "N/A",
                "MIA-Adv": f"{mia_adv_mean:.4f}±{mia_adv_err:.4f}" if mia_str != "N/A" else "N/A",
                "MIA-F1": f"{mia_f1_mean:.4f}±{mia_f1_err:.4f}" if mia_str != "N/A" else "N/A",
                "U-Drift(L2)": round(abs_drift_u, 4),
                "B-Cos-Sim": round(bundle_cos, 4)
            })

    print("="*180)

    df = pd.DataFrame(all_results)
    csv_path = f"./results_MultiCBR_{args.dataset}_URU_Eval_seed{args.seed}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n✅ {csv_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="MultiCBR", choices=["MultiCBR", "BGCN"], help="基座模型")
    parser.add_argument('--seed', type=int, default=2026, help="Global random seed")
    parser.add_argument("--dataset", type=str, default="MealRec+H", help="数据集名称")
    parser.add_argument("--filter_ckpt", type=str, default=None, help="用于 Pareto 评估的特定权重路径")
    args = parser.parse_args()
    main(args)