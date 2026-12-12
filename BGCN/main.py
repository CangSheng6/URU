#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import time
import copy
import json
import random
import platform
import subprocess
from itertools import product

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
import setproctitle

import dataset
from model import BGCN, BGCN_Info
from utils import check_overfitting, early_stop, logger
from train import train
from metric import Recall, NDCG, MRR
from config import CONFIG
from test import test
import loss

def get_git_revision_hash():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL).decode('ascii').strip()
    except Exception:
        return "N/A"

def set_seed(seed=2026):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True, warn_only=False)

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

class AAAIEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.floating, np.bool_)): return obj.item()
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, (set, tuple)): return list(obj)
        try: return super().default(obj)
        except: return str(obj)

def get_cmd():
    parser = argparse.ArgumentParser()
    parser.add_argument("-g", "--gpu", default="0", type=str, help="which gpu to use")
    parser.add_argument("-d", "--dataset", default="MealRec+H", type=str, help="which dataset to use")
    parser.add_argument("-m", "--model", default="BGCN", type=str, help="which model to use")
    parser.add_argument("-i", "--info", default="", type=str, help="any auxilary info")
    parser.add_argument("-mode", "--mode", default="clean", type=str, choices=["clean", "oracle", "unlearn"], help="Core data mode")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs for a short check")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    return args

def main():
    args = get_cmd()
    SEED = 2026
    set_seed(SEED)
    GIT_HASH = get_git_revision_hash()
    
    train_generator = torch.Generator().manual_seed(SEED)
    test_generator = torch.Generator().manual_seed(SEED + 1)
    
    dataset_name = args.dataset
    if dataset_name not in CONFIG:
        raise ValueError(f"🚨 致命错误：未找到 {dataset_name} 的配置！")
        
    current_conf = copy.deepcopy(CONFIG[dataset_name])
    if args.epochs is not None:
        current_conf["epochs"] = args.epochs
    current_conf['gpu_id'] = args.gpu
    current_conf['note'] = args.info
    current_conf['model'] = args.model
    current_conf['dataset_name'] = dataset_name
    
    mode_to_algorithm = {"clean": "Teacher", "oracle": "Oracle", "unlearn": "Unlearn"}
    current_conf["algorithm"] = mode_to_algorithm.get(args.mode, "Teacher")
    
    if args.mode == "clean":
        current_conf["graph_type"] = "clean"
    elif args.mode in ["oracle", "unlearn"]:
        current_conf["graph_type"] = "retain"
    else:
        current_conf["graph_type"] = "clean"

    setproctitle.setproctitle(f"Train_{current_conf['model']}_{dataset_name}_{args.mode}")
    os.environ["CUDA_VISIBLE_DEVICES"] = current_conf['gpu_id']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"🚀 初始化 BGCN {args.mode.upper()}...")

    bundle_train_data, bundle_test_data, item_data, assist_data = \
            dataset.get_dataset(current_conf, task=current_conf['eval_task'])

    train_loader = DataLoader(bundle_train_data, 1024, True, num_workers=8, pin_memory=True, 
                              worker_init_fn=seed_worker, generator=train_generator, persistent_workers=True)
    test_loader = DataLoader(bundle_test_data, 1024, False, num_workers=4, pin_memory=True, 
                             worker_init_fn=seed_worker, generator=test_generator, persistent_workers=True)

    ub_graph = bundle_train_data.ground_truth_u_b
    ui_graph = item_data.ground_truth_u_i
    bi_graph = assist_data.ground_truth_b_i

    metrics = [Recall(20), NDCG(20), Recall(40), NDCG(40), Recall(80), NDCG(80)]
    TARGET = 'Recall@20'
    loss_func = loss.BPRLoss('mean')

    time_path = time.strftime("%y%m%d-%H%M%S", time.localtime(time.time()))

    global_best_recall = -1.0
    global_best_result_dict = {}
    total_params_logged = 0
    total_flops_logged = "N/A"

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        gpu_name = torch.cuda.get_device_name(0)
    else:
        gpu_name = "CPU"

    env_fingerprint = {
        "OS": f"{platform.system()} {platform.release()}",
        "Python": platform.python_version(),
        "PyTorch": torch.__version__,
        "NumPy": np.__version__,
        "CUDA": torch.version.cuda if torch.cuda.is_available() else "N/A",
        "cuDNN": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else "N/A"
    }

    print(f"🔥 参数矩阵寻优 (硬件: {gpu_name})...")
    start_time = time.time()
    
    for lr, decay, message_dropout, node_dropout \
            in product(current_conf['lrs'], current_conf['decays'], current_conf['message_dropouts'], current_conf['node_dropouts']):

        visual_path = os.path.join(current_conf['visual'], dataset_name,  
                                   f"{current_conf['model']}_{args.mode}", 
                                   f"{time_path}@{current_conf['note']}", 
                                   f"lr{lr}_decay{decay}_medr{message_dropout}_nodr{node_dropout}")

        log = logger.Logger(os.path.join(current_conf['log'], dataset_name, 
            f"{current_conf['model']}_{args.mode}", f"lr{lr}_decay{decay}"), 'best', checkpoint_target=TARGET)

        if current_conf['model'] == 'BGCN':
            graph = [ub_graph, ui_graph, bi_graph]
            info = BGCN_Info(64, decay, message_dropout, node_dropout, 2)
            model = BGCN(info, assist_data, graph, device, pretrain=None).to(device)
        else:
            raise ValueError(f"未知的骨干网络: {current_conf['model']}")

        if total_params_logged == 0:
            total_params_logged = sum(p.numel() for p in model.parameters() if p.requires_grad)
            try:
                from thop import profile
                mock_users = torch.randint(0, current_conf['num_users'], (1024, 1)).to(device)
                mock_bundles = torch.randint(0, current_conf['num_bundles'], (1024, 2)).to(device)
                mock_batch = [mock_users, mock_bundles]
                macs, _ = profile(model, inputs=(mock_batch,), verbose=False)
                total_flops_logged = f"{macs * 2 / 1e9:.2f} GFLOPs" # 1 MAC ≈ 2 FLOPs
            except Exception as e:
                total_flops_logged = "N/A (Skipped by Profile Error)"

            print("\n" + "="*50)
            print(f"📊 [网络拓扑探测] 参数量: {total_params_logged:,} | 算力消耗: {total_flops_logged}")
            print("="*50 + "\n")

        op = optim.Adam(model.parameters(), lr=lr)
        env = {'lr': lr, 'op': str(op).split(' ')[0], 'dataset': dataset_name, 'model': current_conf['model']}

        if current_conf['sample'] == 'hard' and 'conti_train' in current_conf:
            model.load_state_dict(torch.load(current_conf['conti_train']))

        log.update_modelinfo(info, env, metrics)

        patience_counter = 0
        local_best_recall = -1.0
        local_best_epoch = -1
        local_best_state_dict = None
        
        logger_closed = False
        
        try:
            early = current_conf['early']  
            train_writer = SummaryWriter(log_dir=visual_path, comment='train')
            test_writer = SummaryWriter(log_dir=visual_path, comment='test') 
            
            try:
                for epoch in range(current_conf['epochs']):
                    trainloss = train(model, epoch+1, train_loader, op, device, current_conf, loss_func)
                    train_writer.add_scalars('loss/single', {"loss": trainloss}, epoch)

                    if epoch % current_conf['test_interval'] == 0:  
                        output_metrics = test(model, test_loader, device, current_conf, metrics)
                        for metric in output_metrics:
                            test_writer.add_scalars('metric/all', {metric.get_title(): metric.metric}, epoch)
                            if metric == output_metrics[0]:
                                test_writer.add_scalars('metric/single', {metric.get_title(): metric.metric}, epoch)

                        log.update_log(metrics, model) 

                        current_recall = output_metrics[0].metric
                        if current_recall > local_best_recall:
                            local_best_recall = current_recall
                            local_best_epoch = epoch
                            local_best_state_dict = copy.deepcopy(model.state_dict())
                            patience_counter = 0
                        else:
                            patience_counter += 1

                        if patience_counter >= 20:
                            print(f'🛑 触发早停！核心指标已连续 20 轮未创新高。')
                            break
            finally:
                train_writer.close()
                test_writer.close()

            if local_best_state_dict is None:
                raise RuntimeError("🚨 验证失效：未能捕获任何有效指标。")

            model.load_state_dict(local_best_state_dict)
            best_epoch_num = local_best_epoch
            
            print(f"🔍 [Final Eval] 重载 Epoch {best_epoch_num} 最佳权重进行测算 (LR:{lr}, Decay:{decay})...")
            final_metrics = test(model, test_loader, device, current_conf, metrics)
            
            final_recall20 = final_metrics[0].metric 
            final_ndcg20 = final_metrics[1].metric
            
            if final_recall20 > global_best_recall:
                global_best_recall = final_recall20

                checkpoint = {
                    "epoch": best_epoch_num,
                    "recall": final_recall20,
                    "ndcg": final_ndcg20,
                    "args_trace": vars(args),
                    "hyperparameters": {"lr": lr, "decay": decay, "message_dropout": message_dropout, "node_dropout": node_dropout},
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": op.state_dict()
                }
                
                save_dir = current_conf.get("checkpoint_dir", "./final_weights")
                os.makedirs(save_dir, exist_ok=True)

                if args.mode == "oracle": save_name = f"Oracle_{current_conf['model']}_{dataset_name}"
                else: save_name = f"Teacher_{current_conf['model']}_{dataset_name}_Full"
                    
                final_save_path = os.path.join(save_dir, save_name + ".pth")
                torch.save(checkpoint, final_save_path) 
                
                conf_save_path = os.path.join(save_dir, save_name + "_conf.json")
                with open(conf_save_path, "w") as f:
                    json.dump(current_conf, f, indent=4, cls=AAAIEncoder)
                    
                global_best_result_dict = {
                    "dataset": dataset_name, "model": current_conf['model'], "mode": args.mode,
                    "Recall_20": final_recall20, "NDCG_20": final_ndcg20, "best_epoch": best_epoch_num,
                    "best_hyperparams": {"lr": lr, "decay": decay, "message_dropout": message_dropout, "node_dropout": node_dropout},
                    "total_params": total_params_logged, "FLOPs": total_flops_logged,
                    "git_commit": GIT_HASH, "environment": env_fingerprint, "gpu_device": gpu_name
                }
                print(f"👑 [记录刷新] Recall@20: {final_recall20:.4f}, NDCG@20: {final_ndcg20:.4f} (LR:{lr}, Decay:{decay})")

            log.close_log(TARGET)
            logger_closed = True
            
        except RuntimeError as e:
            print(f"🚨 异常捕捉: {e}")
            raise e
        finally:
            if not logger_closed:
                try: log.close_log(TARGET)
                except: pass

    end_time = time.time()
    total_time_seconds = end_time - start_time
    total_time_minutes = total_time_seconds / 60

    print("="*50)
    print(f"⏱️ 核心耗时: {total_time_seconds:.2f} 秒 (约 {total_time_minutes:.2f} 分)")
    print("="*50)

    if torch.cuda.is_available(): peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    else: peak_memory_mb = 0.0

    if global_best_result_dict:
        global_best_result_dict["total_time_minutes"] = round(total_time_minutes, 2)
        global_best_result_dict["peak_memory_MB"] = round(peak_memory_mb, 2)
        
        result_dir = current_conf.get("result_dir", "./results")
        os.makedirs(result_dir, exist_ok=True)
        result_file = os.path.join(result_dir, f"results_{dataset_name}_{current_conf['model']}_{args.mode}.json")
        
        with open(result_file, "w") as f:
            json.dump(global_best_result_dict, f, indent=4, cls=AAAIEncoder)
        print(f"✅ {result_file}")

if __name__ == "__main__":
    main()