#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import subprocess
import re
import numpy as np
import pandas as pd
import argparse

def evaluate_trajectory(model, dataset, max_epoch, rank, rep, ablation, seed):
    print("=" * 95)
    print(f"🎯 Normalized Average Pareto Trajectory: {model} on {dataset}")
    print(f"🔍 Focus: Average of [Recall, T-Rank, MIA-AUC]")
    print("=" * 95)

    ckpts = list(range(5, max_epoch + 1, 5))
    
    eval_script_map = {"MultiCBR": "eval_multicbr.py", "BGCN": "eval_bgcn.py"}
    eval_script = eval_script_map.get(model, "eval_multicbr.py")
    
    run_tag = ablation.upper()
    
    results = []
    case_study_logs = {}

    print(f"{'Epoch':<6} | {'Recall@20':<10} | {'T-Rank':<8} | {'FR@20(%)':<9} | {'AUC':<7} | {'Acc':<7} | {'U-Drift':<8} | {'B-Cos':<6}")
    print("-" * 105)

    for ep in ckpts:
        target_folder = f"{dataset}_rank{rank}_rep{rep}"
        ckpt_name = f"{model}_URU_{run_tag}_seed{seed}_ep{ep}.pth"
        
        weight_path = os.path.join("./final_weights", target_folder, ckpt_name)
        
        if not os.path.exists(weight_path):
            print(f"ep{ep:<4} | ❌ Checkpoint not found: {ckpt_name}")
            continue

        cmd = [
            "python", eval_script, 
            "--dataset", dataset, 
            "--model", model, 
            "--filter_ckpt", weight_path,
            "--seed", str(seed)
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            output = result.stdout

            try:
                uru_lines = [l for l in output.split('\n') if ('URU' in l or 'Filter' in l) and '|' in l]
                mia_acc = 0.5
                if uru_lines:
                    parts = [p.strip() for p in uru_lines[-1].split('|')]
                    recall = float(parts[1].split('±')[0])
                    t_rank = float(parts[3])
                    fr20 = float(parts[4].replace('%', '').split('±')[0])

                    if 'N/A' in parts[5]:
                        mia = 0.5
                    else:
                        auc_match = re.search(r'AUC:([\d\.]+)', parts[5])
                        acc_match = re.search(r'Acc:([\d\.]+)', parts[5])
                        mia = float(auc_match.group(1)) if auc_match else float(parts[5].split('±')[0])
                        mia_acc = float(acc_match.group(1)) if acc_match else 0.5
                        
                    u_drift = float(parts[6])
                    b_cos = float(parts[7])
                else:
                    recall = float(re.search(r'Recall@20\s*(?:\|)?\s*([\d\.]+)', output).group(1))
                    t_rank = float(re.search(r'T-Rank(?:↑)?\s*(?:\|)?\s*([\d\.]+)', output).group(1))
                    fr20 = float(re.search(r'FR@20(?:\(\%\)↑)?\s*(?:\|)?\s*([\d\.]+)', output).group(1))

                    mia_match = re.search(r'AUC:([\d\.]+)', output)
                    if mia_match:
                        mia = float(mia_match.group(1))
                        acc_match = re.search(r'Acc:([\d\.]+)', output)
                        mia_acc = float(acc_match.group(1)) if acc_match else 0.5
                    else:
                        mia_match_old = re.search(r'MIA(?:-AUC|\(w-box\)↓)\s*(?:\|)?\s*([\d\.]+)', output)
                        mia = float(mia_match_old.group(1)) if mia_match_old else 0.5

                    u_drift = float(re.search(r'U-Drift(?:↓)?\s*(?:\|)?\s*([\d\.]+)', output).group(1))
                    b_cos = float(re.search(r'B-Cos(?:-Sim|↑)?\s*(?:\|)?\s*([\d\.]+)', output).group(1))
            except Exception as parse_e:
                raise ValueError(f"输出解析失败: {parse_e}")
            
            print(f"ep{ep:<4} | {recall:<10.4f} | {t_rank:<8.1f} | {fr20:<9.2f} | {mia:<7.4f} | {mia_acc:<7.4f} | {u_drift:<8.3f} | {b_cos:<6.3f}")
            
            results.append({
                "Epoch": ep,
                "Recall@20": recall,
                "T-Rank": t_rank,
                "FR@20(%)": fr20,
                "MIA-AUC": mia,
                "MIA-Acc": mia_acc,
                "U-Drift": u_drift,
                "B-Cos-Sim": b_cos
            })

        except subprocess.CalledProcessError as e:
            print(f"ep{ep:<4} | ❌ 执行崩溃! (返回码: {e.returncode})\n{e.stderr.strip()}")
            continue
        except Exception as e:
            print(f"ep{ep:<4} | ❌ 解析失败! {e}")
            continue

    print("=" * 95)
    
    if results:
        df = pd.DataFrame(results)

        eps = 1e-8

        recall_min, recall_max = df["Recall@20"].min(), df["Recall@20"].max()
        df["Norm_Recall"] = (df["Recall@20"] - recall_min) / (recall_max - recall_min + eps)

        df["Log_Rank"] = np.log10(df["T-Rank"] + 1.0)
        lrank_min, lrank_max = df["Log_Rank"].min(), df["Log_Rank"].max()
        df["Norm_Log_Rank"] = (df["Log_Rank"] - lrank_min) / (lrank_max - lrank_min + eps)

        mia_min, mia_max = df["MIA-AUC"].min(), df["MIA-AUC"].max()
        df["Norm_MIA"] = (mia_max - df["MIA-AUC"]) / (mia_max - mia_min + eps)

        df["Paper_Avg_Score"] = (df["Norm_Recall"] + df["Norm_Log_Rank"] + df["Norm_MIA"]) / 3.0
        
        print("\n📊 【论文基准得分表】 Avg = Mean(Norm(Recall), Norm(log(Rank)), Norm(MIA))")
        print(f"{'Epoch':<6} | {'Norm_Recall':<12} | {'Norm_logRank':<13} | {'Norm_MIA':<12} | {'🏆 Paper Avg'}")
        print("-" * 65)
        for _, row in df.iterrows():
            print(f"ep{int(row['Epoch']):<4} | {row['Norm_Recall']:<12.4f} | {row['Norm_Log_Rank']:<13.4f} | {row['Norm_MIA']:<12.4f} | {row['Paper_Avg_Score']:.4f}")
            
        best_row = df.loc[df['Paper_Avg_Score'].idxmax()]
        best_ep = int(best_row['Epoch'])
        
        print("=" * 65)
        print(f"\n🎉 论文逻辑下的最优 Checkpoint: Epoch {best_ep}")
        print(f"   ↳ 推荐效用 (Recall@20) : {best_row['Recall@20']:.4f}  (Norm: {best_row['Norm_Recall']:.3f})")
        print(f"   ↳ 遗忘深度 (T-Rank)    : {best_row['T-Rank']:.1f}  (Norm Log: {best_row['Norm_Log_Rank']:.3f})")
        print(f"   ↳ 隐私保护 (MIA-AUC)   : {best_row['MIA-AUC']:.4f}  (Norm: {best_row['Norm_MIA']:.3f})")
        print(f"   ↳ 🏆 论文表格 Avg 得分 : {best_row['Paper_Avg_Score']:.4f}")
        
        print("\n" + "=" * 95)
        print("📈 [Figure 5 绘图数据]")
        print(f"uru_epochs = {df['Epoch'].astype(int).tolist()}")
        print(f"uru_recall = {[round(x, 4) for x in df['Recall@20'].tolist()]}")
        print(f"uru_rank = {[round(x, 1) for x in df['T-Rank'].tolist()]}")
        print("=" * 95)
        
        csv_path = f"./Pareto_Trajectory_{model}_{dataset}_{run_tag}_rank{rank}_rep{rep}_seed{seed}.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n📂 轨迹数据已导出至: {csv_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="MultiCBR", choices=["MultiCBR", "BGCN"])
    parser.add_argument('--seed', type=int, default=2026, help="Global random seed")
    parser.add_argument("--dataset", type=str, default="MealRec+H")
    parser.add_argument("--rank", type=float, default=0.7, help="超参 lambda_rank")
    parser.add_argument("--rep", type=float, default=0.1, help="超参 lambda_rep")
    parser.add_argument("--max_epoch", type=int, default=100, help="最高扫描到的 Epoch 数")
    parser.add_argument("--ablation", type=str, default="full", choices=['full', 'wo_rank', 'wo_kd', 'wo_rep', 'wo_bi', 'wo_js', 'wo_forget', 'wo_graph', 'wo_gate'])
    
    args = parser.parse_args()
    evaluate_trajectory(args.model, args.dataset, args.max_epoch, args.rank, args.rep, args.ablation, args.seed)