#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import hashlib
import random
import numpy as np
import scipy.sparse as sp 

import torch
from torch.utils.data import Dataset, DataLoader

def get_file_md5(filepath):
    with open(filepath, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

def print_statistics(X, string):
    print('>'*10 + string + '>'*10 )
    print('Average interactions', X.sum(1).mean(0).item())
    nonzero_row_indice, nonzero_col_indice = X.nonzero()
    unique_nonzero_row_indice = np.unique(nonzero_row_indice)
    unique_nonzero_col_indice = np.unique(nonzero_col_indice)
    print('Non-zero rows', len(unique_nonzero_row_indice)/X.shape[0])
    print('Non-zero columns', len(unique_nonzero_col_indice)/X.shape[1])
    print('Matrix density', len(nonzero_row_indice)/(X.shape[0]*X.shape[1]))

class GraphRouter:
    def __init__(self, data_path, dataset_name, graph_type="clean", algorithm="Teacher"):
        self.data_path = data_path
        self.dataset_name = dataset_name
        self.graph_type = graph_type.lower()
        self.algorithm = algorithm
        self.unlearn_dir = os.path.join("./unlearn_data", dataset_name)
        
        self.metadata = {}
        meta_path = os.path.join(self.unlearn_dir, "forget_config.json")
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                self.metadata = json.load(f)
                
        self.forget_bundles = None
        bundles_path = os.path.join(self.unlearn_dir, "forget_bundles.npy")
        if os.path.exists(bundles_path):
            self.forget_bundles = np.load(bundles_path)

    def _load_train_txt(self):
        train_file = os.path.join(self.data_path, self.dataset_name, 'user_bundle_train.txt')
        assert os.path.exists(train_file), f"🚨 找不到训练集文件: {train_file}"
        with open(train_file, 'r') as f:
            return list(map(lambda s: tuple(int(i) for i in s[:-1].split('\t')), f.readlines()))

    def _load_clean(self):
        return self._load_train_txt()

    def _load_retain(self):
        retain_path_npy = os.path.join(self.unlearn_dir, "train_minus_p.npy")
        assert os.path.exists(retain_path_npy), f"🚨 找不到安全留存集: {retain_path_npy}"

        expected_md5 = self.metadata.get("md5_retain")
        if expected_md5:
            current_md5 = get_file_md5(retain_path_npy)
            if current_md5 != expected_md5:
                raise RuntimeError(f"🚨 [数据损坏] {retain_path_npy} 被篡改或覆盖！预期MD5: {expected_md5}, 实际: {current_md5}")
                
        return [tuple(x) for x in np.load(retain_path_npy)]

    def get_graph(self, num_users, num_bundles):
        if self.graph_type == "clean":
            u_b_pairs = self._load_clean()
        elif self.graph_type == "retain":
            u_b_pairs = self._load_retain()
        else:
            raise ValueError(f"🚨 无法识别的 GraphType: {self.graph_type}")

        assert len(u_b_pairs) > 0, f"🚨 路由异常：生成的图交互数为 0！"

        m_seed = self.metadata.get("seed", "N/A")
        m_f_bundles = self.metadata.get("num_bundles", "N/A")
        actual_f_bundles = len(self.forget_bundles) if self.forget_bundles is not None else 0
        m_f_ratio = self.metadata.get("forget_ratio_percent", "N/A")
        
        print(f"""
========================================
📊 Graph Summary
========================================
Framework       Research
Dataset         {self.dataset_name}
Algorithm       {self.algorithm.upper()}
Graph Type      {self.graph_type.upper()}
Users           {num_users}
Bundles         {num_bundles}
Train Edges     {len(u_b_pairs)}
Forget Bundles  Metadata: {m_f_bundles} | Actual: {actual_f_bundles}
Forget Ratio    {m_f_ratio}%
Seed            {m_seed}
========================================
""")
        return u_b_pairs

class BundleTrainDataset(Dataset):
    def __init__(self, conf, u_b_pairs, u_b_graph, num_bundles, u_b_for_neg_sample, b_b_for_neg_sample, neg_sample=1):
        self.conf = conf
        self.u_b_pairs = u_b_pairs
        self.u_b_graph = u_b_graph
        self.num_bundles = num_bundles
        self.neg_sample = neg_sample

        self.u_b_for_neg_sample = u_b_for_neg_sample
        self.b_b_for_neg_sample = b_b_for_neg_sample


    def __getitem__(self, index):
        conf = self.conf
        user_b, pos_bundle = self.u_b_pairs[index]
        all_bundles = [pos_bundle]

        while True:
            i = np.random.randint(self.num_bundles)
            if self.u_b_graph[user_b, i] == 0 and not i in all_bundles:                                                                           
                all_bundles.append(i)                                                                                                              
                if len(all_bundles) == self.neg_sample+1:                                                                                          
                    break                                                                                                                          

        return torch.LongTensor([user_b]), torch.LongTensor(all_bundles)

    def __len__(self):
        return len(self.u_b_pairs)


class BundleTestDataset(Dataset):
    def __init__(self, conf, path, name, u_b_pairs, u_b_graph, num_users, num_bundles):
        self.conf = conf
        self.u_b_pairs = u_b_pairs
        self.u_b_graph = u_b_graph

        self.num_users = num_users
        self.num_bundles = num_bundles

        train_file_path = os.path.join(path, name, 'user_bundle_train.txt')
        with open(train_file_path, 'r') as f:
            orig_train_pairs = list(map(lambda s: tuple(int(i) for i in s[:-1].split('\t')), f.readlines()))
            
        orig_train_indice = np.array(orig_train_pairs, dtype=np.int32)
        orig_train_values = np.ones(len(orig_train_pairs), dtype=np.float32)
        self.train_mask_u_b = sp.coo_matrix(
            (orig_train_values, (orig_train_indice[:, 0], orig_train_indice[:, 1])), 
            shape=(self.num_users, self.num_bundles)).tocsr()

        self.users = torch.arange(num_users, dtype=torch.long).unsqueeze(dim=1)
        self.bundles = torch.arange(num_bundles, dtype=torch.long)

    def __getitem__(self, index):
        u_b_grd = torch.from_numpy(self.u_b_graph[index].toarray()).squeeze()
        u_b_mask = torch.from_numpy(self.train_mask_u_b[index].toarray()).squeeze()

        return index, u_b_grd, u_b_mask

    def __len__(self):
        return self.u_b_graph.shape[0]

class Datasets():
    def __init__(self, conf):
        self.conf = conf
        self.path = conf['data_path']
        self.name = conf['dataset']
        batch_size_train = conf['batch_size_train']
        batch_size_test = conf['batch_size_test']

        self.num_users, self.num_bundles, self.num_items = self.get_data_size()

        graph_type_val = conf.get("graph_type", "clean")
        algorithm_val = conf.get("algorithm", "Teacher")
        self.router = GraphRouter(self.path, self.name, graph_type_val, algorithm_val)
        self.forget_bundles = self.router.forget_bundles
        self.metadata = self.router.metadata

        b_i_pairs, b_i_graph = self.get_bi()
        u_i_pairs, u_i_graph = self.get_ui()

        u_b_pairs_train, u_b_graph_train = self.get_ub("train")
        u_b_pairs_val, u_b_graph_val = self.get_ub("tune")
        u_b_pairs_test, u_b_graph_test = self.get_ub("test")

        u_b_for_neg_sample, b_b_for_neg_sample = None, None

        self.bundle_train_data = BundleTrainDataset(conf, u_b_pairs_train, u_b_graph_train, self.num_bundles, u_b_for_neg_sample, b_b_for_neg_sample, conf["neg_num"])

        self.bundle_val_data = BundleTestDataset(conf, self.path, self.name, u_b_pairs_val, u_b_graph_val, self.num_users, self.num_bundles)
        self.bundle_test_data = BundleTestDataset(conf, self.path, self.name, u_b_pairs_test, u_b_graph_test, self.num_users, self.num_bundles)

        self.graphs = [u_b_graph_train, u_i_graph, b_i_graph]

        self.train_loader = DataLoader(self.bundle_train_data, batch_size=batch_size_train, shuffle=True, num_workers=10, drop_last=True)
        self.val_loader = DataLoader(self.bundle_val_data, batch_size=batch_size_test, shuffle=False, num_workers=20)
        self.test_loader = DataLoader(self.bundle_test_data, batch_size=batch_size_test, shuffle=False, num_workers=20)

    def get_data_size(self):
        name = self.name
        if "_" in name:
            name = name.split("_")[0]
        with open(os.path.join(self.path, self.name, '{}_data_size.txt'.format(name)), 'r') as f:
            return [int(s) for s in f.readline().split('\t')][:3]

    def get_bi(self):
        with open(os.path.join(self.path, self.name, 'bundle_item.txt'), 'r') as f:
            b_i_pairs = list(map(lambda s: tuple(int(i) for i in s[:-1].split('\t')), f.readlines()))

        indice = np.array(b_i_pairs, dtype=np.int32)
        values = np.ones(len(b_i_pairs), dtype=np.float32)
        b_i_graph = sp.coo_matrix(
            (values, (indice[:, 0], indice[:, 1])), shape=(self.num_bundles, self.num_items)).tocsr()

        print_statistics(b_i_graph, 'B-I statistics')

        return b_i_pairs, b_i_graph

    def get_ui(self):
        with open(os.path.join(self.path, self.name, 'user_item.txt'), 'r') as f:
            u_i_pairs = list(map(lambda s: tuple(int(i) for i in s[:-1].split('\t')), f.readlines()))

        indice = np.array(u_i_pairs, dtype=np.int32)
        values = np.ones(len(u_i_pairs), dtype=np.float32)
        u_i_graph = sp.coo_matrix( 
            (values, (indice[:, 0], indice[:, 1])), shape=(self.num_users, self.num_items)).tocsr()

        print_statistics(u_i_graph, 'U-I statistics')

        return u_i_pairs, u_i_graph

    def get_ub(self, task):
        if task == "train":
            u_b_pairs = self.router.get_graph(self.num_users, self.num_bundles)
        else:
            with open(os.path.join(self.path, self.name, 'user_bundle_{}.txt'.format(task)), 'r') as f:
                u_b_pairs = list(map(lambda s: tuple(int(i) for i in s[:-1].split('\t')), f.readlines()))

        indice = np.array(u_b_pairs, dtype=np.int32)
        values = np.ones(len(u_b_pairs), dtype=np.float32)
        u_b_graph = sp.coo_matrix(
            (values, (indice[:, 0], indice[:, 1])), shape=(self.num_users, self.num_bundles)).tocsr()

        if task != "train":
            print_statistics(u_b_graph, "U-B statistics in %s" %(task))

        return u_b_pairs, u_b_graph