#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import torch
import json
import hashlib
import numpy as np
import scipy.sparse as sp 
from torch.utils.data import Dataset
from config import CONFIG

def get_file_md5(filepath):
    with open(filepath, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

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


def sparse_ones(indices, size, dtype=torch.float):
    one = torch.ones(indices.shape[1], dtype=dtype)
    return torch.sparse.FloatTensor(indices, one, size=size).to(dtype)

def to_tensor(graph):
    graph = graph.tocoo()
    values = graph.data
    indices = np.vstack((graph.row, graph.col))
    graph = torch.sparse.FloatTensor(torch.LongTensor(indices), torch.FloatTensor(values), 
                                          torch.Size(graph.shape))
    return graph

def print_statistics(X, string):
    print('>'*10 + string + '>'*10 )
    print('Average interactions', X.sum(1).mean(0).item())
    nonzero_row_indice, nonzero_col_indice = X.nonzero()
    unique_nonzero_row_indice = np.unique(nonzero_row_indice)
    unique_nonzero_col_indice = np.unique(nonzero_col_indice)
    print('Non-zero rows', len(unique_nonzero_row_indice)/X.shape[0])
    print('Non-zero columns', len(unique_nonzero_col_indice)/X.shape[1])
    print('Matrix density', len(nonzero_row_indice)/(X.shape[0]*X.shape[1]))


class BasicDataset(Dataset):

    def __init__(self, path, name, task, neg_sample):
        self.path = path
        self.name = name
        self.task = task
        self.neg_sample = neg_sample
        self.num_users, self.num_bundles, self.num_items  = self.__load_data_size()

    def __getitem__(self, index):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError

    def __load_data_size(self):
        with open(os.path.join(self.path, self.name, '{}_data_size.txt'.format(self.name)), 'r') as f:
            return [int(s) for s in f.readline().split('\t')][:3]
    def load_U_B_interaction(self):
        with open(os.path.join(self.path, self.name, 'user_bundle_{}.txt'.format(self.task)), 'r') as f:
            return list(map(lambda s: tuple(int(i) for i in s[:-1].split('\t')), f.readlines()))
    def load_U_I_interaction(self):
        with open(os.path.join(self.path, self.name, 'user_item.txt'), 'r') as f:
            return list(map(lambda s: tuple(int(i) for i in s[:-1].split('\t')), f.readlines()))
    def load_B_I_affiliation(self):
        with open(os.path.join(self.path, self.name, 'bundle_item.txt'), 'r') as f:
            return list(map(lambda s: tuple(int(i) for i in s[:-1].split('\t')), f.readlines()))


class BundleTrainDataset(BasicDataset):
    def __init__(self, path, name, item_data, assist_data, config, seed=None):
        super().__init__(path, name, 'train', 1)

        self.router = GraphRouter(path, name, graph_type=config.get("graph_type", "clean"), algorithm=config.get("algorithm", "Teacher"))
        self.U_B_pairs = self.router.get_graph(self.num_users, self.num_bundles)
        
        indice = np.array(self.U_B_pairs, dtype=np.int32)
        values = np.ones(len(self.U_B_pairs), dtype=np.float32)
        self.ground_truth_u_b = sp.coo_matrix(
            (values, (indice[:, 0], indice[:, 1])), shape=(self.num_users, self.num_bundles)).tocsr()

        print_statistics(self.ground_truth_u_b, 'U-B statistics in train (Retain Graph)')

        if config['sample'] == 'hard': 
            u_b_from_i = item_data.ground_truth_u_i @ assist_data.ground_truth_b_i.T
            u_b_from_i = u_b_from_i.todense()
            bn1_window = [int(i*self.num_bundles) for i in config['hard_window']]
            self.u_b_for_neg_sample = np.argsort(u_b_from_i, axis=1)[:,bn1_window[0]:bn1_window[1]]

            overlap_graph = assist_data.ground_truth_b_i @ assist_data.ground_truth_b_i.T
            overlap_graph = overlap_graph.todense()
            bn2_window = [int(i*self.num_bundles) for i in config['hard_window']]
            self.b_b_for_neg_sample = np.argsort(overlap_graph, axis=1)[:,bn2_window[0]:bn2_window[1]]

        self.sample_mode = config['sample']
        self.hard_prob = config.get('hard_prob', [0.4, 0.4])

    def __getitem__(self, index):
        user_b, pos_bundle = self.U_B_pairs[index]
        all_bundles = [pos_bundle]

        if self.sample_mode == 'simple':
            while True:
                i = np.random.randint(self.num_bundles)
                if self.ground_truth_u_b[user_b, i] == 0 and not i in all_bundles:
                    all_bundles.append(i)
                    if len(all_bundles) == self.neg_sample+1:
                        break
        elif self.sample_mode == 'hard':
            hard_probability = round(np.random.uniform(0, 1), 1)
            if  hard_probability <= self.hard_prob[0]:
                while True:
                    i = np.random.randint(self.u_b_for_neg_sample.shape[1])
                    b_n1 = self.u_b_for_neg_sample[user_b, i]
                    if self.ground_truth_u_b[user_b, b_n1] == 0 and not b_n1 in all_bundles:
                        all_bundles.append(b_n1)
                        if len(all_bundles) == self.neg_sample+1:
                            break
            elif self.hard_prob[0] < hard_probability <= self.hard_prob[0] + self.hard_prob[1]:
                while True:
                    i = np.random.randint(self.b_b_for_neg_sample.shape[1])
                    b_n2 = self.b_b_for_neg_sample[pos_bundle, i]
                    if self.ground_truth_u_b[user_b, b_n2] == 0 and not b_n2 in all_bundles:
                        all_bundles.append(b_n2)
                        if len(all_bundles) == self.neg_sample+1:
                            break
            else:
                while True:
                    i = np.random.randint(self.num_bundles)
                    if self.ground_truth_u_b[user_b, i] == 0 and not i in all_bundles:
                        all_bundles.append(i)
                        if len(all_bundles) == self.neg_sample+1:
                            break
        else:
            raise ValueError(r"sample's method is wrong")

        return torch.LongTensor([user_b]), torch.LongTensor(all_bundles)

    def __len__(self):
        return len(self.U_B_pairs)  


class BundleTestDataset(BasicDataset):
    def __init__(self, path, name, train_dataset, task='test'):
        super().__init__(path, name, task, None)

        self.U_B_pairs = self.load_U_B_interaction()
        indice = np.array(self.U_B_pairs, dtype=np.int32)
        values = np.ones(len(self.U_B_pairs), dtype=np.float32)
        self.ground_truth_u_b = sp.coo_matrix(
            (values, (indice[:, 0], indice[:, 1])), shape=(self.num_users, self.num_bundles)).tocsr()

        print_statistics(self.ground_truth_u_b, f'U-B statistics in {task}')

        train_file_path = os.path.join(path, name, 'user_bundle_train.txt')
        with open(train_file_path, 'r') as f:
            orig_train_pairs = list(map(lambda s: tuple(int(i) for i in s[:-1].split('\t')), f.readlines()))
            
        orig_train_indice = np.array(orig_train_pairs, dtype=np.int32)
        orig_train_values = np.ones(len(orig_train_pairs), dtype=np.float32)
        self.train_mask_u_b = sp.coo_matrix(
            (orig_train_values, (orig_train_indice[:, 0], orig_train_indice[:, 1])), 
            shape=(self.num_users, self.num_bundles)).tocsr()

        self.users = torch.arange(self.num_users, dtype=torch.long).unsqueeze(dim=1)
        self.bundles = torch.arange(self.num_bundles, dtype=torch.long)
        assert self.train_mask_u_b.shape == self.ground_truth_u_b.shape

    def __getitem__(self, index):
        return index, torch.from_numpy(self.ground_truth_u_b[index].toarray()).squeeze(),  \
            torch.from_numpy(self.train_mask_u_b[index].toarray()).squeeze(),  \

    def __len__(self):
        return self.ground_truth_u_b.shape[0]

class ItemDataset(BasicDataset):
    def __init__(self, path, name, assist_data, seed=None):
        super().__init__(path, name, 'train', 1)

        self.U_I_pairs = self.load_U_I_interaction()
        indice = np.array(self.U_I_pairs, dtype=np.int32)
        values = np.ones(len(self.U_I_pairs), dtype=np.float32)
        self.ground_truth_u_i = sp.coo_matrix( 
            (values, (indice[:, 0], indice[:, 1])), shape=(self.num_users, self.num_items)).tocsr()

        print_statistics(self.ground_truth_u_i, 'U-I statistics')

    def __getitem__(self, index):
        user_i, pos_item = self.U_I_pairs[index]
        all_items = [pos_item]
        while True:
            j = np.random.randint(self.num_items)
            if self.ground_truth_u_i[user_i, j] == 0 and not j in all_items:
                all_items.append(j)
                if len(all_items) == self.neg_sample+1:
                    break

        return torch.LongTensor([user_i]), torch.LongTensor(all_items)

    def __len__(self):
        return len(self.U_I_pairs)  


class AssistDataset(BasicDataset):
    def __init__(self, path, name):
        super().__init__(path, name, None, None)

        self.B_I_pairs = self.load_B_I_affiliation()
        indice = np.array(self.B_I_pairs, dtype=np.int32)
        values = np.ones(len(self.B_I_pairs), dtype=np.float32)
        self.ground_truth_b_i = sp.coo_matrix(
            (values, (indice[:, 0], indice[:, 1])), shape=(self.num_bundles, self.num_items)).tocsr()

        row_sum = np.array(self.ground_truth_b_i.sum(axis=1))
        row_sum = np.power(row_sum, -1).flatten()
        row_sum[np.isinf(row_sum)] = 0.
        row_sum_mat = sp.diags(row_sum)
        self.pooling_graph_scipy = row_sum_mat @ self.ground_truth_b_i

    def get_pooling_graph(self, device):
        return to_tensor(self.pooling_graph_scipy).to(device)

def get_dataset(config, task='tune', seed=2026):
    path = config['path']
    name = config['dataset_name']
    
    assist_data = AssistDataset(path, name)
    print('finish loading assist data')
    item_data = ItemDataset(path, name, assist_data, seed=seed)
    print('finish loading item data')

    bundle_train_data = BundleTrainDataset(path, name, item_data, assist_data, config, seed=seed)
    print('finish loading bundle train data')
    bundle_test_data = BundleTestDataset(path, name, bundle_train_data, task=task)
    print('finish loading bundle test data')

    return bundle_train_data, bundle_test_data, item_data, assist_data