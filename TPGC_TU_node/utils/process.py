import os

import numpy as np
import pickle as pkl
import networkx as nx
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

def parse_skipgram(fname):
    with open(fname) as f:
        toks = list(f.read().split())
    nb_nodes = int(toks[0])
    nb_features = int(toks[1])
    ret = np.empty((nb_nodes, nb_features))
    it = 2
    for i in range(nb_nodes):
        cur_nd = int(toks[it]) - 1
        it += 1
        for j in range(nb_features):
            cur_ft = float(toks[it])
            ret[cur_nd][j] = cur_ft
            it += 1
    return ret

# Process a (subset of) a TU dataset into standard form
def process_tu(data, class_num):
    nb_nodes = data.num_nodes
    nb_graphs = data.num_graphs
    # print("len",nb_graphs)
    ft_size = data.num_features

    # print("data",data)
    # labels = np.zeros((nb_graphs, class_num))

    num = range(class_num)

    labelnum=range(class_num,ft_size)
    # features = np.zeros((nb_graphs, nb_nodes, ft_size))
    # adjacency = np.zeros((nb_graphs, nb_nodes, nb_nodes))
    # labels = np.zeros(nb_graphs)
    # sizes = np.zeros(nb_graphs, dtype=np.int32)
    # masks = np.zeros((nb_graphs, nb_nodes))
    # zero = np.zeros((nb_nodes, nb_nodes))
    for g in range(nb_graphs):
        # print("g", g)
        if g == 0:
            # sizes = data[g].x.shape[0]
            features = data[g].x[:, num]
            # print("rawlabels[0]",data.y.shape)
            # print("rawlabels[0]",data.batch)
            # print("rawlabels[0]",data.batch[0])
            # print("rawlabels[0]",data.y[1])
            rawlabels = data[g].x[:, labelnum]
            # masks[g, :sizes[g]] = 1.0
            e_ind = data[g].edge_index
            # print("e_ind",e_ind)
            coo = sp.coo_matrix((np.ones(e_ind.shape[1]), (e_ind[0, :], e_ind[1, :])),
                                shape=(features.shape[0], features.shape[0]))
            # print("coo",coo)
            adjacency = coo.todense()
        else:
            tmpfeature = data[g].x[:, num]
            features = np.row_stack((features, tmpfeature))
            tmplabel = data[g].x[:, labelnum]
            rawlabels = np.row_stack((rawlabels, tmplabel))
            e_ind = data[g].edge_index
            coo = sp.coo_matrix((np.ones(e_ind.shape[1]), (e_ind[0, :], e_ind[1, :])),
                                shape=(tmpfeature.shape[0], tmpfeature.shape[0]))
            # print("coo",coo)
            tmpadj = coo.todense()
            zero = np.zeros((adjacency.shape[0], tmpfeature.shape[0]))
            tmpadj1 = np.column_stack((adjacency, zero))
            tmpadj2 = np.column_stack((zero.T, tmpadj))
            adjacency = np.row_stack((tmpadj1, tmpadj2))

    # for x in range(nb_graphs):
    #     if nb_graphs == 1:
    #         labels[0][rawlabels.item()] = 1
    #         break
    #     labels[x][rawlabels[x][0]] = 1

    # print("feature",features)
    # print("feature", features.size)
    # print("rawlabel",rawlabels)
    # print("rawlabel", rawlabels.size)


    nodelabels =rawlabels
    adj = sp.csr_matrix(adjacency)

    # graphlabels = labels
    return features, adj, nodelabels

def merge_sparse_tensors(sparse_tensors):
    if not sparse_tensors:
        return torch.sparse.FloatTensor(size=(0, 0))
    

    for i, tensor in enumerate(sparse_tensors):
        if not tensor.is_sparse:
            raise ValueError(f"输入张量 {i} 不是稀疏格式")
        if tensor._indices().dim() != 2 or tensor._indices().size(0) != 2:
            raise ValueError(f"输入张量 {i} 的索引格式不正确")
    

    total_rows = 0
    total_cols = 0
    for tensor in sparse_tensors:
        total_rows += tensor.size(0)
        total_cols += tensor.size(1)
    

    all_indices = []
    all_values = []
    row_offset = 0
    col_offset = 0
    
    for tensor in sparse_tensors:

        indices = tensor._indices()
        values = tensor._values()
        

        indices = indices.clone()
        indices[0, :] += row_offset
        indices[1, :] += col_offset
        
        all_indices.append(indices)
        all_values.append(values)
        

        row_offset += tensor.size(0)
        col_offset += tensor.size(1)
    

    if all_indices:
        merged_indices = torch.cat(all_indices, dim=1)
        merged_values = torch.cat(all_values, dim=0)
    else:
        merged_indices = torch.LongTensor(2, 0)
        merged_values = torch.FloatTensor(0)
    

    return torch.sparse.FloatTensor(merged_indices, merged_values, torch.Size([total_rows, total_cols]))

def print_top_similarities(top_sim, top_indices, task_name, k):
    print(f"\n🔍 任务 {task_name.upper()} 前{k}个相似度权重:")
    print("-" * 50)
    for i in range(k):
        sim_value = top_sim[i].item()
        node_index = top_indices[i].item()
        print(f"  排名 {i+1:2d}: 节点索引 {node_index:4d}, 相似度 {sim_value:.6f}")
    print("-" * 50)

def print_top_node_features(node_index, node_features, task_name, rank=1):

    features = node_features[node_index]
    features_np = features.detach().cpu().numpy()
    
    print(f"\n🏆 任务 {task_name.upper()} 排名第{rank}节点特征分析")
    print("=" * 60)
    print(f"节点索引: {node_index.item()}")
    print(f"特征维度数: {len(features_np)}")
    print(f"特征形状: {features.shape}")
    

    print("\n📊 特征值详细列表:")
    for dim_idx, value in enumerate(features_np):
        print(f"    特征维度{dim_idx:3d}: {value:.8f}")
    print("=" * 60)


def generate_prompt_vectors_simple(model, gcn, features, adj, sparse, k=10):
    model.eval()
    with torch.no_grad():

        h_base = gcn(features, adj, sparse, False)
        h_base = h_base.squeeze(0)
        prompt_vectors = {}
        tasks = [
            ('dgi', 'dgi'),
            ('graphcl', 'graphcledge'),
            ('lp', 'lp'),
        ]
        
        for task_name, model_attr in tasks:


            prompt_vector = torch.mean(h_base, dim=0, keepdim=True)  # [1, n_h]
            prompt_vectors[task_name] = prompt_vector
        
        return prompt_vectors, h_base


def  generate_prompt_vectors(model, gcn, features, adj, sparse, k=10):
    model.eval()
    with torch.no_grad():

        h_base = gcn(features, adj, sparse, False)
        h_base = h_base.squeeze(0)
        prompt_vectors = {}
        tasks = [
            ('dgi', 'dgi'),
            ('graphcl', 'graphcledge'),
            ('lp', 'lp'),
        ]
        
        for task_name, model_attr in tasks:
            task_model = getattr(model, model_attr)

            if hasattr(task_model, 'read') and hasattr(task_model, 'sigm'):

                h_task = h_base 
                c_task = task_model.read(h_base.unsqueeze(0), None)
                c_task = task_model.sigm(c_task)           
                c_task = c_task.squeeze(0)
                if c_task.dim() == 1:
                    c_task = c_task.unsqueeze(0)

                similarity = F.cosine_similarity(h_task, c_task.expand_as(h_task), dim=1)
                top_sim, top_indices = torch.topk(similarity, k=k)
                # print_top_similarities(top_sim, top_indices, task_name, k)
                # print_top_node_features(top_indices[0], h_base, task_name, rank=1)
                  

                top_embeddings = h_task[top_indices]
                weighted_embeddings = top_embeddings * top_sim.unsqueeze(1)
                prompt_vector = torch.sum(weighted_embeddings, dim=0).unsqueeze(0)
                prompt_vector = F.normalize(prompt_vector, p=2, dim=-1, eps=1e-8)
                # prompt_vector = torch.mean(top_embeddings, dim=0).unsqueeze(0)
                prompt_vectors[task_name] = prompt_vector

            else:
                h_task = h_base
                c_task = torch.mean(h_task, dim=0, keepdim=True)
                similarity = F.cosine_similarity(h_task, c_task.expand_as(h_task), dim=1)
                top_sim, top_indices = torch.topk(similarity, k=k)
                print_top_similarities(top_sim, top_indices, task_name, k)
                # print_top_node_features(top_indices[0], h_base, task_name, rank=1)
                top_embeddings = h_task[top_indices]
                weighted_embeddings = top_embeddings * top_sim.unsqueeze(1)
                prompt_vector = torch.sum(weighted_embeddings, dim=0).unsqueeze(0)
                prompt_vector = F.normalize(prompt_vector, p=2, dim=-1, eps=1e-8)
                # prompt_vector = torch.mean(top_embeddings, dim=0).unsqueeze(0)
                prompt_vectors[task_name] = prompt_vector
        
        return prompt_vectors,h_base

def micro_f1(logits, labels):
    # Compute predictions
    preds = torch.round(nn.Sigmoid()(logits))
    
    # Cast to avoid trouble
    preds = preds.long()
    labels = labels.long()

    # Count true positives, true negatives, false positives, false negatives
    tp = torch.nonzero(preds * labels).shape[0] * 1.0
    tn = torch.nonzero((preds - 1) * (labels - 1)).shape[0] * 1.0
    fp = torch.nonzero(preds * (labels - 1)).shape[0] * 1.0
    fn = torch.nonzero((preds - 1) * labels).shape[0] * 1.0

    # Compute micro-f1 score
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    f1 = (2 * prec * rec) / (prec + rec)
    return f1

"""
 Prepare adjacency matrix by expanding up to a given neighbourhood.
 This will insert loops on every node.
 Finally, the matrix is converted to bias vectors.
 Expected shape: [graph, nodes, nodes]
"""
def adj_to_bias(adj, sizes, nhood=1):
    nb_graphs = adj.shape[0]
    mt = np.empty(adj.shape)
    for g in range(nb_graphs):
        mt[g] = np.eye(adj.shape[1])
        for _ in range(nhood):
            mt[g] = np.matmul(mt[g], (adj[g] + np.eye(adj.shape[1])))
        for i in range(sizes[g]):
            for j in range(sizes[g]):
                if mt[g][i][j] > 0.0:
                    mt[g][i][j] = 1.0
    return -1e9 * (1.0 - mt)


###############################################
# This section of code adapted from tkipf/gcn #
###############################################

def parse_index_file(filename):
    """Parse index file."""
    index = []
    for line in open(filename):
        index.append(int(line.strip()))
    return index

def sample_mask(idx, l):
    """Create mask."""
    mask = np.zeros(l)
    mask[idx] = 1
    return np.array(mask, dtype=np.bool)

def load_data(dataset_str): # {'pubmed', 'citeseer', 'cora'}
    """Load data."""
    current_path = os.path.dirname(__file__)
    names = ['x', 'y', 'tx', 'ty', 'allx', 'ally', 'graph']
    objects = []
    for i in range(len(names)):
        with open("data/ind.{}.{}".format(dataset_str, names[i]), 'rb') as f:
            if sys.version_info > (3, 0):
                objects.append(pkl.load(f, encoding='latin1'))
            else:
                objects.append(pkl.load(f))

    x, y, tx, ty, allx, ally, graph = tuple(objects)
    test_idx_reorder = parse_index_file("data/ind.{}.test.index".format(dataset_str))
    test_idx_range = np.sort(test_idx_reorder)

    if dataset_str == 'citeseer':
        # Fix citeseer dataset (there are some isolated nodes in the graph)
        # Find isolated nodes, add them as zero-vecs into the right position
        test_idx_range_full = range(min(test_idx_reorder), max(test_idx_reorder)+1)
        tx_extended = sp.lil_matrix((len(test_idx_range_full), x.shape[1]))
        tx_extended[test_idx_range-min(test_idx_range), :] = tx
        tx = tx_extended
        ty_extended = np.zeros((len(test_idx_range_full), y.shape[1]))
        ty_extended[test_idx_range-min(test_idx_range), :] = ty
        ty = ty_extended

    features = sp.vstack((allx, tx)).tolil()
    features[test_idx_reorder, :] = features[test_idx_range, :]
    adj = nx.adjacency_matrix(nx.from_dict_of_lists(graph))

    labels = np.vstack((ally, ty))
    labels[test_idx_reorder, :] = labels[test_idx_range, :]

    idx_test = test_idx_range.tolist()
    idx_train = range(len(y))
    idx_val = range(len(y), len(y)+500)

    return adj, features, labels, idx_train, idx_val, idx_test

def sparse_to_tuple(sparse_mx, insert_batch=False):
    """Convert sparse matrix to tuple representation."""
    """Set insert_batch=True if you want to insert a batch dimension."""
    def to_tuple(mx):
        if not sp.isspmatrix_coo(mx):
            mx = mx.tocoo()
        if insert_batch:
            coords = np.vstack((np.zeros(mx.row.shape[0]), mx.row, mx.col)).transpose()
            values = mx.data
            shape = (1,) + mx.shape
        else:
            coords = np.vstack((mx.row, mx.col)).transpose()
            values = mx.data
            shape = mx.shape
        return coords, values, shape

    if isinstance(sparse_mx, list):
        for i in range(len(sparse_mx)):
            sparse_mx[i] = to_tuple(sparse_mx[i])
    else:
        sparse_mx = to_tuple(sparse_mx)

    return sparse_mx

def standardize_data(f, train_mask):
    """Standardize feature matrix and convert to tuple representation"""
    # standardize data
    f = f.todense()
    mu = f[train_mask == True, :].mean(axis=0)
    sigma = f[train_mask == True, :].std(axis=0)
    f = f[:, np.squeeze(np.array(sigma > 0))]
    mu = f[train_mask == True, :].mean(axis=0)
    sigma = f[train_mask == True, :].std(axis=0)
    f = (f - mu) / sigma
    return f

def preprocess_features(features):
    """Row-normalize feature matrix and convert to tuple representation"""
    rowsum = np.array(features.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    features = r_mat_inv.dot(features)
    return features.todense(), sparse_to_tuple(features)

def normalize_adj(adj):
    """Symmetrically normalize adjacency matrix."""
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()


def preprocess_adj(adj):
    """Preprocessing of adjacency matrix for simple GCN model and conversion to tuple representation."""
    adj_normalized = normalize_adj(adj + sp.eye(adj.shape[0]))
    return sparse_to_tuple(adj_normalized)

def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)




