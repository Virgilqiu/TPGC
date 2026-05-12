import numpy as np
import scipy.sparse as sp
import copy
import random
from models import LogReg
from preprompt import PrePrompt
import preprompt
from utils import process
import pdb
import aug
import os
import argparse
from downprompt import downprompt,featureprompt
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
from layers import AvgReadout

parser = argparse.ArgumentParser("My DGI")

parser.add_argument('--dataset', type=str, default="cora", help='data')
parser.add_argument('--aug_type', type=str, default="edge", help='aug type: mask or edge')
parser.add_argument('--drop_percent', type=float, default=0.1, help='drop percent')
parser.add_argument('--seed', type=int, default=39, help='seed')
parser.add_argument('--gpu', type=int, default=1, help='gpu')
parser.add_argument('--save_name', type=str, default='modelset/cora.pkl', help='save ckpt name')
args = parser.parse_args()

print('-' * 100)
print(args)
print('-' * 100)

dataset = args.dataset
aug_type = args.aug_type
drop_percent = args.drop_percent
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
seed = args.seed
random.seed(seed)
np.random.seed(seed)
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.manual_seed(seed) 
torch.cuda.manual_seed(seed)

batch_size = 1
nb_epochs = 1
patience = 1
lr = 0.0001
l2_coef = 0.0
drop_prob = 0.0
hid_units = 256
sparse = True
useMLP = False

nonlinearity = 'prelu'  # special name to separate parameters
adj, features, labels, idx_train, idx_val, idx_test = process.load_data(dataset)  

features, _ = process.preprocess_features(features)
negetive_sample = preprompt.prompt_pretrain_sample(adj,200)

nb_nodes = features.shape[0]  # node number
ft_size = features.shape[1]  # node features dim
nb_classes = labels.shape[1]  # classes = 6


features = torch.FloatTensor(features[np.newaxis])
'''
# ------------------------------------------------------------
# edge node mask subgraph
# ------------------------------------------------------------
'''
# print("Begin Aug:[{}]".format(args.aug_type))
# if args.aug_type == 'edge':

aug_features1edge = features
aug_features2edge = features

aug_adj1edge = aug.aug_random_edge(adj, drop_percent=drop_percent)  # random drop edges
aug_adj2edge = aug.aug_random_edge(adj, drop_percent=drop_percent)  # random drop edges


aug_features1mask = aug.aug_random_mask(features, drop_percent=drop_percent)
aug_features2mask = aug.aug_random_mask(features, drop_percent=drop_percent)

aug_adj1mask = adj
aug_adj2mask = adj

'''
# ------------------------------------------------------------
'''

adj = process.normalize_adj(adj + sp.eye(adj.shape[0]))
aug_adj1edge = process.normalize_adj(aug_adj1edge + sp.eye(aug_adj1edge.shape[0]))
aug_adj2edge = process.normalize_adj(aug_adj2edge + sp.eye(aug_adj2edge.shape[0]))

aug_adj1mask = process.normalize_adj(aug_adj1mask + sp.eye(aug_adj1mask.shape[0]))
aug_adj2mask = process.normalize_adj(aug_adj2mask + sp.eye(aug_adj2mask.shape[0]))

if sparse:
    sp_adj = process.sparse_mx_to_torch_sparse_tensor(adj)  
    sp_aug_adj1edge = process.sparse_mx_to_torch_sparse_tensor(aug_adj1edge)
    sp_aug_adj2edge = process.sparse_mx_to_torch_sparse_tensor(aug_adj2edge)

    sp_aug_adj1mask = process.sparse_mx_to_torch_sparse_tensor(aug_adj1mask)
    sp_aug_adj2mask = process.sparse_mx_to_torch_sparse_tensor(aug_adj2mask)

else:
    adj = adj.todense()
    aug_adj1edge = aug_adj1edge.todense()
    aug_adj2edge = aug_adj2edge.todense()

    aug_adj1mask = aug_adj1mask.todense()
    aug_adj2mask = aug_adj2mask.todense()

# '''
# ------------------------------------------------------------
# mask
# ------------------------------------------------------------
'''

# '''
# ------------------------------------------------------------
if not sparse:

    adj = torch.FloatTensor(adj[np.newaxis])
    aug_adj1edge = torch.FloatTensor(aug_adj1edge[np.newaxis])  
    aug_adj2edge = torch.FloatTensor(aug_adj2edge[np.newaxis])
    aug_adj1mask = torch.FloatTensor(aug_adj1mask[np.newaxis])
    aug_adj2mask = torch.FloatTensor(aug_adj2mask[np.newaxis])

labels = torch.FloatTensor(labels[np.newaxis])
idx_train = torch.LongTensor(idx_train)
# print("labels",labels)
print("adj",sp_adj.shape)
print("feature",features.shape)
idx_val = torch.LongTensor(idx_val)
idx_test = torch.LongTensor(idx_test)


LP = False 
prompt_vectors_file=None

print("")

lista4=[0.01] 

best_accs=0
list1=[256]
list2=[0.0001]
for lr in list2:
    for hid_units in list1:
        for a4 in lista4:
            a1 = 0.9  
            a2 = 0.9
            a3 = 0.1
            model = PrePrompt(ft_size, hid_units, nonlinearity,negetive_sample,a1,a2,a3,a4,1,0.3,prompt_vectors_file)

            if sp.issparse(adj):
                adj_dense = adj.todense()
            else:
                adj_dense = adj
            

            node_degrees = np.sum(adj_dense > 0, axis=1)
            avg_degree = np.mean(node_degrees)
            # initial_gcn_state_dict = model.gcn.state_dict().copy()
            initial_gcn_state_dict = copy.deepcopy(model.gcn.state_dict())
            optimiser = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=l2_coef)
            if torch.cuda.is_available():
                print('Using CUDA')
                model = model.cuda()
                # model = torch.nn.DataParallel(model, device_ids=[0,1]).cuda()
                features = features.cuda()

                aug_features1edge = aug_features1edge.cuda()
                aug_features2edge = aug_features2edge.cuda()
                aug_features1mask = aug_features1mask.cuda()
                aug_features2mask = aug_features2mask.cuda()
                if sparse:
                    sp_adj = sp_adj.cuda()
                    sp_aug_adj1edge = sp_aug_adj1edge.cuda()
                    sp_aug_adj2edge = sp_aug_adj2edge.cuda()
                    sp_aug_adj1mask = sp_aug_adj1mask.cuda()
                    sp_aug_adj2mask = sp_aug_adj2mask.cuda()
                else:
                    adj = adj.cuda()
                    aug_adj1edge = aug_adj1edge.cuda()
                    aug_adj2edge = aug_adj2edge.cuda()
                    aug_adj1mask = aug_adj1mask.cuda()
                    aug_adj2mask = aug_adj2mask.cuda()
                labels = labels.cuda()
                idx_train = idx_train.cuda()
                idx_val = idx_val.cuda()
                idx_test = idx_test.cuda()


            b_xent = nn.BCEWithLogitsLoss()
            xent = nn.CrossEntropyLoss()
            cnt_wait = 0
            best = 1e9
            best_t = 0
            for epoch in range(nb_epochs):
                model.train()
                optimiser.zero_grad()
                idx = np.random.permutation(nb_nodes)
                shuf_fts = features[:, idx, :]
                lbl_1 = torch.ones(batch_size, nb_nodes)
                lbl_2 = torch.zeros(batch_size, nb_nodes)
                lbl = torch.cat((lbl_1, lbl_2), 1)
                if torch.cuda.is_available():
                    shuf_fts = shuf_fts.cuda()
                    lbl = lbl.cuda()
                loss = model(features, shuf_fts, aug_features1edge, aug_features2edge, aug_features1mask, aug_features2mask,
                            sp_adj if sparse else adj,
                            sp_aug_adj1edge if sparse else aug_adj1edge,
                            sp_aug_adj2edge if sparse else aug_adj2edge,
                            sp_aug_adj1mask if sparse else aug_adj1mask,
                            sp_aug_adj2mask if sparse else aug_adj2mask,
                            sparse, None, None, None, lbl=lbl)
                print('Loss:[{:.4f}]'.format(loss.item()))

                if loss < best:
                    best = loss
                    best_t = epoch
                    cnt_wait = 0
                    torch.save(model.state_dict(), args.save_name)
                else:
                    cnt_wait += 1
                if cnt_wait == patience:
                    print('Early stopping!')
                    break
                loss.backward()
                optimiser.step()
            print('Loading {}th epoch'.format(best_t))
            model.load_state_dict(torch.load(args.save_name))
           
            model.eval()
            with torch.no_grad():
                current_adj = sp_adj if sparse else adj 
                prompt_vectors, h_base = process.generate_prompt_vectors(model, model.gcn, features, current_adj, sparse, k=10)
                torch.save(prompt_vectors, 'best_prompt_vectors.pt')
                for task, vector in prompt_vectors.items():
                    print(f"{task}: {vector.shape}")
                model.gcn.load_state_dict(initial_gcn_state_dict)


