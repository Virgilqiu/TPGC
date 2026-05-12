import numpy as np
import scipy.sparse as sp
import random
from models import LogReg
from preprompt import PrePrompt
import preprompt
from utils import process
import pdb
import aug
import os
import tqdm
import argparse
import csv
from tqdm import tqdm
from scipy.sparse import block_diag
parser = argparse.ArgumentParser("My DGI")
import torch.nn.functional as F
parser.add_argument('--dataset', type=str, default="ENZYMES", help='data')
parser.add_argument('--aug_type', type=str, default="edge", help='aug type: mask or edge')
parser.add_argument('--drop_percent', type=float, default=0.1, help='drop percent')
parser.add_argument('--seed', type=int, default=39, help='seed')
parser.add_argument('--gpu', type=int, default=1, help='gpu')
parser.add_argument('--save_name', type=str, default='modelset/model_ENZYMES.pkl', help='save ckpt name')

# parser.add_argument('--local_rank', type=str, help='local rank for dist')      
args = parser.parse_args()

print('-' * 100)
print(args)
print('-' * 100)

dataset = args.dataset
aug_type = args.aug_type
drop_percent = args.drop_percent
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "7"
seed = args.seed
random.seed(seed)
np.random.seed(seed)

import torch
import torch.nn as nn
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
# torch.cuda.set_device(int(local_rank))

from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
# training params

# idx_train = torch.load("data/fewshot/0/idx.pt").type(torch.long).cuda()
batch_size = 8
nb_epochs = 1
patience = 100
lr = 0.0001
l2_coef = 0.0
drop_prob = 0.0
hid_units = 256
sparse = False
useMLP = False
class_num = 3
LP = False


nonlinearity = 'prelu'  # special name to separate parameters

dataset = TUDataset(root='data', name='ENZYMES',use_node_attr=True)

# datasampler = DistributedSampler(dataset)


loader = DataLoader(dataset,batch_size=batch_size,shuffle=True,drop_last=True)

a1 = 0.9
a2 = 0.9
a3 = 0.1
ft_size = 18

tips = 'nosoftmax'
prompt_vectors_file=None
model = PrePrompt(ft_size, hid_units, nonlinearity,a1,a2,a3,1,0.3,prompt_vectors_file)

model = model.cuda()


best = 1e9
initial_gcn_state_dict = model.gcn.state_dict().copy()

all_features = []  
all_adjs = []   

for epoch in range(nb_epochs):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    loss = 0
    regloss = 0
    for step, data in enumerate(loader):
        features,adj,nodelabels= process.process_tu(data,ft_size)

        negetive_sample = preprompt.prompt_pretrain_sample(adj,100)


        nb_nodes = features.shape[0]  # node number
        # ft_size = features.shape[1]  # node features dim
        nb_classes = nodelabels.shape[1]  # classes = 6

        features = torch.FloatTensor(features[np.newaxis])
        all_features.append(features.squeeze(0))  


        adj = process.normalize_adj(adj + sp.eye(adj.shape[0]))
        if sparse:
            sp_adj = process.sparse_mx_to_torch_sparse_tensor(adj)
            all_adjs.append(sp_adj)
        else:
            adj_dense = (adj + sp.eye(adj.shape[0])).todense()
            adj_tensor = torch.FloatTensor(adj_dense)
            all_adjs.append(adj_tensor)

    # if graph_embeddings_list:


    # else:
    #     graph_embeddings_full = torch.FloatTensor(0, ft_size)

    if all_features:
        features_full = torch.cat(all_features, dim=0)
    else:
        features_full = torch.FloatTensor(0, ft_size)

    if all_adjs:

        if sparse:

            adj_full = process.merge_sparse_tensors(all_adjs)  
        else:

            adj_numpy_list = [adj_i.cpu().numpy() for adj_i in all_adjs]
            adj_full = block_diag(adj_numpy_list).tocsr()
            adj_full = torch.FloatTensor(adj_full.todense())
    else:
        adj_full = torch.FloatTensor(0, 0)


    if torch.cuda.is_available():
        features_full = features_full.cuda()
        adj_full = adj_full.cuda()

    model.eval()
    with torch.no_grad():
        current_adj = adj_full
        # current_adj = sp_adj if sparse else adj
        prompt_vectors, h_base = process.generate_prompt_vectors(model, model.gcn, features_full, current_adj, sparse, k=10)
        torch.save(prompt_vectors, 'best_prompt_vectors.pt')
        for task, vector in prompt_vectors.items():
            print(f"{task}: {vector.shape}")
        model.gcn.load_state_dict(initial_gcn_state_dict)
