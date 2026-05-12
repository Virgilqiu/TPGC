import numpy as np
import scipy.sparse as sp
from sklearn.metrics import f1_score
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
from downprompt import downprompt,averageemb,predict,onehot,distance2center
import csv
from tqdm import tqdm
parser = argparse.ArgumentParser("My DGI")
import torch.nn.functional as F
parser.add_argument('--dataset', type=str, default="BZR", help='data')
parser.add_argument('--aug_type', type=str, default="edge", help='aug type: mask or edge')
parser.add_argument('--drop_percent', type=float, default=0.1, help='drop percent')
parser.add_argument('--seed', type=int, default=39, help='seed')
parser.add_argument('--gpu', type=int, default=5, help='gpu')
parser.add_argument('--save_name', type=str, default='modelset/model_BZR.pkl', help='save ckpt name')
parser.add_argument('--val_name', type=str, default='noval_graphcl_BZR.pkl', help='save val')
# parser.add_argument('--local_rank', type=str, help='local rank for dist')      
args = parser.parse_args()

# world_size = torch.cuda.device_count()
# local_rank = args.local_rank
# dist_backend = 'nccl'
# dist.init_process_group(backend=dist_backend)
print('-' * 100)
print(args)
print('-' * 100)

dataset = args.dataset
aug_type = args.aug_type
drop_percent = args.drop_percent
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
seed = args.seed
random.seed(seed)
np.random.seed(seed)

import torch
import torch.nn as nn
torch.manual_seed(seed)
if torch.cuda.is_available():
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
nb_epochs = 1000
patience = 100
lr = 0.0001
l2_coef = 0.0
drop_prob = 0.0
hid_units = 256
sparse = False
pretrain_sparse = True
useMLP = False
class_num = 2
LP = False

a1 = 0.9
a2 = 0.9
a3 = 0.1
ft_size = 3

nonlinearity = 'prelu'  # special name to separate parameters

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

dataset = TUDataset(root='data', name=dataset, use_node_attr=True)

# datasampler = DistributedSampler(dataset)
full_loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False, drop_last=True)
for full_data in full_loader:
    full_features, full_adj = process.process_tu(full_data, class_num, ft_size)
    break

def normalize_to_sparse_tensor(adj_matrix):
    adj_norm = process.normalize_adj(adj_matrix + sp.eye(adj_matrix.shape[0]))
    return process.sparse_mx_to_torch_sparse_tensor(adj_norm).coalesce()

tips = 'nosoftmax'

model = PrePrompt(ft_size, hid_units, nonlinearity,a1,a2,a3,1,0.3,prompt_vectors_file='best_prompt_vectors.pt')
# model = PrePrompt(ft_size, hid_units, nonlinearity,a1,a2,a3,1,0.3,prompt_vectors_file=None)

model = model.to(device)
optimiser = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=l2_coef)
b_xent = nn.BCEWithLogitsLoss()
save_dir = os.path.dirname(args.save_name)
if save_dir:
    os.makedirs(save_dir, exist_ok=True)

best = 1e9
cnt_wait = 0
best_t = 0
use_dgi = a1 != 0
use_graphcl = a2 != 0
use_lp = a3 != 0
has_pretrain_task = use_dgi or use_graphcl or use_lp

features = torch.FloatTensor(full_features[np.newaxis]).to(device)
nb_nodes = features.shape[1]
negative_sample = None
if use_lp:
    negative_sample = torch.as_tensor(
        preprompt.prompt_pretrain_sample(full_adj, 50),
        dtype=torch.long,
        device=device,
    )
pretrain_adj = normalize_to_sparse_tensor(full_adj).to(device) if has_pretrain_task else None
if aug_type != 'edge':
    raise ValueError(f"Unsupported aug_type for execute.py pretraining: {aug_type}")
pretrain_aug_adj1edge = None
pretrain_aug_adj2edge = None
if use_graphcl:
    pretrain_aug_adj1edge = normalize_to_sparse_tensor(
        aug.aug_random_edge(full_adj, drop_percent=drop_percent)
    ).to(device)
    pretrain_aug_adj2edge = normalize_to_sparse_tensor(
        aug.aug_random_edge(full_adj, drop_percent=drop_percent)
    ).to(device)
aug_features1edge = features
aug_features2edge = features
lbl = None
if use_dgi or use_graphcl:
    lbl = torch.cat((torch.ones(1, nb_nodes), torch.zeros(1, nb_nodes)), 1).to(device)

if device.type == 'cuda':
    print('Using CUDA')

checkpoint_exists = os.path.exists(args.save_name)

if checkpoint_exists:
    print(f"Found pretrained checkpoint: {args.save_name}")
elif not has_pretrain_task:
    print("All pretraining weights are 0, skipping pretraining.")
else:
    for epoch in range(nb_epochs):
        model.train()
        optimiser.zero_grad()
        shuf_fts = features
        if use_dgi or use_graphcl:
            idx = torch.randperm(nb_nodes, device=device)
            shuf_fts = features[:, idx, :]
        loss = model(features, shuf_fts, aug_features1edge, aug_features2edge,
                       pretrain_adj,
                    pretrain_aug_adj1edge,
                    pretrain_aug_adj2edge,
                    pretrain_sparse, None, None, None, lbl=lbl, sample=negative_sample)
        print('Loss:[{:.4f}]'.format(loss.item()))
        if loss < best:
            best = loss
            best_t = epoch
            cnt_wait = 0
            torch.save(model.state_dict(), args.save_name)
        else:
            cnt_wait += 1
            print("cnt_wait",cnt_wait)

        if cnt_wait == patience:
            print('Early stopping!')
            break
        loss.backward()
        optimiser.step()
        print('Loading {}th epoch'.format(best_t))

checkpoint_exists = os.path.exists(args.save_name)

if checkpoint_exists:
    model.load_state_dict(torch.load(args.save_name, map_location=device))
else:
    print("No pretrained checkpoint loaded; using current model weights.")
print("a1",model.a1)
print("a2",model.a2)
print("a3",model.a3)

dgiprompt, graphcledgeprompt, lpprompt = model.get_prompt_tensors()

list = [1,2,3,4,5,6,7,8,9,10]
downlrlist = [0.1]

for downlr in downlrlist:

    for shotnum in list:
        tot = torch.zeros(1)
        tot = tot.cuda()
        accs = []
        for seed in range(36,37):
            test_adj = torch.load(
                "data/fewshot_BZR_graph/testset/adj.pt").cuda()
            testfeature = torch.load(
                "data/fewshot_BZR_graph/testset/feature.pt").cuda()
            testlbls = torch.load(
                "data/fewshot_BZR_graph/testset/labels.pt").cuda()
            testgraphlen = torch.load(
                    "data/fewshot_BZR_graph/testset/graph_len.pt").cuda()
            # print("lbls", lbls)
            testfeature, _ = model.embed(testfeature, test_adj, sparse, None, LP)
            testfeature = testfeature.squeeze()

            print('-' * 100)
            print("test_lbls", testlbls.shape)
            print("testlbl", testlbls)

            b_xent = nn.BCEWithLogitsLoss()
            xent = nn.CrossEntropyLoss()

            cnt_wait = 0
            
            best_t = 0
            for i in range(100):
                np.random.seed(seed)
                torch.manual_seed(seed)
                torch.cuda.manual_seed(seed)
                print("tasknum",i)
                best = 1e9
                cnt_wait = 0
                # pretrain_lbls = torch.LongTensor(shotnum * class_num, ).cuda()
                # pretrain_embs = torch.FloatTensor(shotnum * class_num, hid_units).cuda()
                print("downlr",downlr)
                pretrain_adj = torch.load(
                    "data/fewshot_BZR_graph/{}shot_BZR_graph/{}/adj.pt".format(shotnum, i))
                prefeature = torch.load(
                    "data/fewshot_BZR_graph/{}shot_BZR_graph/{}/feature.pt".format(shotnum, i))
                lbls = torch.load(
                    "data/fewshot_BZR_graph/{}shot_BZR_graph/{}/labels.pt".format(shotnum, i)).cuda()
                prelbls = lbls.cpu().numpy()
                prelbls = torch.LongTensor(prelbls).cuda()
                # prelbls = onehot(lbls, class_num)
                graphlen = torch.load(
                    "data/fewshot_BZR_graph/{}shot_BZR_graph/{}/graph_len.pt".format(shotnum, i))
                prefeature = torch.FloatTensor(prefeature).cuda()
                pretrain_adj = torch.FloatTensor(pretrain_adj).cuda()
                pretrain_embs, _ = model.embed(prefeature, pretrain_adj, sparse, None, LP)
                # tmp_embs = prompt * tmp_embs
                pretrain_embs = pretrain_embs.squeeze()
                print("true", lbls)
                # print("pretrain_emb",pretrain_embs)

                log = downprompt(
                    dgiprompt, graphcledgeprompt, lpprompt, hid_units, class_num,
                    prompt_weights=(a1, a2, a3),
                )
                # opt = torch.optim.Adam(log.parameters(),downstreamprompt.parameters(),lr=0.01, weight_decay=0.0)
                opt = torch.optim.Adam(log.parameters(), lr=downlr)
                log.cuda()
                pat_steps = 0
                best_acc = torch.zeros(1)
                best_acc = best_acc.cuda()
                for epoch_num in range(300):
                    log.train()
                    opt.zero_grad()
                    train_embs = log(pretrain_embs,graphlen)
                    c_embedding = averageemb(lbls,train_embs,class_num)
                    logits = predict(shotnum * class_num,class_num,train_embs,c_embedding).cuda()

                    loss = xent(logits, prelbls)
                    if loss < best:
                        best = loss
                        torch.save(log.state_dict(), args.val_name)
                        best_t = epoch_num
                        cnt_wait =0 
                    else:
                        cnt_wait = cnt_wait+1
                    
                    if cnt_wait == patience:
                        cnt_wait = 0
                        break
                    loss.backward()
                    opt.step()

                print("best epoch",best_t)

                log.load_state_dict(torch.load(args.val_name))
                # log.eval()
                train_embs = log(pretrain_embs,graphlen)
                c_embedding = averageemb(lbls,train_embs,class_num)
                test_embs = log(testfeature,testgraphlen)
                # c_embedding = averageemb(test_lbls,test_embs,class_num)
                logits = predict(testlbls.shape[0],class_num,test_embs,c_embedding)
                # print("logits",logits)
                # print(log.a)
                preds = torch.argmax(logits, dim=1)
                print("preds",preds)
                # print("test_lbls",test_lbls)
                acc = torch.sum(preds == testlbls).float() / testlbls.shape[0]
                accs.append(acc * 100)
                # print('acc:[{:.4f}]'.format(acc)
                
                tot += acc
                print("current total acc",tot/(i+1))

        print('-' * 100)

        print("downlr",downlr)
        print(f"Shot: {shotnum}")
        print('Average accuracy:[{:.4f}]'.format(tot.item() / 50))
        accs = torch.stack(accs)
        print('Mean:[{:.4f}]'.format(accs.mean().item()))
        print('Std :[{:.4f}]'.format(accs.std().item()))
        print('-' * 100)
        row = [args.save_name,downlr,shotnum, accs.mean().item(),accs.std().item(),tips]
        out = open("data/model_BZR_val.csv", "a", newline="")
        csv_writer = csv.writer(out, dialect="excel")
        csv_writer.writerow(row)
        # print("test_lablels", test_lbls)

    # # if best_accs < accs.mean().item():
    # #     best_accs = accs.mean().item()
    # #     best_a1 = a1
    # #     best_a2 = a2
    # #     best_hid = hid_units


    # # print("best_hid=",best_hid)
    # # print("best_accs=",best_accs)
    # # print("best_a1=",best_a1)
    # # print("best_a2=",best_a2)
