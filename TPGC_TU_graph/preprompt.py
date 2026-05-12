import torch
import torch.nn as nn
import torch.nn.functional as F
from models import DGI, GraphCL, Lp,GcnLayers
from layers import GCN, AvgReadout 
import tqdm
import numpy as np
class PrePrompt(nn.Module):
    def __init__(self, n_in, n_h, activation,a1,a2,a3,num_layers_num,p,prompt_vectors_file):
        super(PrePrompt, self).__init__()

        dgi_prompt_tensor = None
        graphcl_prompt_tensor = None
        lp_prompt_tensor = None
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        if prompt_vectors_file is not None:
            try:
                prompt_vectors = torch.load(prompt_vectors_file,map_location=device)

                if 'dgi' in prompt_vectors :
                    dgi_prompt_tensor = prompt_vectors['dgi'].to(device)
 
                if 'graphcl' in prompt_vectors :
                    graphcl_prompt_tensor = prompt_vectors['graphcl'].to(device)

                if 'lp' in prompt_vectors :
                    lp_prompt_tensor = prompt_vectors['lp'].to(device)

            except FileNotFoundError:
                print(f"Warning: prompt vector file {prompt_vectors_file} not found; using random initialization for all tasks.")
            except Exception as e:
                print(f"Error loading prompt vector file: {e}; using random initialization for all tasks.")

        self.dgi = DGI(n_in, n_h, activation,prompt_tensor=dgi_prompt_tensor)
        self.graphcledge = GraphCL(n_in, n_h, activation,prompt_tensor=graphcl_prompt_tensor)
        self.graphclmask = GraphCL(n_in, n_h, activation,prompt_tensor=graphcl_prompt_tensor)
        self.lp = Lp(n_in, n_h,prompt_tensor=lp_prompt_tensor)
        self.gcn = GcnLayers(n_in, n_h,num_layers_num,p)
        self.read = AvgReadout()


        self.a1 = a1
        self.a2 = a2
        self.a3 = a3
        self.use_dgi = self.a1 != 0
        self.use_graphcl = self.a2 != 0
        self.use_lp = self.a3 != 0

        # self.sample = torch.tensor(sample,dtype=int).cuda()
        # print("sample",self.sample)
        self.loss = nn.BCEWithLogitsLoss()


    def forward(self, seq1, seq2, seq3, seq4, adj, aug_adj1edge, aug_adj2edge, 
                sparse, msk, samp_bias1, samp_bias2,
                lbl,sample):
        seq1 = torch.squeeze(seq1,0)
        seq2 = torch.squeeze(seq2,0)
        seq3 = torch.squeeze(seq3,0)
        seq4 = torch.squeeze(seq4,0)
        ret = torch.zeros((), device=seq1.device)

        if self.use_dgi:
            logits1 = self.dgi(self.gcn, seq1, seq2, adj, sparse, msk, samp_bias1, samp_bias2)
            dgiloss = self.loss(logits1, lbl)
            ret = ret + self.a1 * dgiloss

        if self.use_graphcl:
            logits2 = self.graphcledge(
                self.gcn, seq1, seq2, seq3, seq4, adj, aug_adj1edge, aug_adj2edge,
                sparse, msk, samp_bias1, samp_bias2, aug_type='edge'
            )
            graphcledgeloss = self.loss(logits2, lbl)
            ret = ret + self.a2 * graphcledgeloss

        if self.use_lp:
            if torch.is_tensor(sample):
                negative_sample = sample.to(seq1.device)
            else:
                negative_sample = torch.as_tensor(sample, dtype=torch.long, device=seq1.device)
            logits3 = self.lp(self.gcn,seq1,adj,sparse)
            lploss = compareloss(logits3,negative_sample,temperature=1.5)
            lploss.requires_grad_(True)
            ret = ret + self.a3 * lploss
        
        # print("promptdgi",self.dgi.prompt)
        # print("gcn",self.gcn.fc.weight)
        # print("promptLP",self.lp.prompt)


        # print("dgiloss",dgiloss)
        # print("graphcl",graphcledgeloss)
        # print("lploss",'{:.8f}'.format(lploss)) 
# 
        # print("a1=", self.a1, "a2=", self.a2,"a3=",self.a3)
        return ret

    def get_prompt_tensors(self):
        return (
            self.dgi.prompt if self.use_dgi else None,
            self.graphcledge.prompt if self.use_graphcl else None,
            self.lp.prompt if self.use_lp else None,
        )

    def embed(self, seq, adj, sparse, msk,LP):
        # print("seq",seq.shape)
        # print("adj",adj.shape)
        h_1 = self.gcn(seq, adj, sparse,LP)
        c = self.read(h_1, msk)

        return h_1.detach(), c.detach()




def mygather(feature, index):
    # print("index",index)
    # print("indexsize",index.shape)  
    input_size=index.size(0)
    index = index.flatten()
    index = index.reshape(len(index), 1)
    index = torch.broadcast_to(index, (len(index), feature.size(1)))
    # print(tuples)

    # print("feature",feature)
    # print("featuresize",feature.shape)
    # print("index",index)
    # print("indexsize",index.shape)
    res = torch.gather(feature, dim=0, index=index)
    return res.reshape(input_size,-1,feature.size(1))


def compareloss(feature,tuples,temperature):
    # print("feature",feature)
    # print("tuple",tuples)
    # feature=feature.cpu()
    # tuples = tuples.cpu()
    h_tuples=mygather(feature,tuples)
    # print("tuples",h_tuples)
    temp = torch.arange(0, len(tuples))
    temp = temp.reshape(-1, 1)
    temp = torch.broadcast_to(temp, (temp.size(0), tuples.size(1)))
    # temp = m(temp)
    temp = temp.to(feature.device)
    h_i = mygather(feature, temp)
    # print("h_i",h_i)
    # print("h_tuple",h_tuples)
    sim = F.cosine_similarity(h_i, h_tuples, dim=2)
    # print("sim",sim)
    exp = torch.exp(sim)
    exp = exp / temperature
    exp = exp.permute(1, 0)
    numerator = exp[0].reshape(-1, 1)
    denominator = exp[1:exp.size(0)]
    denominator = denominator.permute(1, 0)
    denominator = denominator.sum(dim=1, keepdim=True)

    # print("numerator",numerator)
    # print("denominator",denominator)
    res = -1 * torch.log(numerator / denominator)
    return res.mean()


def prompt_pretrain_sample(adj,n):
    nodenum=adj.shape[0]
    indices=adj.indices
    indptr=adj.indptr
    res=np.zeros((nodenum,1+n))
    whole=np.array(range(nodenum))
    # print("#############")
    # print("start sampling disconnected tuples")
    for i in range(nodenum):
        nonzero_index_i_row=indices[indptr[i]:indptr[i+1]]
        zero_index_i_row=np.setdiff1d(whole,nonzero_index_i_row)
        np.random.shuffle(nonzero_index_i_row)
        np.random.shuffle(zero_index_i_row)
        if np.size(nonzero_index_i_row)==0:
            res[i][0] = i
        else:
            res[i][0]=nonzero_index_i_row[0]
        res[i][1:1+n]=zero_index_i_row[0:n]
    return res.astype(int)

