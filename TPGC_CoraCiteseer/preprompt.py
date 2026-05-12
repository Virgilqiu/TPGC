import torch
import torch.nn as nn
import torch.nn.functional as F
from models import DGI, GraphCL, Lp,GcnLayers,DGIprompt,GraphCLprompt,Lpprompt
from layers import GCN, AvgReadout 
import tqdm
import numpy as np

class PrePrompt(nn.Module):
    def __init__(self, n_in, n_h, activation,sample,a1,a2,a3,a4,num_layers_num,p,prompt_vectors_file):
        super(PrePrompt, self).__init__()


        dgi_prompt_tensor = None
        graphcl_prompt_tensor = None
        lp_prompt_tensor = None
        dgiprompt_prompt_tensor = None
        graphclprompt_prompt_tensor = None
        lpprompt_prompt_tensor = None

        prompt_dimensions = {}
        adapters = {}
        target_dim = n_in
        tasks = ['dgiprompt', 'graphclprompt', 'lpprompt']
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
                for task_name in tasks:
                    if task_name in prompt_vectors:

                        tensor = prompt_vectors[task_name].to(device)
                        current_dim = tensor.shape[1]
                        prompt_dimensions[task_name] = tuple(tensor.shape)
                        

                        final_tensor = tensor
                        if current_dim != target_dim:

                            if task_name not in adapters:
                                adapters[task_name] = PromptDimensionAdapter(input_dim=current_dim, output_dim=target_dim).to(device)
                                print(f"Created adapter for {task_name}: {current_dim} -> {target_dim}")
                            

                            final_tensor = adapters[task_name](tensor)

                        if task_name == 'dgiprompt':
                            dgiprompt_prompt_tensor = final_tensor
                        elif task_name == 'graphclprompt':
                            graphclprompt_prompt_tensor = final_tensor
                        elif task_name == 'lpprompt':
                            lpprompt_prompt_tensor = final_tensor
                
            except FileNotFoundError:
                print(f"Warning: prompt vector file {prompt_vectors_file} not found; using random initialization for all tasks.")
            except Exception as e:
                print(f"Error loading prompt vector file: {e}; using random initialization for all tasks.")

        self.dgi = DGI(n_in, n_h, activation,prompt_tensor=dgi_prompt_tensor)
        self.graphcledge = GraphCL(n_in, n_h, activation,prompt_tensor=graphcl_prompt_tensor)
        self.lp = Lp(n_in, n_h,prompt_tensor=lp_prompt_tensor)
        self.gcn = GcnLayers(n_in, n_h,num_layers_num,p)
        self.read = AvgReadout()

        self.weighted_feature=weighted_feature(a1,a2,a3)

        self.a1 = a1   # weight for dgi 
        self.a2 = a2   # weight for graphcl
        self.a3 = a3   # weight for lp
        self.a4 = a4   # weight for prompt     
        self.dgiprompt = DGIprompt(n_in, n_h, activation,prompt_tensor=dgiprompt_prompt_tensor)
        self.graphcledgeprompt = GraphCLprompt(n_in, n_h, activation,prompt_tensor=graphclprompt_prompt_tensor)
        self.lpprompt = Lpprompt(n_in, n_h,prompt_tensor=lpprompt_prompt_tensor)
        self.sample = torch.tensor(sample,dtype=int).cuda()
        # print("sample",self.sample)


        # self.dffprompt = weighted_prompt(2)
        self.loss = nn.BCEWithLogitsLoss()
        self.act = nn.ELU()


    def forward(self, seq1, seq2, seq3, seq4, seq5, seq6, adj, aug_adj1edge, aug_adj2edge, aug_adj1mask, aug_adj2mask,
                sparse, msk, samp_bias1, samp_bias2,
                lbl):
        
        # self._update_prompts()
        
        seq1 = torch.squeeze(seq1,0)
        seq2 = torch.squeeze(seq2,0)
        seq3 = torch.squeeze(seq3,0)
        seq4 = torch.squeeze(seq4,0)
    

        logits1 = self.dgi(self.gcn, seq1, seq2, adj, sparse, msk, samp_bias1, samp_bias2)
        logits2 = self.graphcledge(self.gcn, seq1, seq2, seq3, seq4, adj, aug_adj1edge, aug_adj2edge, sparse, msk,
                                   samp_bias1,
                                   samp_bias2, aug_type='edge')
        logits3 = self.lp(self.gcn,seq1,adj,sparse)
        

        logits4 = self.dgiprompt(self.gcn, seq1, seq2, adj, sparse, msk, samp_bias1, samp_bias2)
        logits5 = self.graphcledgeprompt(self.gcn, seq1, seq2, seq3, seq4, adj, aug_adj1edge, aug_adj2edge, sparse, msk,
                                   samp_bias1,
                                   samp_bias2, aug_type='edge')
        logits6 = self.lpprompt(self.gcn,seq1,adj,sparse)
        # print("logits1=",logits1)
        # print("logits2=",logits2)
        # print("logits3=",logits3)
        # print("logitssize=",logits3.shape)
        # print("logits1=",logits1)
        # print("logits1size=",logits1.shape)
        # print("lbl",lbl)

        # print("lblsize",lbl.shape)


        logits11 = logits1 + self.a4*logits4
        logits22 = logits2 + self.a4*logits5
        logits33 = logits3 + self.a4*logits6

        # logits11 = self.dffprompt(logits1,logits4)
        # logits22 = self.dffprompt(logits2,logits5)
        # logits33 = self.dffprompt(logits3,logits6)

        dgiloss = self.loss(logits11, lbl)
        graphcledgeloss = self.loss(logits22, lbl)
        lploss = compareloss(logits33,self.sample,temperature=1.5)

        # print("promptdgi",self.dgi.prompt)
        # print("gcn",self.gcn.fc.weight)
        # print("promptLP",self.lp.prompt)


        # print("dgiloss",dgiloss)
        # print("graphcl",graphcledgeloss)
        # print("lploss",'{:.8f}'.format(lploss)) 

        # print("a1=", self.a1, "a2=", self.a2,"a3=",self.a3)
        # ret =self.weighted_feature(dgiloss,graphcledgeloss,lploss)
        ret = self.a1 * dgiloss + self.a2 * graphcledgeloss + self.a3 * lploss


        # ret2 = self.a1 * dgilossprompt + self.a2 * graphcledgelossprompt + self.a3 * lplosspropmt
        
        # ret = ret1 +self.a4*ret2

        return ret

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
    temp=temp.cuda()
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
    print("#############")
    print("start sampling disconnected tuples")
    for i in tqdm.trange(nodenum):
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


class weighted_feature(nn.Module):
    def __init__(self,a1,a2,a3):
        super(weighted_feature, self).__init__()
        self.weight= nn.Parameter(torch.FloatTensor(1,3), requires_grad=True)
        self.reset_parameters(a1,a2,a3)  
    def reset_parameters(self,a1,a2,a3):
        # torch.nn.init.xavier_uniform_(self.weight)

        self.weight[0][0].data.fill_(a1)
        self.weight[0][1].data.fill_(a2)
        self.weight[0][2].data.fill_(a3)

    def forward(self, graph_embedding1,graph_embedding2,graph_embedding3):
        print("weight",self.weight)
        graph_embedding= self.weight[0][0] * graph_embedding1 + self.weight[0][1] * graph_embedding2 + self.weight[0][2] * graph_embedding3
        return graph_embedding
    

class PromptDimensionAdapter(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(PromptDimensionAdapter, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.activation = nn.ReLU()
        
    def forward(self, prompt_vector):

        adapted_prompt = self.linear(prompt_vector)
        adapted_prompt = self.activation(adapted_prompt)
        return adapted_prompt
