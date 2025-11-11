import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import ElasticNet

import torch
import torch.nn as nn
import torch.nn.functional as F


class SLIM(object):
    def __init__(self, user_num, item_num, topk=100,
                 l1_ratio=0.1, alpha=1.0, positive_only=True, mode='origin', dataset_name=None):
        """SLIM with ElasticNet"""
        self.md = ElasticNet(alpha=alpha, 
                             l1_ratio=l1_ratio, 
                             positive=positive_only, 
                             fit_intercept=False,
                             copy_X=False,
                             precompute=True,
                             selection='random',
                             max_iter=100,
                             tol=1e0
                            )
        self.item_num = item_num
        self.user_num = user_num
        self.topk = topk

        self.w_sparse = None
        self.A_tilde = None
        self.mode=mode
        self.dataset_name = dataset_name
        print(f'user num: {user_num}, item num: {item_num}')

    def fit(self, df, verbose=True):
        if self.mode == 'origin':
            train = sp.csc_matrix((df['rating'].values, (df['user'].values, df['item'].values)), shape=(self.user_num, self.item_num))
        else:
            if not self.dataset_name:
                raise ValueError("dataset_name must be provided when mode!='origin'")
            train = sp.load_npz(f'./dok_matrix_{self.dataset_name}.npz').tocsc()
        dataBlock = 10000000

        rows, cols, values = (np.zeros(dataBlock, dtype=np.int32), np.zeros(dataBlock, dtype=np.int32), np.zeros(dataBlock, dtype=np.float32))

        numCells = 0

        import time
        start_time = time.time()
        start_time_printBatch = start_time

        for currentItem in range(self.item_num):
            y = train[:, currentItem].toarray()

            # set the j-th column of X to zero
            start_pos = train.indptr[currentItem]
            end_pos = train.indptr[currentItem + 1]

            current_item_data_backup = train.data[start_pos:end_pos].copy(); train.data[start_pos:end_pos] = 0.0

            # fit one ElasticNet model per column
            self.md.fit(train, y)

            nonzero_model_coef_index = self.md.sparse_coef_.indices
            nonzero_model_coef_value = self.md.sparse_coef_.data

            local_topK = min(len(nonzero_model_coef_value)-1, self.topk)

            top_idx = np.argpartition(-nonzero_model_coef_value, max(local_topK-1, 0))[:local_topK]; ranking = top_idx[np.argsort(-nonzero_model_coef_value[top_idx])]

            for index in range(len(ranking)):
                if numCells == len(rows):
                    rows = np.concatenate((rows, np.zeros(dataBlock, dtype=np.int32)))
                    cols = np.concatenate((cols, np.zeros(dataBlock, dtype=np.int32)))
                    values = np.concatenate((values, np.zeros(dataBlock, dtype=np.float32)))

                rows[numCells] = nonzero_model_coef_index[ranking[index]]
                cols[numCells] = currentItem
                values[numCells] = nonzero_model_coef_value[ranking[index]]

                numCells += 1

            train.data[start_pos:end_pos] = current_item_data_backup

            if verbose and (time.time() - start_time_printBatch > 300 or (currentItem + 1) % 1000 == 0 or currentItem == self.item_num - 1):
                print('SLIMElasticNetRecommender: Processed {} ({:.2f}%) in {:.2f} minutes. Items/s: {:.0f}'.format(
                    currentItem+1, 100.0*(currentItem+1)/self.item_num, (time.time()-start_time)/60, currentItem/max(time.time()-start_time, 1e-9)
                ), flush=True); start_time_printBatch = time.time()

        # generate the sparse weight matrix
        self.w_sparse = sp.csr_matrix((values[:numCells], (rows[:numCells], cols[:numCells])),
                                      shape=(self.item_num, self.item_num), dtype=np.float32)

        self.A_tilde = train.tocsr().dot(self.w_sparse).toarray()

        sp.save_npz(f'sparse_{self.dataset_name or "dataset"}_{self.mode}_Sparse.npz', self.w_sparse)
        print("save done!")
    def predict(self, u, i):

        return self.A_tilde[u, i]


class UltraGCN(nn.Module):
    def __init__(self, params, constraint_mat, ii_constraint_mat, ii_neighbor_mat):
        super(UltraGCN, self).__init__()
        self.user_num = params['user_num']
        self.item_num = params['item_num']
        self.embedding_dim = params['embedding_dim']
        self.w1 = params['w1']
        self.w2 = params['w2']
        self.w3 = params['w3']
        self.w4 = params['w4']

        self.negative_weight = params['negative_weight']
        self.gamma = params['gamma']
        self.lambda_ = params['lambda']

        self.user_embeds = nn.Embedding(self.user_num, self.embedding_dim)
        self.item_embeds = nn.Embedding(self.item_num, self.embedding_dim)

        self.constraint_mat = {k: (v.to(params['device']) if torch.is_tensor(v) else v) for k, v in constraint_mat.items()}
        self.ii_constraint_mat = ii_constraint_mat  
        self.ii_neighbor_mat = ii_neighbor_mat    

        self.initial_weight = params['initial_weight']
        self.initial_weights()

        self.x1 = params['item_num']
        self.x2 = params['negative_num']
        self.x3 = params['sampling_sift_pos']
        self.device = params['device']

    def initial_weights(self):
        nn.init.normal_(self.user_embeds.weight, std=self.initial_weight)
        nn.init.normal_(self.item_embeds.weight, std=self.initial_weight)

    def get_omegas(self, users, pos_items, neg_items):
        device = self.get_device()
        if self.w2 > 0:
            pos_weight = torch.mul(self.constraint_mat['beta_uD'][users], self.constraint_mat['beta_iD'][pos_items]).to(device)
            pos_weight = self.w1 + self.w2 * pos_weight
        else:
            pos_weight = self.w1 * torch.ones(len(pos_items)).to(device)

        if self.w4 > 0:
            neg_weight = torch.mul(torch.repeat_interleave(self.constraint_mat['beta_uD'][users], neg_items.size(1)),
                                   self.constraint_mat['beta_iD'][neg_items.flatten()]).to(device)
            neg_weight = self.w3 + self.w4 * neg_weight
        else:
            neg_weight = self.w3 * torch.ones(neg_items.size(0) * neg_items.size(1)).to(device)

        weight = torch.cat((pos_weight, neg_weight))
        return weight

    def cal_loss_L(self, users, pos_items, neg_items, omega_weight, weight):
        device = self.get_device()
        user_embeds = self.user_embeds(users)
        pos_embeds = self.item_embeds(pos_items)
        neg_embeds = self.item_embeds(neg_items)

        pos_scores = (user_embeds * pos_embeds).sum(dim=-1)
        user_embeds = user_embeds.unsqueeze(1)
        neg_scores = (user_embeds * neg_embeds).sum(dim=-1)

        neg_labels = torch.zeros(neg_scores.size()).to(device)
        neg_loss = F.binary_cross_entropy_with_logits(
            neg_scores, neg_labels,
            weight=omega_weight[len(pos_scores):].view(neg_scores.size()),
            reduction='none'
        ).mean(dim=-1)

        pos_labels = torch.ones(pos_scores.size()).to(device)
        pos_loss = F.binary_cross_entropy_with_logits(
            pos_scores, pos_labels,
            weight=omega_weight[:len(pos_scores)],
            reduction='none'
        )

        loss = weight * (pos_loss + neg_loss * self.negative_weight)
        return loss.sum()

    def norm_loss(self):
        loss = 0.0
        for parameter in self.parameters():
            loss += torch.sum(parameter ** 2)
        return loss / 2

    def forward(self, users, pos_items, neg_items, weight):
        omega_weight = self.get_omegas(users, pos_items, neg_items)
        loss = self.cal_loss_L(users, pos_items, neg_items, omega_weight, weight)
        loss += self.gamma * self.norm_loss()
        return loss

    def test_foward(self, users):
        items = torch.arange(self.item_num).to(users.device)
        user_embeds = self.user_embeds(users)
        item_embeds = self.item_embeds(items)
        return user_embeds.mm(item_embeds.t())

    def get_device(self):
        return self.user_embeds.weight.device 