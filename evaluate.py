import torch
import torch.nn as nn
import numpy as np
import scipy.sparse as sp
import configparser
import argparse
import torch.utils.data as data
from util import load_data as util_load_data, test as util_test


def data_param_prepare(config_file):
    config = configparser.ConfigParser()
    config.read(config_file)

    params = {}
    params['dataset'] = config['Training']['dataset']
    params['gpu'] = config['Training']['gpu']
    device = torch.device('cuda:' + params['gpu'] if torch.cuda.is_available() else 'cpu')
    params['device'] = device

    params['test_batch_size'] = config.getint('Testing', 'test_batch_size')
    params['topk'] = config.getint('Testing', 'topk')

    train_file_path = config['Training']['train_file_path']
    test_file_path = config['Testing']['test_file_path']

    # 使用 util.load_data 读入数据
    train_data, test_data, train_mat, user_num, item_num, _ = util_load_data(train_file_path, test_file_path)
    test_loader = data.DataLoader(list(range(user_num)), batch_size=params['test_batch_size'], shuffle=False, num_workers=0)

    params['user_num'] = user_num
    params['item_num'] = item_num

    # 测试遮罩矩阵
    mask = torch.zeros(user_num, item_num, device=device, dtype=torch.float32)
    for (u, i, _) in train_data:
        mask[u][i] = -np.inf

    # 测试集 Ground Truth
    test_ground_truth_list = [[] for _ in range(user_num)]
    for (u, i) in test_data:
        test_ground_truth_list[u].append(i)

    return params, test_loader, mask, test_ground_truth_list, train_mat


class SD(nn.Module):
    def __init__(self, params, train_mat):
        super(SD, self).__init__()
        self.user_num = params['user_num']
        self.item_num = params['item_num']
        self.train_mat = train_mat

        # 读取预训练的用户与物品嵌入
        paths = "./sad_" + params['dataset'] + ".pt"
        x = torch.load(paths)
        user_embed = x['user_embeds.weight']
        item_embed = x['item_embeds.weight']
        print(user_embed.shape, item_embed.shape)

        from util import map_dataset_name, get_default_k1_k2_beta, SELECTIONS
        names = map_dataset_name(params['dataset'])

        self.user_embeds = nn.Embedding.from_pretrained(torch.nn.Parameter(user_embed))
        self.item_embeds = nn.Embedding.from_pretrained(torch.nn.Parameter(item_embed))

        mode = params['modes']
        # 默认 selection：train -> origin, test -> ablation
        default_selection = 'origin' if mode == 'train' else 'ablation'
        selection = params.get('selection', default_selection)
        if selection not in SELECTIONS:
            selection = default_selection
        self.read_path = "./sparse_" + names + "_" + selection + "_Sparse.npz"
        loaded_matrix = sp.load_npz(self.read_path)
        P = user_embed.cpu() @ item_embed.T.cpu()

        K1_default, K2_default, beta_default = get_default_k1_k2_beta(mode, names)

        # 支持通过 params 覆盖默认值
        K1 = params.get('K1', K1_default)
        K2 = params.get('K2', K2_default)
        self.beta = params.get('beta', beta_default)
        alpha = params.get('alpha', 0.3)
        print("PPok")
        P2 = retain_top_k_values(P, K1, K2, alpha)
        del P
        print("ok")

        Q2 = train_mat.toarray()
        Q3 = torch.tensor(Q2)
        del Q2
        Q3[(P2 == alpha) & (Q3 == 0)] = alpha
        Q3[(P2 == alpha) & (Q3 == 1)] += alpha
        del P2
        print("ok2")

        Q4 = Q3.numpy()
        Q5 = sp.dok_matrix(Q4)
        if mode == "train":
            sp.save_npz('dok_matrix_' + names + '.npz', Q5.tocsr())
        else:
            QQ = loaded_matrix
            self.Q6 = Q5 @ QQ
        print("done")

    def test_foward(self, users):
        items = torch.arange(self.item_num).to(users.device)
        user_embeds = self.user_embeds(users)
        item_embeds = self.item_embeds(items)
        user_idx = users.detach().cpu().numpy()
        U_1 = np.array(self.Q6[user_idx, :].todense())
        ret = torch.from_numpy(U_1).to(user_embeds.dtype).to(users.device)
        return self.beta * ret + user_embeds.mm(item_embeds.t())

    def get_device(self):
        return self.user_embeds.weight.device


def retain_top_k_values(tensor, k1, k2, alpha=0.5):
    top_k_indices_row = torch.topk(tensor, k1, dim=1, largest=True)[1].cpu()
    top_k_indices_col = torch.topk(tensor, k2, dim=0, largest=True)[1].cpu()

    result_tensor = torch.zeros_like(tensor.cpu())
    result_tensor.scatter_(1, top_k_indices_row, alpha)
    result_tensor.scatter_(0, top_k_indices_col, alpha)
    return result_tensor


def run_evaluate(config_file: str, modes: str, **kwargs):
    params, test_loader, mask, test_ground_truth_list, train_mat = data_param_prepare(config_file)
    params['modes'] = modes
    for key in ['K1', 'K2', 'beta', 'alpha', 'selection']:
        if key in kwargs and kwargs[key] is not None:
            params[key] = kwargs[key]
    print(params)

    sparse_dense = SD(params, train_mat).to(params['device'])

    if modes == 'test':
        return util_test(sparse_dense, test_loader, test_ground_truth_list, mask, params['topk'], params['user_num'])
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_file', type=str, help='config file path')
    parser.add_argument('--modes', type=str, help='train or test')
    # 将关键参数做成可选超参
    parser.add_argument('--K1', type=int, default=None, help='row-wise top-K for P (default depends on dataset/mode)')
    parser.add_argument('--K2', type=int, default=None, help='col-wise top-K for P (default depends on dataset/mode)')
    parser.add_argument('--beta', type=float, default=None, help='mixture weight beta (default depends on dataset/mode)')
    parser.add_argument('--alpha', type=float, default=None, help='value to inject into Q based on top-K mask (default 0.3)')
    parser.add_argument('--selection', type=str, default=None, choices=['origin','noS2D','ablation'], help='sparse matrix variant to load')
    args = parser.parse_args()

    res = run_evaluate(
        args.config_file,
        args.modes,
        K1=args.K1,
        K2=args.K2,
        beta=args.beta,
        alpha=args.alpha,
        selection=args.selection
    )
    if res is not None:
        F1_score, Precision, Recall, NDCG = res
        print("F1-score: {:5f} \t Precision: {:.5f}\t Recall: {:.5f}\tNDCG: {:.5f}".format(F1_score, Precision, Recall, NDCG))
    print('END')



