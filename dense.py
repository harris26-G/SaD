import torch


import numpy as np
import torch.utils.data as data

import configparser
import time
import argparse
from util import load_data, get_ii_constraint_mat, Sampling, test
from model import UltraGCN

def data_param_prepare(config_file):
    config = configparser.ConfigParser()
    config.read(config_file)

    params = {}
    params['embedding_dim'] = config.getint('Model', 'embedding_dim')
    params['ii_neighbor_num'] = config.getint('Model', 'ii_neighbor_num')
    params['model_save_path'] = config['Model']['model_save_path']
    params['max_epoch'] = config.getint('Model', 'max_epoch')
    params['enable_tensorboard'] = False  
    params['initial_weight'] = config.getfloat('Model', 'initial_weight')

    dataset = config['Training']['dataset']
    params['dataset'] = dataset
    train_file_path = config['Training']['train_file_path']
    params['gpu'] = config['Training']['gpu']
    device = torch.device('cuda:' + params['gpu'] if torch.cuda.is_available() else "cpu")
    params['device'] = device

    params['lr'] = config.getfloat('Training', 'learning_rate')
    params['batch_size'] = config.getint('Training', 'batch_size')
    params['early_stop_epoch'] = config.getint('Training', 'early_stop_epoch')
    params['w1'] = config.getfloat('Training', 'w1')
    params['w2'] = config.getfloat('Training', 'w2')
    params['w3'] = config.getfloat('Training', 'w3')
    params['w4'] = config.getfloat('Training', 'w4')
    params['negative_num'] = config.getint('Training', 'negative_num')
    params['negative_weight'] = config.getfloat('Training', 'negative_weight')
    params['gamma'] = config.getfloat('Training', 'gamma')
    params['lambda'] = config.getfloat('Training', 'lambda')
    params['sampling_sift_pos'] = config.getboolean('Training', 'sampling_sift_pos')

    params['test_batch_size'] = config.getint('Testing', 'test_batch_size')
    params['topk'] = config.getint('Testing', 'topk')
    test_file_path = config['Testing']['test_file_path']

    train_data, test_data, train_mat, user_num, item_num, constraint_mat = load_data(train_file_path, test_file_path)
    train_loader = data.DataLoader(train_data, batch_size=params['batch_size'], shuffle=True, num_workers=0)
    test_loader = data.DataLoader(list(range(user_num)), batch_size=params['test_batch_size'], shuffle=False, num_workers=0)

    params['user_num'] = user_num
    params['item_num'] = item_num

    mask = torch.zeros(user_num, item_num, device=device, dtype=torch.float32)
    interacted_items = [[] for _ in range(user_num)]
    for (u, i, _) in train_data:
        mask[u][i] = -np.inf
        interacted_items[u].append(i)

    test_ground_truth_list = [[] for _ in range(user_num)]
    for (u, i) in test_data:
        test_ground_truth_list[u].append(i)

    ii_neighbor_mat, ii_constraint_mat, item_mat = get_ii_constraint_mat(train_mat, params['ii_neighbor_num'])

    # 增强训练数据
    for user_id, item_indices in enumerate(item_mat):
        for item_index in item_indices:
            train_data.append([item_index.item(), user_id, 1])

    train_loader = data.DataLoader(train_data, batch_size=params['batch_size'], shuffle=False, num_workers=0)
    return params, constraint_mat, ii_constraint_mat, ii_neighbor_mat, train_loader, test_loader, mask, test_ground_truth_list, interacted_items






def train(model, optimizer, train_loader, test_loader, mask, test_ground_truth_list, interacted_items, params):
    device = params['device']
    best_epoch, best_recall, best_ndcg = 0, 0, 0
    early_stop_count = 0
    early_stop = False

    batches = len(train_loader.dataset) // params['batch_size']
    if len(train_loader.dataset) % params['batch_size'] != 0:
        batches += 1
    print('Total training batches = {}'.format(batches))

    for epoch in range(params['max_epoch']):
        model.train()
        start_time = time.time()

        for batch, xy in enumerate(train_loader):
            x = xy[:-1]
            users, pos_items, neg_items = Sampling(x, params['item_num'], params['negative_num'], interacted_items, params['sampling_sift_pos'])
            users = users.to(device)
            pos_items = pos_items.to(device)
            neg_items = neg_items.to(device)
            weight = xy[-1].to(device)

            model.zero_grad()
            loss = model(users, pos_items, neg_items, weight)
            loss.backward()
            optimizer.step()

        train_time = time.strftime("%H: %M: %S", time.gmtime(time.time() - start_time))

        need_test = True
        if epoch < 50 and epoch % 5 != 0:
            need_test = False

        if need_test:
            start_time = time.time()
            F1_score, Precision, Recall, NDCG = test(model, test_loader, test_ground_truth_list, mask, params['topk'], params['user_num'])
            test_time = time.strftime("%H: %M: %S", time.gmtime(time.time() - start_time))

            print('The time for epoch {} is: train time = {}, test time = {}'.format(epoch, train_time, test_time))
            print("Loss = {:.5f}, F1-score: {:5f} \t Precision: {:.5f}\t Recall: {:.5f}\tNDCG: {:.5f}".format(loss.item(), F1_score, Precision, Recall, NDCG))

            if Recall > best_recall:
                best_recall, best_ndcg, best_epoch = Recall, NDCG, epoch
                early_stop_count = 0
                torch.save(model.state_dict(), params['model_save_path'])
            else:
                early_stop_count += 1
                if early_stop_count == params['early_stop_epoch']:
                    early_stop = True

        if early_stop:
            print('##########################################')
            print('Early stop is triggered at {} epochs.'.format(epoch))
            print('Results:')
            print('best epoch = {}, best recall = {}, best ndcg = {}'.format(best_epoch, best_recall, best_ndcg))
            print('The best model is saved at {}'.format(params['model_save_path']))
            break

    print('Training end!')


def run_dense(config_file: str):
    params, constraint_mat, ii_constraint_mat, ii_neighbor_mat, train_loader, test_loader, mask, test_ground_truth_list, interacted_items = data_param_prepare(config_file)
    print('Configuration:')
    print(params)
    ultragcn = UltraGCN(params, constraint_mat, ii_constraint_mat, ii_neighbor_mat).to(params['device'])
    optimizer = torch.optim.Adam(ultragcn.parameters(), lr=params['lr'])
    train(ultragcn, optimizer, train_loader, test_loader, mask, test_ground_truth_list, interacted_items, params)
    return ultragcn, params





if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_file', type=str, help='config file path')
    args = parser.parse_args()

    print('###################### Dense ######################')
    print('Loading Configuration...')
    model, params = run_dense(args.config_file)
    print('END')
