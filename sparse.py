
import argparse

import pandas as pd

from model import SLIM



def run_slim(dataset: str, topk: int = None, l1: float = 1e-6, alpha: float = 1e-2, mode: str = 'origin'):
    print({'dataset': dataset, 'topk': topk, 'l1': l1, 'alpha': alpha, 'mode': mode})
    TRAIN_PATH = f'./data/{dataset}_m1/train.txt'

    train_set = {'user': [], 'item': [], 'rating': []}; user_num = 0; item_set = set()
    with open(TRAIN_PATH, 'r') as f:
        for line in f:
            parts = line.strip().split(' '); user = int(parts[0])
            for iid_str in parts[1:]:
                iid = int(iid_str); train_set['user'].append(user); train_set['item'].append(iid); train_set['rating'].append(1.0); item_set.add(iid)
            user_num += 1
    item_num = len(item_set)

    train_set = pd.DataFrame(train_set)
    slim_topk = 100 if topk is None else int(topk)
    model = SLIM(user_num, item_num, topk=slim_topk, l1_ratio=l1, alpha=alpha, mode=mode, dataset_name=dataset)
    print('model fitting...')
    model.fit(train_set)
    print('Finished')
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Simple Baseline')
    parser.add_argument('--dataset', type=str, default='Gowalla')
    parser.add_argument('--topk', type=int, default=None)
    parser.add_argument('--l1', type=float, default=1e-6)
    parser.add_argument('--alpha', type=float, default=1e-2)
    parser.add_argument('--mode', type=str, default='origin')
    args = parser.parse_args()

    run_slim(dataset=args.dataset, topk=args.topk, l1=args.l1, alpha=args.alpha, mode=args.mode)