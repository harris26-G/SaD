import os
import argparse


def main():
    parser = argparse.ArgumentParser(description="End-to-end pipeline runner (integrated)")
    parser.add_argument('--dataset', type=str, default='Movielens1M', help='dataset name for slimtest step')
    parser.add_argument('--config_file', type=str, default='./config/sad_movielens1m_m1.ini', help='path for dense/evaluate config')
    parser.add_argument('--alpha', type=float, default=0.01, help='alpha for slimtest step')
    parser.add_argument('--l1', type=float, default=0.0001, help='l1 for slimtest step')

    # Optional overrides for evaluate (test stage)
    parser.add_argument('--eval_selection', type=str, default=None, choices=['origin','noS2D','ablation'], help='selection for evaluate test stage')
    parser.add_argument('--eval_K1', type=int, default=None)
    parser.add_argument('--eval_K2', type=int, default=None)
    parser.add_argument('--eval_beta', type=float, default=None)
    parser.add_argument('--eval_alpha', type=float, default=None)

    args = parser.parse_args()

    # Integrated mode: call python functions directly from util
    from sparse import run_slim
    from dense import run_dense
    from evaluate import run_evaluate

    # 1) initial sparse: origin
    run_slim(dataset=args.dataset, topk=None, l1=args.l1, alpha=args.alpha, mode='origin')
    # 2) initial dense
    run_dense(args.config_file)
    # 3) evaluate train
    run_evaluate(args.config_file, modes='train')
    # 4) obtain ablation sparse
    run_slim(dataset=args.dataset, topk=None, l1=args.l1, alpha=args.alpha, mode='ablation')
    # 5) evaluate test
    res = run_evaluate(
        args.config_file,
        modes='test',
        K1=args.eval_K1,
        K2=args.eval_K2,
        beta=args.eval_beta,
        alpha=args.eval_alpha,
        selection=args.eval_selection,
    )
    if res is not None:
        F1_score, Precision, Recall, NDCG = res
        print("F1-score: {:5f} \t Precision: {:.5f}\t Recall: {:.5f}\tNDCG: {:.5f}".format(F1_score, Precision, Recall, NDCG))

    print('[DONE] All steps finished successfully (integrated).')


if __name__ == '__main__':
    main() 