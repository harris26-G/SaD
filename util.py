import torch
import numpy as np
import scipy.sparse as sp

# Dataset name mapping used across modules
DATASET_MAPPING = {
    "yelp2018": "yelp",
    "amazon": "amazonbooks",
    "ml-1m": "Movielens1M",
    "electronics": "amazonelectronics",
    "amazonmovies": "amazonmovies",
    "amazonbeauty": "amazonbeauty",
}

# Available sparse matrix selection variants
SELECTIONS = ['origin', 'noS2D', 'ablation']

# Default hyperparameters per dataset and mode (K1, K2, beta)
HYPERPARAMS = {
    "train": {
        "gowalla": (5, 10, 10),
        "yelp": (0, 25, 15),
        "amazoncds": (0, 20, 100),
        "amazonbooks": (0, 10, 100),
        "Movielens1M": (5, 25, 3),
        "amazonelectronics": (0, 15, 10),
        "amazonmovies": (0, 0, 100),
        "amazonbeauty": (0, 0, 50),
    },
    "test": {
        "gowalla": (0, 15, 10),
        "yelp": (0, 50, 15),
        "amazoncds": (0, 0, 100),
        "amazonbooks": (0, 0, 100),
        "Movielens1M": (0, 0, 2),
        "amazonelectronics": (0, 0, 10),
        "amazonmovies": (0, 0, 100),
        "amazonbeauty": (0, 0, 50),
    },
}


def map_dataset_name(dataset_name: str) -> str:
    return DATASET_MAPPING.get(dataset_name, dataset_name)


def get_default_k1_k2_beta(mode: str, mapped_dataset_name: str):
    mode_params = HYPERPARAMS.get(mode, HYPERPARAMS["test"])    # fallback to test if unknown
    return mode_params.get(mapped_dataset_name, (0, 0, 100))


def get_ii_constraint_mat(train_mat, num_neighbors, ii_diagonal_zero=False):
    print('Computing \\Omega for the item-item graph... ')
    data_name = 'movielens'
    read_path = "./sparse_" + data_name + "_origin_Sparse.npz"
    loaded_matrix = sp.load_npz(read_path)

    A = train_mat.T.dot(train_mat)  # I * I
    n_items = A.shape[0]
    n_users = train_mat.shape[0]

    num_neighbors2 = 5
    res_mat = torch.zeros((n_users, num_neighbors))
    res_sim_mat = torch.zeros((n_users, num_neighbors))
    res_mat2 = torch.zeros((n_items, num_neighbors2))
    res_sim_mat2 = torch.zeros((n_items, num_neighbors2))

    B = train_mat.dot(loaded_matrix)

    for user_id in range(B.shape[0]):
        user_row = B.getrow(user_id).toarray().ravel()
        top_k_indices = np.argsort(user_row)[-num_neighbors:]
        top_k_values = user_row[top_k_indices]
        res_mat[user_id] = torch.tensor(top_k_indices)
        res_sim_mat[user_id] = torch.tensor(top_k_values)

    B2 = B.tocsc()
    for item_id in range(B2.shape[1]):
        item_col = B2.getcol(item_id).toarray().ravel()
        top_k_indices = np.argsort(item_col)[-num_neighbors2:]
        top_k_values = item_col[top_k_indices]
        res_mat2[item_id] = torch.tensor(top_k_indices)
        res_sim_mat2[item_id] = torch.tensor(top_k_values)

    print('Computation \\Omega OK!')
    return res_mat.long(), res_sim_mat.float(), res_mat2.long()


def load_data(train_file, test_file):
    trainUser, trainItem = [], []
    testUser, testItem = [], []
    n_user, m_item = 0, 0

    with open(train_file, 'r') as f:
        for l in f.readlines():
            if len(l) > 0:
                l = l.strip('\n').split(' ')
                items = [int(i) for i in l[1:]]
                uid = int(l[0])
                trainUser.extend([uid] * len(items))
                trainItem.extend(items)
                m_item = max(m_item, max(items)) if items else m_item
                n_user = max(n_user, uid)

    with open(test_file) as f:
        for l in f.readlines():
            if len(l) > 0:
                l = l.strip('\n').split(' ')
                items = [int(i) for i in l[1:]] if len(l) > 1 else []
                uid = int(l[0])
                testUser.extend([uid] * len(items))
                testItem.extend(items)
                m_item = max(m_item, max(items)) if items else m_item
                n_user = max(n_user, uid)

    train_data, test_data = [], []
    n_user += 1
    m_item += 1

    for i in range(len(trainUser)):
        train_data.append([trainUser[i], trainItem[i], 1])
    for i in range(len(testUser)):
        test_data.append([testUser[i], testItem[i]])

    train_mat = sp.dok_matrix((n_user, m_item), dtype=np.float32)
    for x in train_data:
        train_mat[x[0], x[1]] = 1.0

    items_D = np.sum(train_mat, axis=0).reshape(-1) + 0
    users_D = np.sum(train_mat, axis=1).reshape(-1) + 0

    beta_uD = (1 / np.sqrt(users_D + 1)).reshape(-1, 1)
    beta_iD = (1 / np.sqrt(items_D + 1)).reshape(1, -1)

    constraint_mat = {"beta_uD": torch.from_numpy(beta_uD).reshape(-1),
                      "beta_iD": torch.from_numpy(beta_iD).reshape(-1)}
    return train_data, test_data, train_mat, n_user, m_item, constraint_mat


def Sampling(pos_train_data, item_num, neg_ratio, interacted_items, sampling_sift_pos):
    neg_candidates = np.arange(item_num)

    if sampling_sift_pos:
        neg_items = []
        for u in pos_train_data[0]:
            probs = np.ones(item_num)
            probs[interacted_items[u]] = 0
            probs /= np.sum(probs)
            u_neg_items = np.random.choice(neg_candidates, size=neg_ratio, p=probs, replace=True).reshape(1, -1)
            neg_items.append(u_neg_items)
        neg_items = np.concatenate(neg_items, axis=0)
    else:
        neg_items = np.random.choice(neg_candidates, (len(pos_train_data[0]), neg_ratio), replace=True)

    neg_items = torch.from_numpy(neg_items)
    return pos_train_data[0], pos_train_data[1], neg_items


def RecallPrecision_ATk(test_data, r, k):
    right_pred = r[:, :k].sum(1)
    precis_n = k
    recall_n = np.array([len(test_data[i]) for i in range(len(test_data))])
    recall_n = np.where(recall_n != 0, recall_n, 1)
    recall = np.sum(right_pred / recall_n)
    precis = np.sum(right_pred) / precis_n
    return {'recall': recall, 'precision': precis}


def NDCGatK_r(test_data, r, k):
    assert len(r) == len(test_data)
    pred_data = r[:, :k]
    test_matrix = np.zeros((len(pred_data), k))
    for i, items in enumerate(test_data):
        length = k if k <= len(items) else len(items)
        test_matrix[i, :length] = 1
    max_r = test_matrix
    idcg = np.sum(max_r * 1. / np.log2(np.arange(2, k + 2)), axis=1)
    dcg = pred_data * (1. / np.log2(np.arange(2, k + 2)))
    dcg = np.sum(dcg, axis=1)
    idcg[idcg == 0.] = 1.
    ndcg = dcg / idcg
    ndcg[np.isnan(ndcg)] = 0.
    return np.sum(ndcg)


def getLabel(test_data, pred_data):
    r = []
    for i in range(len(test_data)):
        groundTrue = test_data[i]
        predictTopK = pred_data[i]
        pred = list(map(lambda x: x in groundTrue, predictTopK))
        pred = np.array(pred).astype("float")
        r.append(pred)
    return np.array(r).astype('float')


def test_one_batch(X, k):
    sorted_items = X[0].numpy()
    groundTrue = X[1]
    r = getLabel(groundTrue, sorted_items)
    ret = RecallPrecision_ATk(groundTrue, r, k)
    return ret['precision'], ret['recall'], NDCGatK_r(groundTrue, r, k)


def test(model, test_loader, test_ground_truth_list, mask, topk, n_user):
    rating_list = []
    groundTrue_list = []

    with torch.no_grad():
        model.eval()
        for _, batch_users in enumerate(test_loader):
            if isinstance(model, torch.nn.Module):
                batch_users = batch_users.to(model.get_device())
                rating = model.test_foward(batch_users)
            else:
                users_np = batch_users.detach().cpu().numpy()
                rating_np = model.test_foward(users_np)
                rating = torch.from_numpy(rating_np).to(mask.device)
            rating = rating + mask[batch_users]
            _, rating_K = torch.topk(rating, k=topk)
            rating_list.append(rating_K.cpu())
            users_cpu = batch_users.detach().cpu().tolist()
            groundTrue_list.append([test_ground_truth_list[u] for u in users_cpu])

    X = zip(rating_list, groundTrue_list)
    Recall, Precision, NDCG = 0, 0, 0
    for _, x in enumerate(X):
        precision, recall, ndcg = test_one_batch(x, topk)
        Recall += recall
        Precision += precision
        NDCG += ndcg

    Precision /= n_user
    Recall /= n_user
    NDCG /= n_user
    F1_score = 2 * (Precision * Recall) / (Precision + Recall)
    return F1_score, Precision, Recall, NDCG 