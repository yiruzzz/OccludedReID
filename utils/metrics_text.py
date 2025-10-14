import json
import torch
import numpy as np
import os
from utils.reranking import re_ranking
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score

def euclidean_distance(qf, gf):
    m = qf.shape[0]
    n = gf.shape[0]
    dist_mat = torch.pow(qf, 2).sum(dim=1, keepdim=True).expand(m, n) + \
               torch.pow(gf, 2).sum(dim=1, keepdim=True).expand(n, m).t()
    dist_mat.addmm_(1, -2, qf, gf.t())
    return dist_mat.cpu().detach().numpy()

def cosine_similarity(qf, gf):
    epsilon = 0.00001
    dist_mat = qf.mm(gf.t())
    qf_norm = torch.norm(qf, p=2, dim=1, keepdim=True)  # mx1
    gf_norm = torch.norm(gf, p=2, dim=1, keepdim=True)  # nx1
    qg_normdot = qf_norm.mm(gf_norm.t())

    dist_mat = dist_mat.mul(1 / qg_normdot).cpu().numpy()
    dist_mat = np.clip(dist_mat, -1 + epsilon, 1 - epsilon)
    dist_mat = np.arccos(dist_mat)
    return dist_mat




class R1_mAP_eval():
    def __init__(self, num_query, max_rank=50, feat_norm=True, reranking=False):
        super(R1_mAP_eval, self).__init__()
        self.num_query = num_query
        self.max_rank = max_rank
        self.feat_norm = feat_norm
        self.reranking = reranking
        self.img_paths = None  # 存储所有图像路径

    def reset(self):
        self.feats = []
        self.pids = []
        self.camids = []

    def update(self, output):  # called once for each batch
        feat, pid, camid = output
        self.feats.append(feat.cpu())
        self.pids.extend(np.asarray(pid))
        self.camids.extend(np.asarray(camid))

    def path1(self, indices, matches):
        # 存储各个query自己的和对应的前150个gallery路径
        paths_dict = {}
        qf_paths = self.img_paths[:self.num_query]
        gf_paths = self.img_paths[self.num_query:]
        for q_idx in range(self.num_query):
            order = indices[q_idx]
            paths_dict[qf_paths[q_idx]] = [gf_paths[i] for i in order[:10]]
            
            # 判断是否所有的true match都在前1000中
            q_match = matches[q_idx]
            all_matchs = sum(q_match)
            matchs_100 = sum(q_match[:1000])
            # if matchs_100 != all_matchs:
            #     print(f'Warning: Not all the true matches of query {q_idx} are found in top 1000, {matchs_100}/{all_matchs}, qf_path: {qf_paths[q_idx]}')
            # else:
                # print(f'All the true matches of query {q_idx} are found in top 1000')

        # 保存到json文件
        # save_path = os.path.join('./result_paths', 'result_paths_text1.json')
        # os.makedirs(os.path.dirname(save_path), exist_ok=True)
        # with open(save_path, 'w') as f:
        #     json.dump(paths_dict, f)
        # print(f'Saved result paths to {save_path}')

    def path2(self, indices, matches):
        # 存储各个query自己的和对应的前150个gallery路径
        paths_dict = {}
        qf_paths = self.img_paths[:self.num_query]
        gf_paths_base = self.img_paths[self.num_query:]
        # 每个query的gf_paths都不一样
        # gf_paths = []
        # for i in range(self.num_query):
        #     order = indices[i]
        #     gf_paths.append([gf_paths_base[j] for j in order])
        for q_idx in range(self.num_query):
            order = indices[q_idx]
            paths_dict[qf_paths[q_idx]] = [gf_paths_base[j] for j in order[:10]]
            
            # 判断是否所有的true match都在前1000中
            q_match = matches[q_idx]
            all_matchs = sum(q_match)
            matchs_100 = sum(q_match[:1000])
            # if matchs_100 != all_matchs:
            #     print(f'Warning: Not all the true matches of query {q_idx} are found in top 1000, {matchs_100}/{all_matchs}, qf_path: {qf_paths[q_idx]}')
            # else:
                # print(f'All the true matches of query {q_idx} are found in top 1000')

        # 保存到json文件
        save_path = os.path.join('./result_paths', 'result_paths_text2.json')
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(paths_dict, f)
        print(f'Saved result paths to {save_path}')

    def compute(self, query_text_features, img_paths = None):  # called after each epoch
        feats = torch.cat(self.feats, dim=0)
        # feats = feats[:, 768:]
        if self.feat_norm:
            print("The test feature is normalized")
            feats = torch.nn.functional.normalize(feats, dim=1, p=2)  # along channel
        # query
        qf = feats[:self.num_query]
        q_pids = np.asarray(self.pids[:self.num_query])
        q_camids = np.asarray(self.camids[:self.num_query])
        # 根据 q_pids 从 text_features 中选择对应的文本特征
        # query_text_features = []
        # neg_query_text_features = []
        # for pid in q_pids:
            # 假设 pid 与类别索引一一对应，因此可以通过 pid 获取对应类别的文本特征
            # query_text_features.append(text_feature_proj_dict[pid])  # 获取对应的文本特征
            # neg_query_text_features.append(gallery_text_feature_proj_dict[pid])  # 获取对应的文本特征
        # 将文本特征堆叠成一个 tensor (num_query, D_text)
        # query_text_features = torch.stack(query_text_features).squeeze(1)  # (num_query, D_text)
        # neg_query_text_features = torch.stack(neg_query_text_features).squeeze(1)  # (num_query, D_text)
        if self.feat_norm:
            print("The test query_text_features is normalized")
            query_text_features = torch.nn.functional.normalize(query_text_features, dim=1, p=2)
            # neg_query_text_features = torch.nn.functional.normalize(neg_query_text_features, dim=1, p=2)
        query_text_features = query_text_features.cpu() 
        # neg_query_text_features = neg_query_text_features.cpu()
        # add = query_text_features + neg_query_text_features
        # query_text_features = qf[:, 768:]
        # 计算query的文本和图像特征相似度的平均值
        match_func(qf[:, 768:], query_text_features)


        # 将图像特征与文本特征拼接
        qf_text = torch.cat([qf, query_text_features], dim=1)  # 拼接图像和文本特征 (num_query, D_img + D_text)
        # qf_text2 = torch.cat([qf, neg_query_text_features], dim=1)  # 拼接图像和文本特征 (num_query, D_img + D_text)
        # qf_text3 = torch.cat([qf_text, query_text_features], dim=1)  # 拼接图像和文本特征 (num_query, D_img + D_text)
        # qf_text4 = torch.cat([qf, add], dim=1)  # 拼接图像和文本特征 (num_query, D_img + D_text)

        # gallery
        gf = feats[self.num_query:]
        gf_proj = gf[:, 768:]
        gf_text = torch.cat([gf, gf_proj], dim=1)
        gf_text3 = torch.cat([gf_text, gf_proj], dim=1)  # 拼接图像和图像特征 (num_gallery, D_img + D_text)
        # gf_text = torch.cat([gf, gallery_text_features], dim=1)  # 拼接图像和图像特征 (num_gallery, D_img + D_text)
        g_pids = np.asarray(self.pids[self.num_query:])
        
        g_camids = np.asarray(self.camids[self.num_query:])
        if self.reranking:
            print('=> Enter reranking')
            # distmat = re_ranking(qf, gf, k1=20, k2=6, lambda_value=0.3)
            distmat = re_ranking(qf, gf, k1=50, k2=15, lambda_value=0.3)

        else:
            print('=> Computing DistMat with euclidean_distance')
            distmat = euclidean_distance(qf, gf)
            # distmat = euclidean_distance(query_text_features, gf_proj)
            # distmat1 = euclidean_distance(qf, gallery_text_features)
            # distmat = euclidean_distance(qf_text, gf_text)
            # distmat2 = euclidean_distance(qf, gf)
            distmat2 = euclidean_distance(qf_text, gf_text)
            # distmat2 = euclidean_distance(query_text_features, gf_proj)
            # distmat = distmat1 + distmat2 + distmat
        #  一级匹配结果
        cmc, mAP, indices, matches = eval_func(distmat, q_pids, g_pids, q_camids, g_camids)
        if img_paths is not None:
            self.img_paths = img_paths
            self.path1(indices, matches)
        print("一级匹配结果：")
        print("Validation Results ")
        print("mAP: {:.1%}".format(mAP))
        for r in [1, 5, 10]:
            print("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
        # 二级匹配
        # print(indices.shape)
        indices = indices[:, :1000]
        # 首先根据一级匹配的索引，得到二级匹配的图库图像索引
        # 通过 indices 数组获取对应的查询文本特征距离
        distmat2_selected = distmat2[np.arange(distmat2.shape[0])[:, None], indices]
        # 通过 indices 数组获取对应的图库图像标签和相机ID
        # g_pids_selected = g_pids[indices]
        # g_camids_selected = g_camids[indices]
        # 计算二级匹配的cmc和mAP
        cmc, mAP, indices, matches = eval_func2(indices, distmat2_selected, q_pids, g_pids, q_camids, g_camids)
        self.path1(indices, matches)
        return cmc, mAP, distmat, self.pids, self.camids, qf, gf


def match_func(img_feats, txt_feats):
    N = img_feats.shape[0]

    # ==============================
    # 🧮 Step 2. 相似度计算
    # ==============================
    # 相似度矩阵：图像 x 文本
    sim_matrix = img_feats @ txt_feats.T   # shape: [N, N]

    # 对角线是正样本
    pos_sims = sim_matrix.diag().cpu().numpy()

    # 负样本,使用非对角线均值
    neg_idx = torch.arange(N).unsqueeze(1).expand(N, N) != torch.arange(N).unsqueeze(0).expand(N, N)
    neg_sims = sim_matrix[neg_idx].view(N, -1).mean(dim=1)
    # rand_idx = torch.randint(0, N, (N,))
    # neg_sims = sim_matrix[torch.arange(N), neg_idx].cpu().numpy()

    # ==============================
    # 📊 Step 3. 分布与指标
    # ==============================
    print(f"正样本平均相似度: {pos_sims.mean():.4f}")
    print(f"负样本平均相似度: {neg_sims.mean():.4f}")
    print(f"相似度差距: {(pos_sims.mean() - neg_sims.mean()):.4f}")

    labels = np.concatenate([np.ones_like(pos_sims), np.zeros_like(neg_sims)])
    scores = np.concatenate([pos_sims, neg_sims])
    auc = roc_auc_score(labels, scores)
    print(f"AUC: {auc:.4f}")

    # 可视化分布
    plt.figure(figsize=(8,5))
    sns.kdeplot(pos_sims, label='Positive (matched)', shade=True)
    sns.kdeplot(neg_sims, label='Negative (mismatched)', shade=True)
    plt.xlabel("Cosine Similarity")
    plt.ylabel("Density")
    plt.title("Distribution of Image-Text Similarities")
    plt.legend()
    plt.show()
    # save
    plt.savefig("similarity_distribution.png")

    # ==============================
    # 🔥 Step 4. 相似度矩阵热力图
    # ==============================
    plt.figure(figsize=(6,5))
    sns.heatmap(sim_matrix.cpu().numpy(), cmap="coolwarm", cbar=True)
    plt.title("Image-Text Similarity Matrix (CLIP space)")
    plt.xlabel("Text Index")
    plt.ylabel("Image Index")
    plt.show()
    plt.savefig("similarity_matrix.png")

    # ==============================
    # 📈 Step 5. Recall@K 指标
    # ==============================
    def recall_at_k(sim_matrix, k=1, direction='image_to_text'):
        """
        direction:
            - 'image_to_text': 每张图找最相似的文本
            - 'text_to_image': 每段文本找最相似的图
        """
        if direction == 'text_to_image':
            sim_matrix = sim_matrix.T

        topk = sim_matrix.topk(k, dim=1).indices
        correct = torch.arange(sim_matrix.size(0)).unsqueeze(1)
        recall = (topk == correct).any(dim=1).float().mean().item()
        return recall

    for k in [1, 5, 10]:
        r_img2txt = recall_at_k(sim_matrix, k, 'image_to_text')
        r_txt2img = recall_at_k(sim_matrix, k, 'text_to_image')
        print(f"Recall@{k} (Image→Text): {r_img2txt*100:.2f}% | (Text→Image): {r_txt2img*100:.2f}%")


def eval_func(distmat, q_pids, g_pids, q_camids, g_camids, max_rank=50):
    """Evaluation with market1501 metric
        Key: for each query identity, its gallery images from the same camera view are discarded.
        """
    num_q, num_g = distmat.shape
    # distmat g
    #    q    1 3 2 4
    #         4 1 2 3
    if num_g < max_rank:
        max_rank = num_g
        print("Note: number of gallery samples is quite small, got {}".format(num_g))
    # 表示查询图像和图库图像按距离从小到大排列的顺序。
    indices = np.argsort(distmat, axis=1)
    #  0 2 1 3
    #  1 2 3 0
    # g_pids[indices]：通过对 indices 数组索引 g_pids 数组，得到按距离排序后的图库图像的身份标签（pid）。
    # q_pids[:, np.newaxis]：将查询图像的身份标签扩展为二维数组，以便与图库图像的身份标签进行比较。
    # (g_pids[indices] == q_pids[:, np.newaxis])，会生成一个布尔值矩阵。
    # .astype(np.int32)：将布尔值矩阵转换为整数类型（0 或 1）。
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)
    # compute cmc curve for each query
    # 初始化一个空的列表all_cmc，存储每个查询图像的cmc曲线，即不同排名位置的匹配数量。
    # 初始化一个空的列表all_AP，存储每个查询图像的平均精度AP。
    all_cmc = []
    all_AP = []
    new_matches = []
    # 有效的查询，即在图库中有匹配的图像
    num_valid_q = 0.  # number of valid query
    # 遍历所有查询图像,q_idx是当前查询的索引
    for q_idx in range(num_q):
        # get query pid and camid
        q_pid = q_pids[q_idx]
        q_camid = q_camids[q_idx]
        
        # remove gallery samples that have the same pid and camid with query
        # order是从排序后的indices数组中提取出的当前查询图像的所有图库图像的排序索引，选择了q_idx对应的一行。
        order = indices[q_idx]  # select one row
        # 计算哪些图库图像应该被移除
        # 如果图库图像的身份和相机ID都与查询相同，就True
        # g_pids是一个一维数组，存的是所有候选图像的pid
        # 对于每一个query，order是这个query对应的所有gallery的排序索引
        # 对比排序后的所有候选，是否与当前query的pid和camid相同
        remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)
        # keep是remove的逻辑反，即不需要移除的图库图像
        keep = np.invert(remove)

        # compute cmc curve
        # binary vector, positions with value 1 are correct matches
        # matches[q_idx] 获取当前查询图像与所有图库图像的匹配情况
        # 然后通过 keep 数组对这个布尔数组进行过滤，保留那些没有被移除的匹配结果。1 表示匹配，0 表示不匹配
        orig_cmc = matches[q_idx][keep]
        new_matches.append(matches[q_idx][keep])
        # 如果 orig_cmc 中没有任何 1（即没有匹配的图库图像），这意味着当前查询图像的身份在图库中完全没有对应的图像，因此跳过这个查询。
        if not np.any(orig_cmc):
            # this condition is true when query identity does not appear in gallery
            continue
        # 累积匹配数，即计算不同排名位置的匹配数量
        cmc = orig_cmc.cumsum()
        # 由于累积和的计算会出现大于 1 的值，因此需要将所有大于 1 的值设置为 1，确保每个位置上的值只能是 0 或 1。这代表了是否在该排名位置之前的图像中至少有一次匹配。
        cmc[cmc > 1] = 1
        # 将当前查询图像的cmc曲线添加到all_cmc列表中
        all_cmc.append(cmc[:max_rank])
        # 记录有效查询的数量
        num_valid_q += 1.

        # compute average precision
        # reference: https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)#Average_precision
        # 匹配的图库图像数量
        num_rel = orig_cmc.sum()
    #     # 计算累积匹配数
    #     tmp_cmc = orig_cmc.cumsum()
    #     #tmp_cmc = [x / (i + 1.) for i, x in enumerate(tmp_cmc)]
    #     # 生成一个包含排名位置的数组 y，从 1 到所有图库图像的数量。
    #     y = np.arange(1, tmp_cmc.shape[0] + 1) * 1.0
    #     # 将累积和 tmp_cmc 除以排名位置 y，得到每个位置的精度。
    #     tmp_cmc = tmp_cmc / y
    #     # 只有当 orig_cmc 为 1 时，才保留对应位置的精度值，否则该位置的精度为 0。
    #     tmp_cmc = np.asarray(tmp_cmc) * orig_cmc
    #     # 计算该查询图像的平均精度（AP），即所有相关样本精度的平均值。
    #     AP = tmp_cmc.sum() / num_rel
    #     all_AP.append(AP)
    # # 确保至少有一个查询图像的身份在图库中找到了匹配。
    # assert num_valid_q > 0, "Error: all query identities do not appear in gallery"

    # # 将 all_cmc 列表转换为一个 NumPy 数组，并转换为 float32 类型。(num_valid_q, max_rank)
    # all_cmc = np.asarray(all_cmc).astype(np.float32)
    # # 对 all_cmc 中所有查询的 CMC 曲线进行求平均，得到每个排名位置的平均匹配情况。(max_rank)
    # all_cmc = all_cmc.sum(0) / num_valid_q
    # # 计算所有查询图像的平均精度（mAP）。
    # mAP = np.mean(all_AP)

    # return all_cmc, mAP
        if num_rel > 0:
            tmp_cmc = orig_cmc.cumsum()
            y = np.arange(1, tmp_cmc.shape[0] + 1) * 1.0
            tmp_cmc = tmp_cmc / y
            tmp_cmc = np.asarray(tmp_cmc) * orig_cmc
            AP = tmp_cmc.sum() / num_rel
        else:
            AP = 0.0  # 如果没有相关匹配样本，则将 AP 设置为 0
        all_AP.append(AP)
        

    # assert num_valid_q > 0, "Error: all query identities do not appear in gallery"

    if num_valid_q > 0:
        all_cmc = np.asarray(all_cmc).astype(np.float32)
        all_cmc = all_cmc.sum(0) / num_valid_q
        mAP = np.mean(all_AP)
    else:
        all_cmc = np.zeros(max_rank, dtype=np.float32)  # 如果没有有效查询，all_cmc 为全零数组
        mAP = np.mean(all_AP)

    

    return all_cmc, mAP, indices, new_matches

def eval_func2(indices_ori, distmat, q_pids, g_pids, q_camids, g_camids, max_rank=20):
    """Evaluation with market1501 metric
        Key: for each query identity, its gallery images from the same camera view are discarded.
        """
    num_q, num_g = distmat.shape
    # distmat g
    #    q    1 3 2 4
    #         4 1 2 3
    # if num_g < max_rank:
    #     max_rank = num_g
    #     print("Note: number of gallery samples is quite small, got {}".format(num_g))
    # 表示查询图像和图库图像按距离从小到大排列的顺序。
    # 排序的同时保留原始索引,得到排序后的原始索引
    


    mid_indices = np.argsort(distmat, axis=1)
    indices = indices_ori[np.arange(indices_ori.shape[0])[:, None], mid_indices]
    
    # g_pids = g_pids[np.arange(g_pids.shape[0])[:, None], mid_indices]
    # g_camids = g_camids[np.arange(g_camids.shape[0])[:, None], mid_indices]
    #  0 2 1 3
    #  1 2 3 0
    # g_pids：按距离排序后的图库图像的身份标签（pid），二维。
    # q_pids[:, np.newaxis]：将查询图像的身份标签扩展为二维数组，以便与图库图像的身份标签进行比较。
    # (g_pids[indices] == q_pids[:, np.newaxis])，会生成一个布尔值矩阵。
    # .astype(np.int32)：将布尔值矩阵转换为整数类型（0 或 1）。
    
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)
    # matches = (g_pids == q_pids[:, np.newaxis]).astype(np.int32)
    # compute cmc curve for each query
    # 初始化一个空的列表all_cmc，存储每个查询图像的cmc曲线，即不同排名位置的匹配数量。
    # 初始化一个空的列表all_AP，存储每个查询图像的平均精度AP。
    all_cmc = []
    all_AP = []
    new_matches = []
    # 有效的查询，即在图库中有匹配的图像
    num_valid_q = 0.  # number of valid query
    # 遍历所有查询图像,q_idx是当前查询的索引
    for q_idx in range(num_q):
        # get query pid and camid
        q_pid = q_pids[q_idx]
        q_camid = q_camids[q_idx]
        
        # remove gallery samples that have the same pid and camid with query
        # order是从排序后的indices数组中提取出的当前查询图像的所有图库图像的排序索引，选择了q_idx对应的一行。
        order = indices[q_idx]  # select one row
        # 计算哪些图库图像应该被移除
        # 如果图库图像的身份和相机ID都与查询相同，就True
        remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)
        # remove = (g_pids[q_idx][order] == q_pid) & (g_camids[q_idx][order] == q_camid)
        # keep是remove的逻辑反，即不需要移除的图库图像
        keep = np.invert(remove)

        # compute cmc curve
        # binary vector, positions with value 1 are correct matches
        # matches[q_idx] 获取当前查询图像与所有图库图像的匹配情况
        # 然后通过 keep 数组对这个布尔数组进行过滤，保留那些没有被移除的匹配结果。1 表示匹配，0 表示不匹配
        orig_cmc = matches[q_idx][keep]
        new_matches.append(matches[q_idx][keep])
        # 如果 orig_cmc 中没有任何 1（即没有匹配的图库图像），这意味着当前查询图像的身份在图库中完全没有对应的图像，因此跳过这个查询。
        if not np.any(orig_cmc):
            # this condition is true when query identity does not appear in gallery
            continue
        # 累积匹配数，即计算不同排名位置的匹配数量
        cmc = orig_cmc.cumsum()
        # 由于累积和的计算会出现大于 1 的值，因此需要将所有大于 1 的值设置为 1，确保每个位置上的值只能是 0 或 1。这代表了是否在该排名位置之前的图像中至少有一次匹配。
        cmc[cmc > 1] = 1
        # 将当前查询图像的cmc曲线添加到all_cmc列表中
        all_cmc.append(cmc[:max_rank])
        # 记录有效查询的数量
        num_valid_q += 1.

        # compute average precision
        # reference: https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)#Average_precision
        # 匹配的图库图像数量
        num_rel = orig_cmc.sum()
    #     # 计算累积匹配数
    #     tmp_cmc = orig_cmc.cumsum()
    #     #tmp_cmc = [x / (i + 1.) for i, x in enumerate(tmp_cmc)]
    #     # 生成一个包含排名位置的数组 y，从 1 到所有图库图像的数量。
    #     y = np.arange(1, tmp_cmc.shape[0] + 1) * 1.0
    #     # 将累积和 tmp_cmc 除以排名位置 y，得到每个位置的精度。
    #     tmp_cmc = tmp_cmc / y
    #     # 只有当 orig_cmc 为 1 时，才保留对应位置的精度值，否则该位置的精度为 0。
    #     tmp_cmc = np.asarray(tmp_cmc) * orig_cmc
    #     # 计算该查询图像的平均精度（AP），即所有相关样本精度的平均值。
    #     AP = tmp_cmc.sum() / num_rel
    #     all_AP.append(AP)
    # # 确保至少有一个查询图像的身份在图库中找到了匹配。
    # assert num_valid_q > 0, "Error: all query identities do not appear in gallery"

    # # 将 all_cmc 列表转换为一个 NumPy 数组，并转换为 float32 类型。(num_valid_q, max_rank)
    # all_cmc = np.asarray(all_cmc).astype(np.float32)
    # # 对 all_cmc 中所有查询的 CMC 曲线进行求平均，得到每个排名位置的平均匹配情况。(max_rank)
    # all_cmc = all_cmc.sum(0) / num_valid_q
    # # 计算所有查询图像的平均精度（mAP）。
    # mAP = np.mean(all_AP)

    # return all_cmc, mAP
        if num_rel > 0:
            tmp_cmc = orig_cmc.cumsum()
            y = np.arange(1, tmp_cmc.shape[0] + 1) * 1.0
            tmp_cmc = tmp_cmc / y
            tmp_cmc = np.asarray(tmp_cmc) * orig_cmc
            AP = tmp_cmc.sum() / num_rel
        else:
            AP = 0.0  # 如果没有相关匹配样本，则将 AP 设置为 0
        all_AP.append(AP)
        

    # assert num_valid_q > 0, "Error: all query identities do not appear in gallery"

    if num_valid_q > 0:
        for i, arr in enumerate(all_cmc):
            if np.shape(arr) != (max_rank,):
                print(f"Array {i} shape: {np.shape(arr)}")
        all_cmc = np.asarray(all_cmc).astype(np.float32)
        
        all_cmc = all_cmc.sum(0) / num_valid_q
        mAP = np.mean(all_AP)
    else:
        all_cmc = np.zeros(max_rank, dtype=np.float32)  # 如果没有有效查询，all_cmc 为全零数组
        mAP = np.mean(all_AP)

    

    return all_cmc, mAP, indices, new_matches
