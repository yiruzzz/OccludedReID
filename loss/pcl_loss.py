# import collections #用于使用一些特殊的数据结构
# from abc import ABC # 用于定义抽象基类

# import numpy as np # 用于数值计算
# import torch # 用于深度学习相关的操作
# import torch.nn.functional as F # 用于神经网络的函数操作
# from torch import autograd, nn # 用于自动求导和神经网络构建
# from torch.cuda import amp # 用于自动混合精度训练
# from scipy.stats import wasserstein_distance


# class CM(autograd.Function):

#     @staticmethod
#     @amp.custom_fwd
#     # inputs是模型计算得到的一个batch的图像特征，targets是特征对应的ID标签，features是每个ID的质心
#     def forward(ctx, inputs, targets, features, momentum):
#         ctx.features = features # 保存质心到上下文
#         ctx.momentum = momentum # 保存动量到上下文
#         ctx.save_for_backward(inputs, targets) # 保存输入特征和标签，在反向传播时根据标签对输入特征的权重进行动量更新
#         outputs = inputs.mm(ctx.features.t()) # 计算输入与所有类别质心的相似度，输出的形状时（batch_size, num_classes），即每个输入和各个类别之间的相似度得分

#         return outputs

#     @staticmethod
#     @amp.custom_bwd
#     def backward(ctx, grad_outputs):
#         inputs, targets = ctx.saved_tensors
#         grad_inputs = None
#         # 如果需要，计算输入的梯度
#         if ctx.needs_input_grad[0]:
#             grad_inputs = grad_outputs.mm(ctx.features)

#         # 对每个输入样本和对应的目标进行动量更新，根据目标索引更新特征
#         for x, y in zip(inputs, targets):
#             ctx.features[y] = ctx.momentum * ctx.features[y] + (1. - ctx.momentum) * x # 进行动量更新
#             ctx.features[y] /= ctx.features[y].norm() #对更新后的特征进行归一化

#         return grad_inputs, None, None, None




# class CM_Hard(autograd.Function):

#     @staticmethod
#     @amp.custom_fwd
#     def forward(ctx, inputs, targets, features, momentum):
#         ctx.features = features
#         ctx.momentum = momentum
#         ctx.save_for_backward(inputs, targets) # 保存输入和目标用于反向传播
#         outputs = inputs.mm(ctx.features.t()) # 计算输入与质心的矩阵相似性

#         return outputs

#     @staticmethod
#     @amp.custom_bwd
#     def backward(ctx, grad_outputs):
#         inputs, targets = ctx.saved_tensors
#         grad_inputs = None
#         if ctx.needs_input_grad[0]:
#             grad_inputs = grad_outputs.mm(ctx.features)

#         # # 对于该类别的每个特征，计算其与该类别的中心特征之间的沃瑟斯坦距离
#             # for feature in features:
#             #     # 将 feature 和 ctx.features[index] 视为一维分布，进行归一化
#             #     feature_normalized = feature.cpu().numpy() / feature.sum().item()
#             #     center_feature_normalized = ctx.features[index].cpu().numpy() / ctx.features[index].sum().item()
                
#             #     # 计算沃瑟斯坦距离
#             #     distance = wasserstein_distance(feature_normalized, center_feature_normalized)
#             #     distances.append(distance)

#         # 构建batch中每个类别的中心集合
#         batch_centers = collections.defaultdict(list)
#         # 保存每个类别的输入样本特征
#         for instance_feature, index in zip(inputs, targets.tolist()):
#             batch_centers[index].append(instance_feature)

#         for index, features in batch_centers.items():
#             distances = []
            
#             # 对于该类别的每个特征，计算其与该类别的中心特征之间的距离
#             for feature in features:
#                 distance = feature.unsqueeze(0).mm(ctx.features[index].unsqueeze(0).t())[0][0]
#                 distances.append(distance.cpu().numpy())

#             # 在动量更新时，通过计算距离找到最近距离对应的特征进行更新
#             nearst = np.argmin(np.array(distances))
#             ctx.features[index] = ctx.features[index] * ctx.momentum + (1 - ctx.momentum) * features[nearst]
#             ctx.features[index] /= ctx.features[index].norm()

#         return grad_inputs, None, None, None
    


# class CM_Fusion(autograd.Function):
#     @staticmethod
#     @amp.custom_fwd
#     def forward(ctx, inputs, targets, features, momentum, k):
#         ctx.features = features
#         ctx.momentum = momentum
#         ctx.k = k
#         ctx.save_for_backward(inputs, targets)
#         outputs = inputs.mm(ctx.features.t())
#         return outputs

#     @staticmethod
#     @amp.custom_bwd
#     def backward(ctx, grad_outputs):
#         inputs, targets = ctx.saved_tensors
#         grad_inputs = None
#         if ctx.needs_input_grad[0]:
#             grad_inputs = grad_outputs.mm(ctx.features)

#         # Collect features by class
#         batch_centers = collections.defaultdict(list)
#         for instance_feature, index in zip(inputs, targets.tolist()):
#             batch_centers[index].append(instance_feature)

#         for index, features in batch_centers.items():
#             if len(features) > 0:
#                 # Calculate distances to the cluster center
#                 distances = torch.stack([
#                     feature.unsqueeze(0).mm(ctx.features[index].unsqueeze(0).t())[0][0]
#                     for feature in features
#                 ]) # [8]


#                 # 选择前k个最相似的特征
#                 topk_indices = torch.topk(distances, ctx.k, largest=True, sorted=False).indices # [5]
#                 selected_features = [features[i] for i in topk_indices] 
#                 selected_features = torch.stack(selected_features) # [k, feature_dim]

#                 # # 计算每个特征的权重
#                 # weights = F.softmax(distances[topk_indices], dim=0)  # [k]

#                 # # 调整 weights 形状为 [k, 1]
#                 # weights = weights.unsqueeze(-1)  # [k, 1]


#                 # # Weighted sum of selected features
#                 # weighted_features = (weights * selected_features).sum(dim=0)  # Shape: [feature_dim]
                
#                 weighted_features = selected_features.sum(dim=0)

#                 # Update cluster center with momentum
#                 ctx.features[index] = ctx.features[index] * ctx.momentum + (1 - ctx.momentum) * weighted_features
#                 ctx.features[index] /= ctx.features[index].norm()

#         return grad_inputs, None, None, None, None


# def cm(inputs, indexes, features, momentum=0.5):
#     return CM.apply(inputs, indexes, features, torch.Tensor([momentum]).to(inputs.device))

# def cm_hard(inputs, indexes, features, momentum=0.5):
#     return CM_Hard.apply(inputs, indexes, features, torch.Tensor([momentum]).to(inputs.device))

# def cm_fusion(inputs, targets, features, momentum=0.5, k=5):
#     return CM_Fusion.apply(inputs, targets, features, torch.tensor(momentum).to(inputs.device), k)



import collections
from abc import ABC

import numpy as np
import torch
import torch.nn.functional as F
from torch import autograd, nn
from torch.cuda import amp


class CM(autograd.Function):

    @staticmethod
    @amp.custom_fwd
    def forward(ctx, inputs, targets, features, momentum):
        ctx.features = features
        ctx.momentum = momentum
        ctx.save_for_backward(inputs, targets)
        outputs = inputs.mm(ctx.features.t())

        return outputs

    @staticmethod
    @amp.custom_bwd
    def backward(ctx, grad_outputs):
        inputs, targets = ctx.saved_tensors
        grad_inputs = None
        if ctx.needs_input_grad[0]:
            grad_inputs = grad_outputs.mm(ctx.features)

        # momentum update
        for x, y in zip(inputs, targets):
            ctx.features[y] = ctx.momentum * ctx.features[y] + (1. - ctx.momentum) * x
            ctx.features[y] /= ctx.features[y].norm()

        return grad_inputs, None, None, None




class CM_Hard(autograd.Function):

    @staticmethod
    @amp.custom_fwd
    def forward(ctx, inputs, targets, features, momentum):
        ctx.features = features
        ctx.momentum = momentum
        ctx.save_for_backward(inputs, targets)
        outputs = inputs.mm(ctx.features.t())

        return outputs

    @staticmethod
    @amp.custom_bwd
    def backward(ctx, grad_outputs):
        inputs, targets = ctx.saved_tensors
        grad_inputs = None
        if ctx.needs_input_grad[0]:
            grad_inputs = grad_outputs.mm(ctx.features)

        batch_centers = collections.defaultdict(list)
        for instance_feature, index in zip(inputs, targets.tolist()):
            batch_centers[index].append(instance_feature)

        for index, features in batch_centers.items():
            distances = []
            for feature in features:
                distance = feature.unsqueeze(0).mm(ctx.features[index].unsqueeze(0).t())[0][0]
                distances.append(distance.cpu().numpy())

            median = np.argmin(np.array(distances))
            ctx.features[index] = ctx.features[index] * ctx.momentum + (1 - ctx.momentum) * features[median]
            ctx.features[index] /= ctx.features[index].norm()

        return grad_inputs, None, None, None

def cm(inputs, indexes, features, momentum=0.5):
    return CM.apply(inputs, indexes, features, torch.Tensor([momentum]).to(inputs.device))

def cm_hard(inputs, indexes, features, momentum=0.5):
    return CM_Hard.apply(inputs, indexes, features, torch.Tensor([momentum]).to(inputs.device))


class ClusterMemoryAMP(nn.Module, ABC):
    def __init__(self, temp=0.05, momentum=0.2, use_hard=False):
        super(ClusterMemoryAMP, self).__init__()
        self.momentum = momentum
        self.temp = temp
        self.use_hard = use_hard
        self.features = None

    def forward(self, inputs, targets, cams=None, epoch=None):
        inputs = F.normalize(inputs, dim=1).cuda()
        if self.use_hard:
            outputs = cm_hard(inputs, targets, self.features, self.momentum)
        else:
            outputs = cm(inputs, targets, self.features, self.momentum)

        outputs /= self.temp
        loss = F.cross_entropy(outputs, targets)
        return loss
    
    
class CrossEntropyLabelSmooth(nn.Module):
    """Cross entropy loss with label smoothing regularizer.

    Reference:
    Szegedy et al. Rethinking the Inception Architecture for Computer Vision. CVPR 2016.
    Equation: y = (1 - epsilon) * y + epsilon / K.

    Args:
        num_classes (int): number of classes.
        epsilon (float): weight.
    """

    def __init__(self, num_classes, epsilon=0.1, use_gpu=True):
        super(CrossEntropyLabelSmooth, self).__init__()
        self.num_classes = num_classes
        self.epsilon = epsilon
        self.use_gpu = use_gpu
        self.logsoftmax = nn.LogSoftmax(dim=1)

    def forward(self, inputs, targets):
        """
        Args:
            inputs: prediction matrix (before softmax) with shape (batch_size, num_classes)
            targets: ground truth labels with shape (num_classes)
        """
        log_probs = self.logsoftmax(inputs) 
        targets = torch.zeros(log_probs.size()).scatter_(1, targets.unsqueeze(1).data.cpu(), 1) 
        if self.use_gpu: targets = targets.cuda()
        targets = (1 - self.epsilon) * targets + self.epsilon / self.num_classes
        loss = (- targets * log_probs).mean(0).sum()
        return loss