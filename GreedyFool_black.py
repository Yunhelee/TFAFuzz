import torch
from options import BaseOptions
import numpy as np
import torchvision
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import sys
import generators
import random
import time
import torch.nn as nn
from torch.autograd import Variable
from torchvision import transforms


pool_kernel = 3
Avg_pool = nn.AvgPool2d(pool_kernel, stride=1, padding=int(pool_kernel / 2))

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

#### Generator loading for distortion map
netG = generators.Res_ResnetGenerator(3, 1, 16, norm_type='batch', act_type='relu')
netG = torch.nn.DataParallel(netG, device_ids=range(torch.cuda.device_count()))
netG.load_state_dict(torch.load('../G_imagenet.pth'))
netG.cuda()
netG.eval()

opt = BaseOptions().parse()
print(torch.cuda.device_count())

im_size = 32
length = 0 #成功预测的数量

eps = 0.05

if opt.max_epsilon >= 128:
    boost = False
else:
    boost = True
resize = transforms.Resize([32, 32])
print("Boost:{0}".format(boost))

def clip(adv_A, real_A, eps):
    g_x = real_A - adv_A
    clip_gx = torch.clamp(g_x, min=-eps, max=eps)
    adv_x = real_A - clip_gx
    return adv_x


def CWLoss(logits, target, kappa=0, tar=True):
    # print(kappa)
    target = torch.ones(logits.size(0)).type(torch.cuda.FloatTensor).mul(target.float())
    target_one_hot = Variable(torch.eye(10).type(torch.cuda.FloatTensor)[target.long()].cuda())

    real = torch.sum(target_one_hot * logits, 1)
    other = torch.max((1 - target_one_hot) * logits - (target_one_hot * 10000), 1)[0]
    kappa = torch.zeros_like(other).fill_(kappa)

    if tar:
        return torch.sum(torch.max(other - real, kappa))
    else:
        return torch.sum(torch.max(real - other, kappa))



def cal_ss(segments, index):
    segments = segments - index
    segments = torch.abs(segments)
    segments = torch.clamp(segments, 0, 1) - 1
    segments = torch.abs(segments)
    return segments


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def GreedyFool_Black(model, image, label):

    #白盒模型
    netT = model

    input_A = image
    input_A = input_A.cuda()
    real_A = Variable(input_A, requires_grad=False)
    image_names = label.cuda()
    label = label.cuda()

    SIZE = int(im_size * im_size)
    image_hill = netG(real_A) * 0.5 + 0.5
    image_hill = resize(image_hill)
    pre_hill = 1 - image_hill
    pre_hill = pre_hill.view(1, 1, -1)

    np_hill = pre_hill.detach().cpu().numpy()
    percen = np.percentile(np_hill, 30)
    pre_hill = torch.max(pre_hill - percen, torch.zeros(pre_hill.size()).cuda())
    np_hill = pre_hill.detach().cpu().numpy()
    percen = np.percentile(np_hill, 75)
    pre_hill /= percen
    pre_hill = torch.clamp(pre_hill, 0, 1)
    pre_hill = Avg_pool(pre_hill)

    SIZE = int(im_size * im_size)

    loss_adv = CWLoss

    logist_B = netT(real_A)
    _, target = torch.max(logist_B, 1)

    # length += 1
    adv = real_A
    origin_real = real_A.clone()
    ini_num = 1
    grad_num = ini_num
    mask = torch.zeros(1, 3, SIZE).cuda()

    temp_eps = eps / 2

    ##### Increasing
    Iter = opt.iter
    confi = opt.confidence

    for iters in range(Iter):
        temp_A = Variable(adv.data, requires_grad=True)
        logist_B = netT(temp_A)
        _, pre = torch.max(logist_B, 1)

        Loss = loss_adv(logist_B, target, -100, False) / real_A.size(0)

        if target.cpu().data.float() != pre.cpu().data.float():
            temp_loss = Loss.data.cpu().numpy().item()
            if temp_loss < -1 * confi:
                #print (temp_loss)
                break
            
        # Loss = criterion(logist_B, target)
        netT.zero_grad()
        if temp_A.grad is not None:
            temp_A.grad.data.fill_(0)
        Loss.backward()

        grad = temp_A.grad
        abs_grad = torch.abs(grad).view(1, 3, -1).mean(1, keepdim=True)
        abs_grad = abs_grad * pre_hill
        if not boost:
            abs_grad = abs_grad * (1 - mask)
        _, grad_sort_idx = torch.sort(abs_grad)
        grad_sort_idx = grad_sort_idx.view(-1)
        grad_idx = grad_sort_idx[-grad_num:]
        mask[0, :, grad_idx] = 1.
        temp_mask = mask.view(1, 3, im_size, im_size)
        grad = temp_mask * grad

        abs_grad = torch.abs(grad)
        abs_grad = abs_grad / torch.max(abs_grad)
        normalized_grad = abs_grad * grad.sign()
        scaled_grad = normalized_grad.mul(temp_eps)
        temp_A = temp_A - scaled_grad
        temp_A = clip(temp_A, real_A, eps)
        adv = torch.clamp(temp_A, 0, 1)

    
    return adv






