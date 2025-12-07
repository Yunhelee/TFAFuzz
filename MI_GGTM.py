import torchvision
import numpy as np
import torch
import cv2
import torch.nn.functional as F
import sys
import random
import time
import torch.nn as nn
import math
import torch.backends.cudnn as cudnn
import torchvision.transforms as transforms
import os
import numpy as np
import torch
import cv2
import numpy as np
import torch
import cv2

from options import BaseOptions
from skimage.segmentation import slic
from torch.autograd import Variable
from PIL import Image
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision.transforms import ToPILImage
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision.transforms import ToPILImage
from torchvision import models
from skimage.segmentation import slic,mark_boundaries
from skimage import io
import matplotlib.pyplot as plt
from torch.autograd import Variable
import time
# from GGTM_help import *
from GGTM import *

cudnn.benchmark = True

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

lambda1 = 10
lambda2 = 0.1

eps = 0.05
kappa = 100
im_size = 32
SIZE = int(im_size * im_size)
rs = 10# 
percent_to_keep = 1

def increase(real_A, adv, netT, target, mask, final_importance, boost, fine_tuning=False, reduce_prop=0.08, Loss_sort=None, SIZE=32 * 32,
             im_size=32):
    # Iter = 100000
    Iter = 10
    temp_eps = 0.05

    loss_adv = CWLoss
    ini_num = 1
    grad_num = ini_num

    mask_importance = final_importance.clone()

    # ================================================
    momentum = torch.zeros_like(real_A).to(device)
    decay = 1.0
    # ==================================================

    if fine_tuning:
        adv_noise = real_A - adv       
        temp_adv_noise = adv_noise.view(1, SIZE * 3)
        mask = temp_adv_noise != 0      
        mask = mask.float()
        # print(mask.shape)

        reduce_num = int(len(Loss_sort) * reduce_prop)
        for idx, pert in enumerate(Loss_sort):
            if idx == reduce_num:
                break
            mask[0, pert[0]] = 0
        temp_mask = mask.view(1, 3, im_size, im_size)
        noise = temp_mask * adv_noise
        adv = real_A - noise


    # iters = 0
    for iters in range(Iter):
        temp_A = Variable(adv.clone(), requires_grad=True) 
        logist_B = netT(temp_A)  
        _, pre = torch.max(logist_B, dim=1)
        # if target.cpu().data.float() != pre.cpu().data.float():
        #     break
        #     Iter = Iter-1
        Loss = loss_adv(logist_B, target, -kappa, False, False) / real_A.size(0) 
        netT.zero_grad()  
        if temp_A.grad is not None: 
            temp_A.grad.data.fill_(0)
        Loss.backward()  

        grad = temp_A.grad
        abs_grad = torch.abs(grad).view(1, -1)  # 32*32*3
        
        
        if not boost:
            abs_grad = abs_grad * (1 - (mask_importance + mask))
            # abs_grad = abs_grad * (1 - mask)
        _, grad_sort_idx = torch.sort(abs_grad)
        grad_sort_idx = grad_sort_idx.view(-1)

        with torch.no_grad():
            max_iter = 150  
            mask_alt = mask.clone()
            mask_alt = mask_alt.repeat(max_iter, 1)
            for i in range(1, max_iter + 1):
                if i == 1:
                    grad_idx = grad_sort_idx[-i:]
                else:
                    grad_idx = grad_sort_idx[-i:-i + 1]
                mask_alt[i - 1, grad_idx] = 1.
                
                
            temp_mask = mask_alt.view(max_iter, 3, im_size, im_size)
            grad = temp_mask * grad 
            # print(grad)
            # print("===============================================================================")
            grad_sign = grad.sign()
            #############################
            grad = grad / torch.mean(torch.abs(grad), dim=(1, 2, 3), keepdim=True)
            grad = grad + momentum * decay
            momentum = grad
            #############################
            # print(grad)

            abs_grad = torch.abs(grad) 
            # abs_grad = abs_grad
            normalized_grad = abs_grad * grad_sign
            scaled_grad = normalized_grad.mul(temp_eps)  
            temp_A_alt = temp_A - scaled_grad  

            temp_A_alt = clip(temp_A_alt, real_A, eps)  
            adv = torch.clamp(temp_A_alt, 0, 1) 
            
            if boost:
                grad_num += ini_num
            logist_B = netT(adv.float())
            Loss = loss_adv(logist_B, target, -100, True, False)

                    

            values, indices = torch.topk(Loss, k=rs, largest=False)
            
            noise_adv = temp_A - temp_A_alt
            # print(noise_adv.shape) #torch.Size([150, 3, 32, 32]) 

            noise_adv_res = torch.zeros(1, 3, 32, 32).cuda()
            mask_res = torch.zeros(3072).cuda()

            cnt = 0
            for i in range(rs):    
                mask_res += mask_alt[indices[i]]
                noise_adv_res += noise_adv[indices[i]]

            adv = temp_A - noise_adv_res
            adv = adv.float()
            adv = clip(adv, real_A, eps)
            adv = torch.clamp(adv, 0, 1) 
            # # =========================================================================================
    return adv

# Reduce
def reduce(real_A, adv, netT, target, max_epsilon, im_size=32):
    Loss_adv = perturbation_importance(real_A, adv, netT, target, max_epsilon) 
    Loss_sort = sorted(Loss_adv.items(), key=lambda kv: (kv[1], kv[0]))

    # eps = 0.05
    adv_noise = real_A - adv    
    norm_2 = torch.norm(adv_noise)     
    print('No reduced L2 norm is : ', norm_2.item())       

    abs_noise = torch.abs(adv_noise).view(1, 3, -1) 
    modi_num = torch.norm(abs_noise, p=0) 

    reduce_num = modi_num   
    reduce_count = 0
    print('Modify number are : ', modi_num)
    orig_adv = adv.clone()   

    if modi_num > 2: 
        interval_num = modi_num * 0.1     
        interval_num = max(interval_num, 10) 
        reduce_idx = 0      #
        count = 0       #


        while reduce_idx < modi_num and reduce_count < 3000:    
            reduce_count += 1
            adv_noise = real_A - adv       

            abs_noise = torch.abs(adv_noise).view(1, -1)    
            reduce_mask = abs_noise != 0   
            # print(reduce_mask.shape)    
            reduce_mask = reduce_mask.repeat(1, 1).float()   
            abs_noise[abs_noise == 0] = 3.  

            reduce_num = torch.sum(reduce_mask).data.clone().item() 
            if reduce_num == 1: 
                break

            noise_show, noise_sort_idx = torch.sort(abs_noise)  
            noise_sort_idx = noise_sort_idx.view(-1)  。

            # noise_idx = noise_sort_idx[reduce_idx]
            reduce_mask[0, Loss_sort[reduce_idx][0]] = 0   
            # reduce_mask[0, noise_idx] = 0.
            temp_mask = reduce_mask.view(1, 3, int(im_size), int(im_size))
            noise = temp_mask * adv_noise  
            normalized_grad = noise


            max_epsilon = 12.75    
            with torch.no_grad(): 
                netT.eval()     
                step = int(max(int(max_epsilon / 10.), 1))
                alpha = 1     
                a = np.asarray(alpha)


                ex_temp_eps = torch.from_numpy(a).view(-1, 1, 1, 1).float().cuda()    
                ex_normalized_grad = normalized_grad       
                ex_scaled_grad = ex_normalized_grad.mul(ex_temp_eps)  

                ex_real_A = real_A
                ex_temp_A = ex_real_A - ex_scaled_grad
                ex_temp_A = clip(ex_temp_A, ex_real_A, eps)    
                ex_adv = torch.clamp(ex_temp_A, 0, 1)

                ex_temp_A = Variable(ex_adv.data, requires_grad=True)  
                ex_logist_B = netT(ex_temp_A)
                _, pre = torch.max(ex_logist_B, 1)

                comp = torch.eq(target, pre)
                found = False       
                if comp != 1:  # exists at least one adversarial sample
                    logits = netT(ex_temp_A)
                    pre = torch.argmax(logits, 1)
                    if pre != target:
                        adv = ex_temp_A    
                        found = True
                reduce_idx += 1
                if not found:  
                    count += 1    
                else:
                    count = 0
                if count > interval_num:   
                    break
    change = orig_adv - adv 
    if torch.norm(change, p=0) != 0:   
        Loss_adv = perturbation_importance(real_A, adv, netT, target, max_epsilon)
    return adv, Loss_adv, modi_num  


def perturbation_importance(real_A, adv, netT, target, max_epsilon, im_size=32):
    # eps = 0.05
    adv_noise = real_A - adv 

    abs_noise = torch.abs(adv_noise).view(1, 3, -1)    

    modi_num = torch.norm(abs_noise, p=0)
    # print("---------------------------------------------------------------------")
    # print(modi_num)  #tensor(43., device='cuda:0', grad_fn=<NormBackward1>)
    modi_num = modi_num.int().item() 

    Loss_adv = dict()       
    logits = netT(adv)      
    loss = CWLoss(logits, target, -kappa, False, False)     
    former_loss = loss     

    reduce_idx = 0
    adv_noise = real_A - adv  

    abs_noise = torch.abs(adv_noise).view(1, -1)    
    reduce_mask = abs_noise != 0   
    # print(reduce_mask.shape)   
    reduce_mask = reduce_mask.repeat(modi_num, 1).float()
    # print(reduce_mask.shape)   
    abs_noise[abs_noise == 0] = 3.    

    noise_show, noise_sort_idx = torch.sort(abs_noise) 

    # print(noise_sort_idx.shape) #torch.Size([1, 3072])
    noise_sort_idx = noise_sort_idx.view(-1)
    # print(noise_sort_idx.shape) #torch.Size([3072])

    for reduce_idx in range(modi_num):
        noise_idx = noise_sort_idx[reduce_idx]     
        reduce_mask[reduce_idx, noise_idx] = 0.    

    temp_mask = reduce_mask.view(modi_num, 3, int(im_size), int(im_size))
    noise = temp_mask * adv_noise      
    normalized_grad = noise

    with torch.no_grad():
        netT.eval()

        ex_temp_A = real_A - normalized_grad
        ex_temp_A = clip(ex_temp_A, real_A, eps)
        ex_adv = torch.clamp(ex_temp_A, 0, 1)

        ex_temp_A = Variable(ex_adv.data, requires_grad=True)
        ex_logist_B = netT(ex_temp_A)
        Loss = CWLoss(ex_logist_B, target, -kappa, True, False)

        change = Loss - former_loss

        for idx in range(modi_num):
            noise_idx = noise_sort_idx[idx]
            Loss_adv[noise_idx.item()] = change[idx].item()


    return Loss_adv

def max_dim(grad, max_iter):
    max_grad = []
    for idx in range(grad.size()[0]):
        max_grad_dim = torch.max(grad[idx])
        max_grad.append(max_grad_dim.item())
    max_grad = torch.from_numpy(np.array(max_grad))
    max_grad = torch.reshape(max_grad, (max_iter, 1, 1, 1))
    return max_grad.to(device)


def clip(adv_A, real_A, eps):
    g_x = real_A - adv_A
    clip_gx = torch.clamp(g_x, min=-eps, max=eps)
    adv_x = real_A - clip_gx
    return adv_x



def CWLoss(logits, target, kappa=0, sept=False, tar=True):
    target = torch.ones(logits.size(0)).to(device).mul(target.float())
    target_one_hot = Variable(torch.eye(10).cuda()[target.long()].to(device))
    real = torch.sum(target_one_hot * logits, 1)
    other = torch.max((1 - target_one_hot) * logits - (target_one_hot * 10), 1)[0]
    kappa = torch.zeros_like(other).fill_(kappa)
    if tar:
        return torch.sum(torch.max(other - real, kappa))
    elif not sept:
        return torch.sum(torch.max(real - other, kappa))
    else:
        return torch.max(real - other, kappa)


def reduce_sort(loss_adv, real_a, adv, net_t, target):
    loss_sort = sorted(loss_adv.items(), key=lambda kv: (kv[1], kv[0]))
    im_size = 32
    eps = 0.05
    length = len(loss_sort)
    reduce_num = float(length)
    with torch.no_grad():
        for idx, pert in enumerate(loss_sort):
            mask_reduce = torch.zeros(1, im_size * im_size * 3)
            mask_reduce[0, pert[0]] = 1
            adv_noise = real_a - adv
            coord = get_index(mask_reduce)
            num, channel, x, y = coord
            sen = 1 / (np.abs(pert[1]) * reduce_num + 1e-12)
            noise = adv_noise[0, channel, x, y] * sen * 0.185
            adv_noise[0, channel, x, y] -= noise
            adv_noise = torch.clamp(adv_noise, -eps, eps)
            temp_adv = real_a - adv_noise
            temp_adv = torch.clamp(temp_adv, 0, 1)
            logits = net_t(temp_adv)
            pre = torch.argmax(logits, dim=1)
            if pre != target:
                adv = temp_adv
    return adv

def get_index(mask, im_size=32):
    mask = mask.view(1, 3, im_size, im_size)
    coord = np.where(mask == 1)
    index = [coord[0][0], coord[1][0], coord[2][0], coord[3][0]]
    return index


def getcam(netT,img,target_layer, img_size):

    data_transform = transforms.Compose([transforms.ToTensor()])
    
    model = netT

    target_layers = target_layer

    image=img  ##torch.Size([1, 3, 32, 32])
    image = image.squeeze() #torch.Size([3,32,32])
    to_pil = ToPILImage()
    pil_image = to_pil(image)
    image = pil_image.convert('RGB')   #--->RGB
    image = np.array(image, dtype=np.uint8)   #--->unit8
    
    img_tensor = data_transform(image)
    
    # [C, H, W] -> [N, C, H, W]
    input_tensor = torch.unsqueeze(img_tensor, dim=0)


    cam = GradCAM(model=model, target_layers=target_layers, use_cuda=True)
    

    grayscale_cam = cam(input_tensor=input_tensor) #(1, 32, 32)
    result_grayscale_cam = grayscale_cam.copy().reshape(img_size,img_size)
    # print("grayscale_cam: ", grayscale_cam) #(32, 32)
    # np.savetxt('graycam.txt', grayscale_cam, fmt='%.6f') 

    grayscale_cam = grayscale_cam[0, :]
    visualization = show_cam_on_image(image.astype(dtype=np.float32) / 255.,
                                      grayscale_cam,
                                      use_rgb=True)
    cam_image = visualization
    return result_grayscale_cam, cam_image



def getconf(netT, img, origion_conf):

    origin_img = img.cpu()
    img = img.squeeze()
    # print(img.shape)  #[3,32,32]
    to_pil = ToPILImage()
    pil_image = to_pil(img)
    img = pil_image.convert('RGB')   
    img = np.array(img, dtype=np.uint8)  
    # cv2.imwrite(f"origin.png", img)
    segments_slic = slic(img, n_segments=150, compactness=10) 
    # print('SLIC number of segments: {}'.format(len(np.unique(segments_slic)))) 
    result = mark_boundaries(img, segments_slic)   
    result = (result * 255).astype(np.uint8)    
    unique_segments = np.unique(segments_slic) 
  
    conf_mask = np.zeros_like(segments_slic, dtype=np.float32)

    for segment_label in unique_segments:
        mask = np.zeros_like(segments_slic, dtype=np.uint8)
        mask[segments_slic == segment_label] = 1
        mask = 1-mask
        mask = torch.from_numpy(mask)
        test = origin_img * mask
        test = test.cuda()
        logits_test = netT(test)
        test_conf, _ = torch.max(logits_test, 1)
        conf =  origion_conf.item() - test_conf.item()
        # conf=conf*10
        # print(conf)
        conf_mask[segments_slic == segment_label] = conf
    
    return conf_mask



def MI_GGTM(model, model_cam, image, label):
    opt = BaseOptions().parse()
    # model.cuda()
    # model.eval()
    netT = model


    # target_layers = [model.layer4] #res50
    # target_layers = [model.features[40]]   #vgg
    # print(model_cam)
    target_layers = [model_cam.layer3[-1].conv2]  #res32
    # target_layers = [model.conv4]  #cifarnet

    boost = False
        
    input = image ##torch.Size([1, 3, 32, 32]) 小数
    input = input.cuda()
    real_A = Variable(input, requires_grad=False)
    adv = real_A.clone()
    image_names = label.cuda()
    

    logist_A = netT(real_A)
    orign_conf,_ = torch.max(logist_A, 1)
    # print("original_conf:",logist_A)
    probabilities = torch.nn.functional.softmax(logist_A, dim=1)
    # print("original_prob:",probabilities)
    _, target = torch.max(logist_A, 1)
    # print("original_target:",target)
    

    # start_time = time.time() 
    image_cam, cam = getcam(model_cam,real_A,target_layers,img_size=32)
    image_conf = getconf(model,real_A,orign_conf)
    importance = lambda1 * image_cam

    
    num_to_keep = int(importance.size * percent_to_keep)
    flat_data = importance.ravel()
    sorted_indices = np.argsort(flat_data)
    result = np.zeros_like(importance)
    result.ravel()[sorted_indices[-num_to_keep:]] = flat_data[sorted_indices[-num_to_keep:]]

    result[result != 0] = 1
    
    result = result.astype(int)
    result = 1-result
    final_importance = result
    final_importance = torch.from_numpy(final_importance) #torch.Size([32, 32])
    final_importance = final_importance.unsqueeze(0).unsqueeze(0).expand(1, 3, -1, -1) #torch.Size([1, 3, 32, 32])
    final_importance = final_importance.reshape(1,-1).to(device)

    mask = torch.zeros(1, SIZE * 3).cuda()


    start_time = time.time()        
    adv = increase(real_A, adv, model, target, mask, final_importance, boost)     
    adv_noise = real_A - adv        

    adv = torch.clamp(adv, 0, 1)
    logist_B = netT(adv)     
    _, pre = torch.max(logist_B, dim=1)
    if target.cpu().data.float() == pre.cpu().data.float(): 
        adv,_ = GGTM(model, model_cam, adv, pre)

    # adv = clip(adv, real_A, eps) ####################################
    adv = torch.clamp(adv, 0, 1)
    return adv, cam
