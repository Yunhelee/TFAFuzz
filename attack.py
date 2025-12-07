import torchvision
from options import BaseOptions
import torch.backends.cudnn as cudnn
from skimage.segmentation import slic
from torch.autograd import Variable
import torch.nn.functional as F
import sys
import random
import time
import torch.nn as nn
from PIL import Image
import math
import argparse

import torchvision.transforms as transforms
from torchvision.transforms import ToPILImage
import os
import numpy as np
import torch
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import models
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision.utils import save_image
from ResNet import ResNet18_ME,ResNet34
import dataloader_cifar as dataloader
import torchattacks
from CifarNet import CifarNet
from VGG16 import VGG16_ME
from GGTM import *
from MI_GGTM import *
from ResNet32 import resnet32
from GreedyFool_black import GreedyFool_Black
from SparseFool import sparsefool
from run_attack_pt import PGDL0
# from tsaa_generators import GeneratorResnetmeth
import torchvision.models as models
from models.inception_v3 import InceptionV3
import time
from models import *
from Densenet import *

cudnn.benchmark = True

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
kappa = 100
im_size = 32

# device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
parser = argparse.ArgumentParser(description='PyTorch CIFAR Attacking')
parser.add_argument('--batch_size', default=1, type=int, help='test batchsize') 
parser.add_argument('--id', default='')
parser.add_argument('--seed', default=0) 
parser.add_argument('--gpuid', default=0, type=int)
parser.add_argument('--data_path', default='./cifar-10-batches-py', type=str, help='path to dataset')
parser.add_argument('--check_path', default='./check_cifar-10', type=str, help='path to checkpoint')
parser.add_argument('--dataset', default='cifar10', type=str)
# =================================================
parser.add_argument('--method_name_index', default=7, type=int, help='method name index')
parser.add_argument('--set_total_num', default=100, type=int, help='total number of images to succeffully attack')
args = parser.parse_args()

torch.cuda.set_device(args.gpuid)
random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
device = args.gpuid

print('| Loading test data')
loader = dataloader.cifar_dataloader(args.dataset,batch_size=args.batch_size,num_workers=5,root_dir=args.data_path)
test_loader = loader.run('test')

method_name  = ['GreedyFool', 'GreedyFool-ema', #  0   1
                'PGDL0', 'PGDL0-ema',  #   2   3
                'SparseFool', 'SparseFool-ema',  #  4  5
                'MI_GGTM', 'MI_GGTM-ema',  #  6   7
                'TI-FGSM', 'TI-FGSM-ema', #  8   9
                'DI-FGSM', 'DI-FGSM-ema', # 10, 11
                'SINIFGSM', 'SINIFGSM-ema', # 12, 13
                'VMI-FGSM', 'VMI-FGSM-ema', # 14, 15
                'MI-FGSM', 'MI-FGSM-ema'  #16, 17
                ]
lambda_val = 5
pgd_val = 150
method_name_index = args.method_name_index
method = method_name[method_name_index]
print('Generating adversarial examples using '+method+'.....')
set_total_num = args.set_total_num
L = random.sample(range(0, 10000), 5000)


def main():
    opt = BaseOptions().parse()
    # print(torch.cuda.device_count())

   
    model_cam = resnet32().cuda()
    model_cam = model_cam.eval()
    model_cam.load_state_dict(torch.load('pretrained_ori/res32_net-epoch40-dict.pkl'))


    # model = ResNet18_ME().cuda()
    # checkpoint_model = torch.load('pretrained_ori/res18_net-epoch40-dict.pkl')
    # model.load_state_dict(checkpoint_model['net'],strict=True)  #,strict=False
    # model = model.eval()
    # # model.load_state_dict(torch.load('pretrained/ema_net-epoch150-T3-dict.pkl'))
    # # model.load_state_dict(torch.load('pretrained_ori/res18_net-epoch40-dict.pkl'))
    # print("White-box model",type(model).__name__,"loading.....\n")


    model = ResNet18_ME().cuda()
    # Normal
    # model.load_state_dict(torch.load('pretrained_ori/resnet18_40.pth')['net'],strict=True)  #,strict=False
    #EMA
    # model.load_state_dict(torch.load('pretrained/ema_net-epoch100-dict.pkl'))
    model = model.eval()
    if method_name_index%2==1:
        print('The surrogate model is EMA-ResNet18 .......')
        model.load_state_dict(torch.load('pretrained/ema_net-epoch150-T3-dict.pkl'))
    else:
        print('The surrogate model is ResNet18 .......')
        model.load_state_dict(torch.load('pretrained_ori/res18_net-epoch40-dict.pkl'))


    # VGG16
    # model_black1 = VGG('VGG16').cuda() 
    # model_black1.load_state_dict(torch.load('pretrained_ori/vgg16.pth')['net'],strict=True)  #,strict=False
    model_black1 = VGG16_ME().cuda()
    model_black1.load_state_dict(torch.load('pretrained_ori/vgg16_net-epoch40-dict.pkl'))
    model_black1 = model_black1.eval()
    print("Black-box model", type(model_black1).__name__,"loading.....\n")

    model_black2 = CifarNet().cuda()
    # model_black2.load_state_dict(torch.load('pretrained_ori/cifarnet.pth')['net'],strict=True)  #,strict=False
    model_black2.load_state_dict(torch.load('pretrained_ori/cifarnet_net-epoch100-dict.pkl'))  #,strict=False
    model_black2.eval() # for evaluation
    print("Black-box model", type(model_black2).__name__,"loading.....\n")


    # #InceptionV3
    # model_black3 = InceptionV3().cuda()
    # model_black3.load_state_dict(torch.load('pretrained_ori/inceptionv3.pth')['net'],strict=False)
    # # model_black3.load_state_dict(torch.load('pretrained_ori/incv3_net-epoch100-dict.pkl'))  #,strict=False
    # model_black3 = model_black3.eval()
    # print("Black-box model", type(model_black3).__name__,"loading.....\n")
    model_black3 = InceptionV3().cuda()
    model_path3 = 'pretrained_ori/incv3_net-epoch40-dict.pkl'
    model_black3 = model_black3.eval().cuda()
    model_black3.load_state_dict(torch.load(model_path3))
    print("Black-box model", type(model_black3).__name__,"loading.....\n")
    
    # model_black4 = ResNet50().cuda()
    # model_black4.load_state_dict(torch.load('pretrained_ori/resnet50.pth')['net'],strict=True)  #,strict=False
    # model_black4 = model_black4.eval()
    # print("Black-box model", type(model_black4).__name__,"loading.....\n")
    model_black4 = resnet32().cuda()
    model_path4 = 'pretrained_ori/res32_net-epoch40-dict.pkl'
    model_black4 = model_black4.eval().cuda()
    model_black4.load_state_dict(torch.load(model_path4))
    print("Black-box model", type(model_black4).__name__,"loading.....\n")

    model_black5 = RegNetX_200MF().cuda()
    # model_black5.load_state_dict(torch.load('pretrained_ori/regnetx.pth')['net'],strict=True)  #,strict=False
    model_black5.load_state_dict(torch.load('pretrained_regnetx/regnetx_net-epoch100-dict.pkl'))  #,strict=False
    model_black5.eval() # for evaluation
    print("Black-box model", type(model_black5).__name__,"loading.....\n")

    model_black6 = EfficientNetB0().cuda()
    model_black6.load_state_dict(torch.load('pretrained_ori/efficientnet.pth')['net'],strict=True)  #,strict=False
    model_black6.eval() # for evaluation
    print("Black-box model", type(model_black6).__name__,"loading.....\n")

    # model_black2 = DenseNet121().cuda()
    # model_black2.load_state_dict(torch.load('pretrained_ori/densenet121.pth')['net'],strict=True)  #,strict=False
    model_black7 = densenet121().cuda()
    model_black7.load_state_dict(torch.load('pretrained_densenet/densenet121_net-epoch100-dict.pkl'))
    model_black7 = model_black7.eval()
    print("Black-box model", type(model_black2).__name__,"loading.....\n")



    total_norm_inf = 0
    total_norm_2 = 0
    total_norm_1 = 0
    total_norm_0 = 0
    

    total_num = 0 
    adv_num = 0   
    total_num_black = {i: 0 for i in range(1, 8)}
    adv_num_black = {i: 0 for i in range(1, 8)}
    total_time = 0

    for batch_idx, (images, targets) in enumerate(test_loader):
        if batch_idx not in L:
            continue

        # if total_num >= set_total_num:
        #     break

        print("The index is: ", batch_idx)


        images, targets = images.cuda(), targets.cuda()
        real_A = Variable(images, requires_grad=False)
        outputs = model(images) 
        _, predicted_ = torch.max(outputs, 1)

        if(predicted_.eq(targets)):
            total_num += 1
        else:
            continue
        
        start_time = time.time()
        if method_name_index in [0, 1]:
            adv_image = GreedyFool_Black(model, images, targets)
        elif method_name_index in [2, 3]:
            adv_image = PGDL0(model, images,targets, pgd_val)
        elif method_name_index in [4, 5]:
            adv_image, r, pred_label, fool_label, flag = sparsefool(images, model, 0, 1, lambda_=lambda_val)
        elif method_name_index in [6, 7]:
            adv_image,_ = MI_GGTM(model, model_cam, images, targets)
        elif method_name_index in [8, 9]:
            atk = torchattacks.TIFGSM(model, eps=16/255, alpha=1.6/255, steps=10, decay=1.0, len_kernel=7)
            adv_image = atk(images, targets) 
        elif method_name_index in [10, 11]:
            atk = torchattacks.DIFGSM(model, eps=16/255, alpha=1.6/255, steps=10, decay=1.0,diversity_prob=0.5)
            adv_image = atk(images, targets) 
        elif method_name_index in [12, 13]:
            atk = torchattacks.SINIFGSM(model, eps=16/255, alpha=1.6/255, steps=10, decay=1.0, m=5)   #SIM
            adv_image = atk(images, targets) 
        elif method_name_index in [14, 15]:
            atk = torchattacks.VMIFGSM(model, eps=16/255, alpha=1.6/255, steps=20, decay=1.0,beta=1.5) #VMI-FGSM
            adv_image = atk(images, targets) 
        elif method_name_index in [16, 17]:
            atk = torchattacks.MIFGSM(model, eps=16/255, alpha=1.6/255, steps=10, decay=1.0) #MI-FGSM 
            adv_image = atk(images, targets)
        end_time = time.time()

        #image, filename,folder
        # print_img(cam_image,f"{batch_idx}_cam.png",'image')
        # print_img(adv_image,f"{batch_idx}_adv.png",'image')
        # print_img(real_A,f"{batch_idx}_ori.png",'image')

        outputs_adv = model(adv_image) 
        _, predicted_adv = torch.max(outputs_adv, 1)
        if not(predicted_adv.eq(predicted_).cpu().sum().item()): 
            adv_num += 1

            adv_noise = real_A - adv_image
            pert_norm_inf = torch.norm(adv_noise, float('inf'))
            pert_norm_2 = torch.norm(adv_noise)
            pert_norm_1 = torch.norm(adv_noise, p=1)
            pert_norm_0 = torch.norm(adv_noise, p=0)
            total_norm_inf += pert_norm_inf
            total_norm_2 += pert_norm_2
            total_norm_1 += pert_norm_1
            total_norm_0 += pert_norm_0
            total_time += end_time - start_time
            print('The inf norm perturbation is : ', pert_norm_inf.item())
            print('The 2 norm perturbation is : ', pert_norm_2.item())
            print('The 1 norm perturbation is : ', pert_norm_1.item())
            print('The 0 norm perturbation is " ', pert_norm_0.item())
            print('Reduce result is : ', torch.norm(adv_noise, p=0).item())
            print('\n')


        outputs_black1 = model_black1(images) 
        _, predicted_black1 = torch.max(outputs_black1, 1)
        if (predicted_black1.eq(predicted_).cpu().sum().item()): 
            total_num_black[1]+=1
            outputs_adv_black1 = model_black1(adv_image) 
            _, predicted_adv_black1 = torch.max(outputs_adv_black1, 1)
            if not(predicted_adv_black1.eq(predicted_).cpu().sum().item()):
                adv_num_black[1] += 1

        
        outputs_black2 = model_black2(images) 
        _, predicted_black2 = torch.max(outputs_black2, 1)
        if (predicted_black2.eq(predicted_).cpu().sum().item()):
            total_num_black[2]+=1
            outputs_adv_black2 = model_black2(adv_image) 
            _, predicted_adv_black2 = torch.max(outputs_adv_black2, 1)
            if not(predicted_adv_black2.eq(predicted_).cpu().sum().item()):
                adv_num_black[2] += 1
        

        outputs_black3 = model_black3(images) 
        _, predicted_black3 = torch.max(outputs_black3, 1)
        if (predicted_black3.eq(predicted_).cpu().sum().item()):
            total_num_black[3]+=1
            outputs_adv_black3 = model_black3(adv_image) 
            _, predicted_adv_black3 = torch.max(outputs_adv_black3, 1)
            if not(predicted_adv_black3.eq(predicted_).cpu().sum().item()):
                adv_num_black[3] += 1

        outputs_black4 = model_black4(images) 
        _, predicted_black4 = torch.max(outputs_black4, 1)
        if (predicted_black4.eq(predicted_).cpu().sum().item()):
            total_num_black[4]+=1
            outputs_adv_black4 = model_black4(adv_image) 
            _, predicted_adv_black4 = torch.max(outputs_adv_black4, 1)
            if not(predicted_adv_black4.eq(predicted_).cpu().sum().item()):
                adv_num_black[4] += 1

        outputs_black5 = model_black5(images) 
        _, predicted_black5 = torch.max(outputs_black5, 1)
        if (predicted_black5.eq(predicted_).cpu().sum().item()):
            total_num_black[5]+=1
            outputs_adv_black5 = model_black5(adv_image) 
            _, predicted_adv_black5 = torch.max(outputs_adv_black5, 1)
            if not(predicted_adv_black5.eq(predicted_).cpu().sum().item()):
                adv_num_black[5] += 1

        outputs_black6 = model_black6(images) 
        _, predicted_black6 = torch.max(outputs_black6, 1)
        if (predicted_black6.eq(predicted_).cpu().sum().item()):
            total_num_black[6]+=1
            outputs_adv_black6 = model_black6(adv_image) 
            _, predicted_adv_black6 = torch.max(outputs_adv_black6, 1)
            if not(predicted_adv_black6.eq(predicted_).cpu().sum().item()):
                adv_num_black[6] += 1

        outputs_black7 = model_black7(images) 
        _, predicted_black7 = torch.max(outputs_black7, 1)
        if (predicted_black7.eq(predicted_).cpu().sum().item()):
            total_num_black[7]+=1
            outputs_adv_black7 = model_black7(adv_image) 
            _, predicted_adv_black7 = torch.max(outputs_adv_black7, 1)
            if not(predicted_adv_black7.eq(predicted_).cpu().sum().item()):
                adv_num_black[7] += 1
            
    print(adv_num) 
    # mean_reduce = float(total_reduce) / length
    mean_norm_inf = float(total_norm_inf) / adv_num
    mean_norm_2 = float(total_norm_2) / adv_num
    mean_norm_1 = float(total_norm_1) / adv_num
    mean_nrom_0 = float(total_norm_0) / adv_num
    asr = float(adv_num)/total_num
    filename = 'Result_'+method+'.txt'
    with open(filename, 'a') as file_object:
        file_object.write('---------------'+str(method)+'-------------------')
        file_object.write('\n The final inf norm are : ' + str(mean_norm_inf) + '\n')
        file_object.write('The final 2 norm are : ' + str(mean_norm_2) + '\n')
        file_object.write('The final 1 norm are : ' + str(mean_norm_1) + '\n')
        file_object.write('The final 0 norm are : ' + str(mean_nrom_0) + '\n')
        file_object.write('The adv_num is  : ' + str(adv_num) + '\n')
        file_object.write('The total_num is  : ' + str(total_num) + '\n')
        file_object.write('The success rate is : ' + str(asr) + '\n')
        file_object.write('The average cost time is : ' + str(total_time/adv_num) + '\n')
        file_object.write(type(model_black1).__name__+' transfer is  :  ' + str(adv_num_black[1]*1.0/total_num_black[1])  + ' ' +str(adv_num_black[1])+'/'+str(total_num_black[1])+ '\n')
        file_object.write(type(model_black2).__name__+' transfer is  :  ' + str(adv_num_black[2]*1.0/total_num_black[2]) + ' ' +str(adv_num_black[2])+'/'+str(total_num_black[2])+ '\n')
        file_object.write(type(model_black3).__name__+' transfer is  :  ' + str(adv_num_black[3]*1.0/total_num_black[3]) + ' ' +str(adv_num_black[3])+'/'+str(total_num_black[3])+ '\n')
        file_object.write(type(model_black4).__name__+' transfer is  :  ' + str(adv_num_black[4]*1.0/total_num_black[4]) + ' ' +str(adv_num_black[4])+'/'+str(total_num_black[4])+ '\n')
        file_object.write(type(model_black5).__name__+' transfer is  :  ' + str(adv_num_black[5]*1.0/total_num_black[5]) + ' ' +str(adv_num_black[5])+'/'+str(total_num_black[5])+ '\n')
        file_object.write(type(model_black6).__name__+' transfer is  :  ' + str(adv_num_black[6]*1.0/total_num_black[6]) + ' ' +str(adv_num_black[6])+'/'+str(total_num_black[6])+ '\n')
        file_object.write(type(model_black7).__name__+' transfer is  :  ' + str(adv_num_black[7]*1.0/total_num_black[7]) + ' ' +str(adv_num_black[7])+'/'+str(total_num_black[7])+ '\n')

    # print('The average pert num are :', mean_reduc
    print('The average inf norm are : ', mean_norm_inf)
    print('The average 2 norm are : ', mean_norm_2)
    print('The average 1 norm are : ', mean_norm_1)
    print('The average 0 norm are : ', mean_nrom_0)
    print('The success rate is " ', asr)
    print(total_num)
    print(adv_num)
    sys.stdout.flush()
        


def print_img(image, filename, folder):
    image = image.squeeze() #torch.Size([3,32,32])
    to_pil = ToPILImage()
    pil_image = to_pil(image)
    image = pil_image.convert('RGB')   #--->RGB
    image = np.array(image, dtype=np.uint8)   #--->unit8
    plt.imshow(image)
    path = os.path.join(folder, filename)
    plt.savefig(path) #(32, 32, 3)
    


if __name__ == '__main__':
    main()
