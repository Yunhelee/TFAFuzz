from __future__ import print_function
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import random
import os
import argparse
import numpy as np
import dataloader_cifar as dataloader
from ResNet import *
from VGG16 import *
from CifarNet import *
import random
import cv2
import math
from pathlib import Path

parser = argparse.ArgumentParser(description='PyTorch CIFAR Training')
parser.add_argument('--batch_size', default=64, type=int, help='train batchsize') 
parser.add_argument('--lr', '--learning_rate', default=0.02, type=float, help='initial learning rate')
parser.add_argument('--lr_res34', '--learning_rate_res34', default=0.02, type=float, help='resnet34 initial learning rate')
parser.add_argument('--lr_vgg16', '--learning_rate_vgg16', default=0.02, type=float, help='vgg16 initial learning rate')
parser.add_argument('--lr_cifarnet', '--learning_rate_cifarnet', default=0.02, type=float, help='cifarnet initial learning rate')
# parser.add_argument('--noise_mode',  default='sym')
# parser.add_argument('--alpha', default=4, type=float, help='parameter for Beta')
# parser.add_argument('--lambdaf_u', default=25, type=float, help='weight for unsupervised loss')
# parser.add_argument('--p_threshold', default=0.5, type=float, help='clean probability threshold')
# parser.add_argument('--T', default=0.5, type=float, help='sharpening temperature')
parser.add_argument('--num_epochs', default=200, type=int)
# parser.add_argument('--r', default=0.5, type=float, help='noise ratio')
parser.add_argument('--id', default='')
parser.add_argument('--seed', default=123)
parser.add_argument('--gpuid', default=0, type=int)
parser.add_argument('--num_class', default=10, type=int)
parser.add_argument('--data_path', default='cifar-10-batches-py', type=str, help='path to dataset')
parser.add_argument('--check_path', default='./check_cifar-10', type=str, help='path to checkpoint')
parser.add_argument('--dataset', default='cifar10', type=str)
parser.add_argument('--eman', action='store_true', default=False, help='EMA decay rate')
args = parser.parse_args()

torch.cuda.set_device(args.gpuid)
random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
num_classes=args.num_class


def train(epoch,main_net,ema_net,res34_net,vgg16_net,cifarnet_net,optimizer,dataloader):
    main_net.train()
    res34_net.eval()
    vgg16_net.eval()
    cifarnet_net.eval()

    for batch_idx, (inputs, labels, path) in enumerate(dataloader): #取出image, given label, index   
        batch_size = inputs.size(0)  
        labels_onehot = torch.zeros(batch_size, args.num_class).scatter_(1, labels.view(-1,1), 1)   #获取one-hot labels of labeled data 
        labels_onehot = labels_onehot.cuda()
        inputs, labels = inputs.cuda(), labels.cuda() 
        optimizer.zero_grad()
        outputs = main_net(inputs)
        outputs_ema = ema_net(inputs)
        outputs_res34 = res34_net(inputs)
        outputs_vgg16 = vgg16_net(inputs)
        outputs_cifarnet = cifarnet_net(inputs)
        # targets = 0.3 * ((outputs_ema + outputs_res50) / 2) + 0.7 * labels_onehot
        # if epoch>=20:
        #     targets = 0.1 * outputs_res50 + 0.9 * labels_onehot
        targets = 0.2 * (torch.softmax(outputs_res34,dim=1)
                         +torch.softmax(outputs_ema,dim=1)
                         +torch.softmax(outputs_vgg16,dim=1)
                         +torch.softmax(outputs_cifarnet,dim=1))/4 + 0.8 * labels_onehot
        # targets = labels_onehot
        loss = -torch.mean(torch.sum(F.log_softmax(outputs, dim=1) * targets, dim=1))
        # loss = CEloss(outputs, targets)
        L = loss
        L.backward()  
        torch.nn.utils.clip_grad_norm_(main_net.parameters(), 1.) #进行梯度裁剪，防止梯度爆炸，将net.parameters()的l1范数的最大值限制在1内
        optimizer.step()
        momentum_update_ema(main_net,ema_net) #动量更新ema_model

    if epoch%20==0:
        torch.save(main_net.state_dict(), f'pretrained_ablation_02/main_net-epoch{epoch}-dict.pkl')
        # torch.save(main_net, f'pretrained/main_net-epoch{epoch}.pkl')
    
    if epoch%20==0:
        torch.save(ema_net.state_dict(), f'pretrained_ablation_02/ema_net-epoch{epoch}-dict.pkl')
        # torch.save(ema_net, f'pretrained/ema_net-epoch{epoch}.pkl')


def train_res34(epoch,res34_net,optimizer_res34,dataloader):
    res34_net.train()
    for batch_idx, (inputs, labels, path) in enumerate(dataloader): #取出image, given label, index     
        inputs, labels = inputs.cuda(), labels.cuda() 
        optimizer_res34.zero_grad()
        outputs_res34 = res34_net(inputs)
        loss_res34 = CEloss(outputs_res34, labels)      
        L_res34 = loss_res34
        L_res34.backward()
        torch.nn.utils.clip_grad_norm_(res34_net.parameters(), 1.)
        optimizer_res34.step()
    if epoch%20==0:
        torch.save(res34_net.state_dict(), f'pretrained/res34_net-epoch{epoch}-dict.pkl')
        # torch.save(res34_net, f'pretrained/res34_net-epoch{epoch}.pkl')
    

def train_vgg16(epoch,vgg16_net,optimizer_vgg16,dataloader):
    vgg16_net.train()
    for batch_idx, (inputs, labels, path) in enumerate(dataloader): #取出image, given label, index     
        inputs, labels = inputs.cuda(), labels.cuda() 
        optimizer_vgg16.zero_grad()
        outputs_vgg16 = vgg16_net(inputs)
        loss_vgg16 = CEloss(outputs_vgg16, labels)      
        L_vgg16 = loss_vgg16
        L_vgg16.backward()
        torch.nn.utils.clip_grad_norm_(vgg16_net.parameters(), 1.)
        optimizer_vgg16.step()
    if epoch%20==0:
        torch.save(vgg16_net.state_dict(), f'pretrained/vgg16_net-epoch{epoch}-dict.pkl')
        # torch.save(vgg16_net, f'pretrained/vgg16_net-epoch{epoch}.pkl')

def train_cifarnet(epoch,cifarnet_net,optimizer_cifarnet,dataloader):
    cifarnet_net.train()
    for batch_idx, (inputs, labels, path) in enumerate(dataloader): #取出image, given label, index     
        inputs, labels = inputs.cuda(), labels.cuda() 
        optimizer_cifarnet.zero_grad()
        outputs_cifarnet = cifarnet_net(inputs)
        loss_cifarnet = CEloss(outputs_cifarnet, labels)      
        L_cifarnet = loss_cifarnet
        L_cifarnet.backward()
        torch.nn.utils.clip_grad_norm_(cifarnet_net.parameters(), 1.)
        optimizer_cifarnet.step()
    if epoch%20==0:
        torch.save(cifarnet_net.state_dict(), f'pretrained/cifarnet_net-epoch{epoch}-dict.pkl')
        # torch.save(cifarnet_net, f'pretrained/cifarnet_net-epoch{epoch}.pkl')

def test(epoch,main_net,ema_net, res34_net):
    main_net.eval()
    # ema_net.eval()

    #记录正确率
    correct = 0 #averaged
    correct1 = 0 #student-res18
    correct2 = 0 #teacher-ema-res18
    correct3 = 0 #teacher-res50
    correct4 = 0 #teacher-vgg16
    correct5 = 0 #teacher-cifarnet
    total = 0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(test_loader):
            inputs, targets = inputs.cuda(), targets.cuda()
            outputs1 = main_net(inputs) #分别经过两个model的预测
            outputs2 = ema_net(inputs)
            outputs3 = res34_net(inputs)
            outputs4 = vgg16_net(inputs)
            outputs5 = cifarnet_net(inputs)

            # outputs = outputs1+outputs2 #考虑两个model的average predictions
            _, predicted_1 = torch.max(outputs1, 1)
            _, predicted_2 = torch.max(outputs2, 1)
            _, predicted_3 = torch.max(outputs3, 1)
            _, predicted_4 = torch.max(outputs4, 1)
            _, predicted_5 = torch.max(outputs5, 1)

            # _, predicted = torch.max(outputs, 1)
                           
            total += targets.size(0)
            # correct += predicted.eq(targets).cpu().sum().item() #averaged
            correct1 += predicted_1.eq(targets).cpu().sum().item() #student-res18
            correct2 += predicted_2.eq(targets).cpu().sum().item() #teacher-ema-res18
            correct3 += predicted_3.eq(targets).cpu().sum().item() #teacher-res50
            correct4 += predicted_4.eq(targets).cpu().sum().item() #teacher-vgg16
            correct5 += predicted_5.eq(targets).cpu().sum().item() #teacher-cifarnet

    # acc = 100.*correct/total
    acc1 = 100.*correct1/total
    acc2 = 100.*correct2/total
    acc3 = 100.*correct3/total
    acc4 = 100.*correct4/total
    acc5 = 100.*correct5/total

    # filename = 'result_0425.txt'
    # with open(filename, 'a') as file_object:
    #     file_object.write('------------Training------------')
    #     file_object.write('\n The main model\'s current accuracy is : ' + str(acc1) + '\n')
    #     file_object.write('The ema model\'s current accuracy is :' + str(acc2) + '\n')
    #     file_object.write('The resnet34 model\'s current accuracy is :' + str(acc3) + '\n')
    #     file_object.write('The vgg16 model\'s current accuracy is : ' + str(acc4) + '\n')
    #     file_object.write('The cifarnet model\'s current accuracy is : ' + str(acc5) + '\n')
    # print("\n| Test Epoch #%d\t Accuracy: %.2f%%\n" %(epoch,acc)) #
    print("\nEpoch: ", epoch)
    print("\nThe main model's current accuracy is : ", acc1)
    print("The ema model's current accuracy is : ", acc2)
    print("The resnet34 model's current accuracy is : ", acc3)
    print("The vgg16 model's current accuracy is : ", acc4)
    print("The cifarnet model's current accuracy is : ", acc5)
    # print("The averaged current accuracy is : ", acc)
    # print("The resnet34 current accuracy is: ", acc3)
    test_log.write('Epoch:%d   Accuracy:%.2f\n'%(epoch,acc1))
    test_log.flush()




# ------------------------------------------创建模型-----------------------------------------------------
#resnet18模型
def create_model_resnet18(net='resnet18', dataset='cifar10', num_classes=10, device=args.gpuid, drop=0):
    model = ResNet18(num_classes=num_classes)
    model = model.to(device)
    return model
#resnet34模型
def create_model_resnet34(net='resnet34', dataset='cifar10', num_classes=10, device=args.gpuid, drop=0):
    model = ResNet34(num_classes=num_classes)
    model = model.to(device)
    return model
#resnet50模型
def create_model_resnet50(net='resnet50', dataset='cifar10', num_classes=10, device=args.gpuid, drop=0):
    model = ResNet18(num_classes=num_classes)
    model = model.to(device)
    return model
#vgg16模型
def create_model_vgg16(net='vgg16', dataset='cifar10', num_classes=10, device=args.gpuid, drop=0):
    model = VGG16(num_classes=num_classes)
    model = model.to(device)
    return model
#cifarnet模型
def create_model_cifarnet(net='cifarnet', dataset='cifar10', num_classes=10, device=args.gpuid, drop=0):
    model = CifarNet()
    model = model.to(device)
    return model
#创建模型
def create_model(dataset='cifar10', num_classes=10, model_name="resnet18"):
    if model_name == "resnet18":
        model = create_model_resnet18(dataset = dataset, num_classes = num_classes)
    elif model_name == "resnet34":
        model = create_model_resnet34(dataset = dataset, num_classes = num_classes)
    elif model_name == "resnet50":
        model = create_model_resnet50(dataset = dataset, num_classes = num_classes)
    elif model_name == "vgg16":
        model = create_model_vgg16(dataset = dataset, num_classes = num_classes)
    elif model_name == "cifarnet":
        model = create_model_cifarnet(dataset = dataset, num_classes = num_classes)
    model = model.cuda()
    return model
# -----------------------------------------------创建模型--------------------------------------------------




def momentum_update_ema(main_model, ema_model, momentum=0.999, eman=True):
    if eman:
        state_dict_main = main_model.state_dict()
        state_dict_ema = ema_model.state_dict()
        for (k_main, v_main), (k_ema, v_ema) in zip(state_dict_main.items(), state_dict_ema.items()):
            assert k_main == k_ema, "state_dict names are different!"
            assert v_main.shape == v_ema.shape, "state_dict shapes are different!"
            if 'num_batches_tracked' in k_ema:
                v_ema.copy_(v_main)
            else:
                # print("---------------")
                v_ema.copy_(v_ema * momentum + (1. - momentum) * v_main)
    else:
        # print("===================")
        for param_q, param_k in zip(main_model.parameters(), ema_model.parameters()):
            param_k.data = param_k.data * momentum + param_q.data * (1. - momentum)

test_log=open('./check_cifar-10'+'/checkpoint/%s'%(args.dataset)+'_acc.txt','w')  



# -----------------------------------------------创建模型---------------------------------------------------------------
print('| Building net')
main_net = create_model(dataset='cifar10',num_classes= num_classes, model_name="resnet18") #main model
ema_net = create_model(dataset='cifar10',num_classes= num_classes, model_name="resnet18") #ema model
res34_net = create_model(dataset='cifar10',num_classes= num_classes, model_name="resnet34") #resnet50 teacher model
vgg16_net = create_model(dataset='cifar10',num_classes= num_classes, model_name="vgg16") #resnet50 teacher model
cifarnet_net = create_model(dataset='cifar10',num_classes= num_classes, model_name="cifarnet") #cifarnet teacher model







# -----------------------------------------------加载数据集-------------------------------------------------------------
print('| Loading data')
loader = dataloader.cifar_dataloader(args.dataset,batch_size=args.batch_size,num_workers=5,root_dir=args.data_path)

#initializing teacher model
for param, param_m in zip(main_net.parameters(), ema_net.parameters()):
    param_m.data.copy_(param.data)
    param_m.requires_grad = False
ema_net.eval()

cudnn.benchmark = True

# +++++++++++++++++++++++++++++++++++++++++为模型训练定义优化器++++++++++++++++++++++++++++++++++++++++++++
optimizer1 = optim.SGD(main_net.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
optimizer_res34 = optim.SGD(res34_net.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
optimizer_vgg16 = optim.SGD(vgg16_net.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
optimizer_cifarnet = optim.SGD(cifarnet_net.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)

CE = nn.CrossEntropyLoss(reduction='none')
CEloss = nn.CrossEntropyLoss()


# --------------------------------------训练模型---------------------------------------
maxacc=0
for epoch in range(args.num_epochs+1):   
    #-------------------------------------加载学习率-------------------------------------
    lr=args.lr
    lr_res34=args.lr_res34
    lr_vgg16=args.lr_vgg16
    lr_cifarnet=args.lr_cifarnet

    if epoch >= 100:
        lr /= 10      
    for param_group in optimizer1.param_groups:
        param_group['lr'] = lr  
    for param_group in optimizer_res34.param_groups:
        param_group['lr'] = lr_res34
    for param_group in optimizer_vgg16.param_groups:
        param_group['lr'] = lr_vgg16
    for param_group in optimizer_cifarnet.param_groups:
        param_group['lr'] = lr_cifarnet

    test_loader = loader.run('test')
    
    training_trainloader = loader.run('training')
    train_res34(epoch, res34_net,optimizer_res34,training_trainloader)
    train_vgg16(epoch, vgg16_net,optimizer_vgg16,training_trainloader)
    train_cifarnet(epoch, cifarnet_net,optimizer_cifarnet,training_trainloader)

    train(epoch,main_net,ema_net,res34_net,vgg16_net, cifarnet_net,optimizer1, training_trainloader)    
    maxacc=test(epoch,main_net,ema_net,res34_net)