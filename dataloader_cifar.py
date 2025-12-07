from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import random
import numpy as np
from PIL import Image
import json
import os
from PIL import ImageFilter
import random
import torch
from torchnet.meter import AUCMeter
import torch.utils.data as data
from autoaugment import CIFAR10Policy, ImageNetPolicy, SVHNPolicy

class GaussianBlur(object):
    """Gaussian blur augmentation in SimCLR https://arxiv.org/abs/2002.05709"""

    def __init__(self, sigma=[.1, 2.]):
        self.sigma = sigma

    def __call__(self, x):
        sigma = random.uniform(self.sigma[0], self.sigma[1])
        x = x.filter(ImageFilter.GaussianBlur(radius=sigma))
        return x
            
def unpickle(file):
    import _pickle as cPickle
    with open(file, 'rb') as fo:
        dict = cPickle.load(fo, encoding='latin1')
    return dict


# from randaugment import RandAugmentMC
class cifar_dataset(Dataset): 
    def __init__(self, dataset, root_dir, transform, mode): 
        
        # self.r = r # noise ratio
        self.transform = transform
        self.mode = mode  
        # self.transition = {0:0,2:0,4:7,7:7,1:1,9:1,3:5,5:3,6:6,8:8} # class transition for asymmetric noise

        mean_10 = (0.4914, 0.4822, 0.4465)
        std_10 = (0.2023, 0.1994, 0.2010)#(0.2471, 0.2435, 0.2616)

        mean_100=(0.507, 0.487, 0.441)
        std_100= (0.267, 0.256, 0.276)

        if dataset=='cifar10':
           mean=mean_10
           std=std_10
        else:
           mean=mean_100
           std=std_100
        #基于transform参数设定具体的数据增强策略
        self.transform_aug = transforms.Compose([
           transforms.RandomCrop(32, padding=4),
           transforms.RandomHorizontalFlip(),
           CIFAR10Policy(),
           transforms.ToTensor(),
        #    transforms.Normalize((0.4914, 0.4822, 0.4465),(0.2023, 0.1994, 0.2010))
           ])         
        self.transform_strong = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            # transforms.Normalize(mean=mean, std=std)
            ])

        self.transform_weak = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            # transforms.Normalize(mean=mean, std=std)
            ])
        #根据mode选择下载train还是test data
        if self.mode=='test':
            if dataset=='cifar10':                
                test_dic = unpickle('%s/test_batch'%root_dir)
                self.test_data = test_dic['data']
                self.test_data = self.test_data.reshape((10000, 3, 32, 32))
                self.test_data = self.test_data.transpose((0, 2, 3, 1))  
                self.test_label = test_dic['labels']
            elif dataset=='cifar100':
                test_dic = unpickle('%s/test'%root_dir)
                self.test_data = test_dic['data']
                self.test_data = self.test_data.reshape((10000, 3, 32, 32))
                self.test_data = self.test_data.transpose((0, 2, 3, 1))  
                self.test_label = test_dic['fine_labels']                            
        else:    
            train_data=[]
            train_label=[]
            if dataset=='cifar10': 
                for n in range(1,6):
                    dpath = '%s/data_batch_%d'%(root_dir,n)
                    data_dic = unpickle(dpath)
                    train_data.append(data_dic['data'])
                    train_label = train_label+data_dic['labels']
                train_data = np.concatenate(train_data)
            elif dataset=='cifar100':    
                train_dic = unpickle('%s/train'%root_dir)
                train_data = train_dic['data']
                train_label = train_dic['fine_labels']
            train_data = train_data.reshape((50000, 3, 32, 32))
            train_data = train_data.transpose((0, 2, 3, 1))
            
            #根据mode[all, labeled, unlabeled]，决定数据，如果是all，则将整个train dataset打包成dataset，传给dataloader，如果是labeled或unlabeled，则先进行data sample，然后再打包成dataloader
            if self.mode == 'training':
                self.train_data = train_data
                self.train_label = train_label
    #自动调用__getitem__()函数，然会经过数据增强的图片
    def __getitem__(self, index):
        if self.mode=='training':
            img, target = self.train_data[index], self.train_label[index]
            img = Image.fromarray(img)
            img = self.transform(img)#(img)            
            return img, target, index #返回image，given label，index       
        elif self.mode=='test':
            img, target = self.test_data[index], self.test_label[index]
            img = Image.fromarray(img)
            img = self.transform(img)            
            return img, target #返回image，true label
           
    def __len__(self):
        if self.mode!='test':
            return len(self.train_data)
        else:
            return len(self.test_data)         
        
        
class cifar_dataloader():  
    def __init__(self, dataset, batch_size, num_workers, root_dir):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.root_dir = root_dir
        #根据cifar数据类型设定不同的数据增强策略，对于warmup\train\test使用不同的策略
        if self.dataset=='cifar10':
            self.transform_train = transforms.Compose([
                    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.4),
                    transforms.RandomCrop(32, padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomAffine(degrees=15.,
                                        translate=(0.1, 0.1),
                                        scale=(2. / 3, 3. / 2),
                                        shear=(-0.1, 0.1, -0.1, 0.1)),
                    transforms.ToTensor(),
                    # transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
                ]) 
            self.transform_test = transforms.Compose([
                    transforms.ToTensor(),
                    # transforms.Normalize((0.4914, 0.4822, 0.4465),(0.2023, 0.1994, 0.2010)),
                ])    

        elif self.dataset=='cifar100':    
            self.transform_train = transforms.Compose([
                    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.4),
                    transforms.RandomCrop(32, padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomAffine(degrees=15.,
                                        translate=(0.1, 0.1),
                                        scale=(2. / 3, 3. / 2),
                                        shear=(-0.1, 0.1, -0.1, 0.1)),
                    transforms.ToTensor(),
                    # transforms.Normalize((0.507, 0.487, 0.441), (0.267, 0.256, 0.276)),
                ]) 
            self.transform_test = transforms.Compose([
                    transforms.ToTensor(),
                    # transforms.Normalize((0.507, 0.487, 0.441), (0.267, 0.256, 0.276)),
                ])   

    #根据mode类型[warmup, train, eval_train, test]，创建不同的dataset，包括传给dataset类不同的transform操作
    def run(self,mode,pred=[],prob=[]):
        if mode=='training':
            all_dataset = cifar_dataset(dataset=self.dataset, root_dir=self.root_dir, transform=self.transform_train, mode="training") #返回所有train data               
            trainloader = DataLoader(
                dataset=all_dataset, 
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers)             
            return trainloader
        
        elif mode=='test':
            test_dataset = cifar_dataset(dataset=self.dataset, root_dir=self.root_dir, transform=self.transform_test, mode='test')      
            test_loader = DataLoader(
                dataset=test_dataset, 
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers)          
            return test_loader
