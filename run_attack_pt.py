import torch
import torchvision.datasets as datasets
import torch.utils.data as data
import torchvision.transforms as transforms
import numpy as np
import argparse
import copy
import time
import sys
import random
import torchvision
from skimage.segmentation import slic


def PGDL0(model, real, label, pgd_val):

    parser = argparse.ArgumentParser(description='Define hyperparameters.')
    parser.add_argument('--dataset', type=str, default='cifar10', help='cifar10, mnist')
    parser.add_argument('--attack', type=str, default='PGD', help='PGD, CS')
    parser.add_argument('--path_results', type=str, default='none')
    parser.add_argument('--n_examples', type=int, default=50)
    parser.add_argument('--data_dir', type=str, default='./data')

    hps = parser.parse_args()


    real = copy.deepcopy(real.permute(0, 2, 3, 1).cpu().numpy())
    label = label.cpu().numpy()

    if hps.attack == 'PGD':
        import pgd_attacks_pt

        args = {'type_attack': 'L0+Linf',
                'n_restarts': 5,
                'num_steps': 100,
                'step_size': 120000.0 / 255.0,
                'kappa': -1,
                'epsilon': 0.05,
                'sparsity': pgd_val}

        start_time = time.time()
        attack = pgd_attacks_pt.PGDattack(model, args)
        adv, pgd_adv_acc = attack.perturb(real, label)
        adv = torch.from_numpy(adv).permute(0, 3, 1, 2).cuda()
        running_time = time.time() - start_time
        logits = model(adv)
        pre = torch.argmax(logits, 1)
        print('The prediction and true label are : ', pre.item(), label.item())
        if pre.item() == label.item():
            print('Attack Failed !')
        
        return adv

        
