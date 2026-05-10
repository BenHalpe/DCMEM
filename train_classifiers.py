"""Train and save the pretrained classifiers needed by cross_coherence eval.

Usage:
    cd DCMEM && python train_classifiers.py [--dataset mnist_svhn|cubicc|all]

Produces:
    pretrained/img_to_digit_clf_svhn.pth
    pretrained/img_to_digit_clf_mnist.pth
    pretrained/img_to_digit_clf_image.pth
"""
import argparse
import os
import torch
from Datasets.dataset_MNIST_SVHN import setup_MNIST_SVHN_loaders
from Datasets.dataset_CUBICC import setup_CUBICC_loaders
from utils.classifier import Clf_MNIST_SVHN, train_Clf_MNIST, Clf_CUBICC, train_Clf_CUBICC

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', choices=['mnist_svhn', 'cubicc', 'all'], default='all')
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--epochs', type=int, default=10)
args = parser.parse_args()

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

os.makedirs('pretrained', exist_ok=True)

if args.dataset in ('mnist_svhn', 'all'):
    data_loaders = setup_MNIST_SVHN_loaders(args.batch_size, sup_frac=1.0, missing='mnist',
                                            root='data/datasets/MNIST_SVHN')

    print("Training SVHN classifier...")
    clf_svhn = train_Clf_MNIST(data_loaders, Clf_MNIST_SVHN(), 'svhn', epochs=args.epochs, device=device)
    torch.save(clf_svhn.state_dict(), 'pretrained/img_to_digit_clf_svhn.pth')
    print("Saved pretrained/img_to_digit_clf_svhn.pth")

    print("Training MNIST classifier...")
    clf_mnist = train_Clf_MNIST(data_loaders, Clf_MNIST_SVHN(), 'mnist', epochs=args.epochs, device=device)
    torch.save(clf_mnist.state_dict(), 'pretrained/img_to_digit_clf_mnist.pth')
    print("Saved pretrained/img_to_digit_clf_mnist.pth")

if args.dataset in ('cubicc', 'all'):
    data_loaders = setup_CUBICC_loaders(args.batch_size, sup_frac=1.0, missing='image',
                                        root='data/datasets/CUBICC')

    print("Training CUBICC image classifier...")
    clf_image = train_Clf_CUBICC(data_loaders, Clf_CUBICC(), epochs=args.epochs, device=device)
    torch.save(clf_image.state_dict(), 'pretrained/img_to_digit_clf_image.pth')
    print("Saved pretrained/img_to_digit_clf_image.pth")
