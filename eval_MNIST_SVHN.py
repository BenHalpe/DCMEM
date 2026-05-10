import argparse
import torch
from torchvision.utils import save_image
import numpy as np
import os
import sys

from Datasets.dataset_MNIST_SVHN import setup_MNIST_SVHN_loaders, get_10_mnist_svhn_samples, get_some_mnist_svhn_samples
from Models.mvae_MNIST_SVHN import MVAE_MNIST_SVHN
from utils.classifier import Clf_MNIST_SVHN
from utils.test_fuctions_MNIST_SVHN import cross_coherence, train_clf_lr, linear_latent_classification, calculate_fid_routine
from utils.test_fuctions_utils import clustering


def run_eval(vae, data_loaders, clfs, out_dir, args):
    os.makedirs(os.path.join(out_dir, 'img'), exist_ok=True)

    with torch.no_grad():
        test_selected_samples = get_10_mnist_svhn_samples(
            data_loaders['test'].dataset,
            num_testing_images=len(data_loaders['test'].dataset),
            device=args.device)
        svhn, mnist = test_selected_samples[0], test_selected_samples[1]

        cg_imgs = vae.self_and_cross_modal_generation(svhn, mnist, 1, 10, -1)
        save_image(cg_imgs[0][0], os.path.join(out_dir, 'img/recon_svhn.png'))
        save_image(cg_imgs[0][1], os.path.join(out_dir, 'img/svhn_mnist.png'))
        save_image(cg_imgs[1][0], os.path.join(out_dir, 'img/mnist_svhn.png'))
        save_image(cg_imgs[1][1], os.path.join(out_dir, 'img/recon_mnist.png'))

        cg_imgs = vae.self_and_cross_modal_generation_spec(svhn, mnist, 5, 10, -1)
        save_image(cg_imgs[0][0], os.path.join(out_dir, 'img/gen_recon_svhn.png'))
        save_image(cg_imgs[0][1], os.path.join(out_dir, 'img/gen_svhn_mnist.png'))
        save_image(cg_imgs[1][0], os.path.join(out_dir, 'img/gen_mnist_svhn.png'))
        save_image(cg_imgs[1][1], os.path.join(out_dir, 'img/gen_recon_mnist.png'))

        test_selected_samples = get_some_mnist_svhn_samples(
            data_loaders['test'].dataset,
            len(data_loaders['test'].dataset), 128,
            device=args.device)
        svhn, mnist = test_selected_samples[0], test_selected_samples[1]

        cg_imgs = vae.self_and_cross_modal_generation(svhn, mnist, 1, 8, -1)
        save_image(cg_imgs[0][0], os.path.join(out_dir, 'img/Appendix_recon_svhn.png'))
        save_image(cg_imgs[0][1], os.path.join(out_dir, 'img/Appendix_svhn_mnist.png'))
        save_image(cg_imgs[1][0], os.path.join(out_dir, 'img/Appendix_mnist_svhn.png'))
        save_image(cg_imgs[1][1], os.path.join(out_dir, 'img/Appendix_recon_mnist.png'))

        cg_imgs = vae.self_and_cross_modal_generation_spec(svhn, mnist, 5, 8, -1)
        save_image(cg_imgs[0][0], os.path.join(out_dir, 'img/Appendix_gen_recon_svhn.png'))
        save_image(cg_imgs[0][1], os.path.join(out_dir, 'img/Appendix_gen_svhn_mnist.png'))
        save_image(cg_imgs[1][0], os.path.join(out_dir, 'img/Appendix_gen_mnist_svhn.png'))
        save_image(cg_imgs[1][1], os.path.join(out_dir, 'img/Appendix_gen_recon_mnist.png'))

        vae.tsne_plot(data_loaders['test'], out_dir, n=10)

    cors = cross_coherence(clfs, data_loaders['test'], vae, args.device)
    for i in range(2):
        for j in range(2):
            print("Coherence_m%dxm%d: %.3f" % (i, j, cors[i][j]))

    clf_lr = train_clf_lr(data_loaders, vae, args.missing, args.device)
    accuracies_lc = linear_latent_classification(data_loaders['test'], vae, clf_lr, args.device)
    for key in accuracies_lc:
        print("Latent classify acc " + str(key) + ": " + str(accuracies_lc[key]))

    accuracies = clustering(data_loaders['test'], vae, n=10)
    for key in accuracies:
        print(str(key) + ' latent clustering ACC = {:6f} NMI = {:6f} ARI = {:6f} Purity = {:6f}'.format(
            accuracies[key][0], accuracies[key][1], accuracies[key][2], accuracies[key][3]))

    calculate_fid_routine(data_loaders['test'], vae, 'data',
                          os.path.join(out_dir, 'fid'),
                          'data/pt_inception-2015-12-05-6726825d.pth',
                          10000, args.device)


def main(args):
    data_loaders = setup_MNIST_SVHN_loaders(args.batch_size,
                                            sup_frac=args.sup_frac,
                                            missing=args.missing,
                                            root='data/datasets/MNIST_SVHN')

    if args.sup_frac != 1.0:
        pseudo_samples_a, pseudo_samples_b, _ = next(iter(data_loaders['unsup']))
    else:
        pseudo_samples_a, pseudo_samples_b, _ = next(iter(data_loaders['sup']))

    vae = MVAE_MNIST_SVHN(args, pseudo_samples_a=pseudo_samples_a.to(args.device),
                                pseudo_samples_b=pseudo_samples_b.to(args.device))

    vae.load_state_dict(torch.load(args.checkpoint, map_location=args.device), strict=False)
    vae.eval()

    print("Loaded checkpoint: %s" % args.checkpoint)
    print("null_img_a norm: %.4f, null_img_b norm: %.4f" % (
        vae.null_img_a.norm().item(), vae.null_img_b.norm().item()))

    clfs = [Clf_MNIST_SVHN() for _ in range(2)]
    clfs[0].load_state_dict(torch.load("pretrained/img_to_digit_clf_svhn.pth", map_location=args.device), strict=False)
    clfs[1].load_state_dict(torch.load("pretrained/img_to_digit_clf_mnist.pth", map_location=args.device), strict=False)

    for ws_a in args.ws_a_values:
        for ws_b in args.ws_b_values:
            print("\n========== ws_a=%.2f  ws_b=%.2f ==========" % (ws_a, ws_b))
            vae.cfg_enabled = (ws_a > 0) or (ws_b > 0)
            vae.ws_a = ws_a
            vae.ws_b = ws_b

            out_dir = os.path.join(args.out_dir, "ws_a_%.2f__ws_b_%.2f" % (ws_a, ws_b))
            run_eval(vae, data_loaders, clfs, out_dir, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model.rar')
    parser.add_argument('--ws_a_values', type=float, nargs='+', default=[0, 0.5, 1.0, 2.0],
                        help='CFG ws values for SVHN source (a_to_b, a_to_a)')
    parser.add_argument('--ws_b_values', type=float, nargs='+', default=[0, 0.5, 1.0, 2.0],
                        help='CFG ws values for MNIST source (b_to_a, b_to_b)')
    parser.add_argument('--out_dir', type=str, default='data/eval_cfg', help='Output directory')
    parser.add_argument('--cuda', type=bool, default=True)
    parser.add_argument('-sup', '--sup-frac', type=float, default=1)
    parser.add_argument('--missing', type=str, default='mnist')
    parser.add_argument('-zd', '--z_dim', type=int, default=32)
    parser.add_argument('-wd', '--w_dim', type=int, default=32)
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('-lr', '--learning_rate', type=float, default=5e-4)
    parser.add_argument('-bs', '--batch_size', type=int, default=64)
    parser.add_argument('--cfg_dropout_a', type=float, default=0.1)
    parser.add_argument('--cfg_dropout_b', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=0)

    args = parser.parse_args()
    args.device = torch.device("cuda:0" if args.cuda else "cpu")
    args.a_name = 'SVHN'
    args.b_name = 'MNIST'
    main(args)
