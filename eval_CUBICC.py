import argparse
import torch
from torchvision.utils import save_image
import os

from Datasets.dataset_CUBICC import setup_CUBICC_loaders, get_8_CUBICC_samples, get_some_CUBICC_samples
from Models.mvae_CUBICC import MVAE_CUBICC
from utils.classifier import Clf_CUBICC
from utils.test_fuctions_CUBICC import cross_coherence, train_clf_lr, linear_latent_classification, calculate_fid_routine
from utils.test_fuctions_utils import clustering


def run_eval(vae, data_loaders, clf, out_dir, args):
    os.makedirs(os.path.join(out_dir, 'img'), exist_ok=True)

    with torch.no_grad():
        test_selected_samples = get_8_CUBICC_samples(
            data_loaders['test'].dataset,
            num_testing_images=len(data_loaders['test'].dataset),
            device=args.device)
        image, sentence = test_selected_samples[0], test_selected_samples[1]

        cg_imgs = vae.self_and_cross_modal_generation(image, sentence, 1, 8, 2)
        save_image(cg_imgs[0][0], os.path.join(out_dir, 'img/recon_image.png'))
        save_image(cg_imgs[0][1], os.path.join(out_dir, 'img/image_sentence.png'))
        save_image(cg_imgs[1][0], os.path.join(out_dir, 'img/sentence_image.png'))
        save_image(cg_imgs[1][1], os.path.join(out_dir, 'img/recon_sentence.png'))

        cg_imgs = vae.self_and_cross_modal_generation_spec(image, sentence, 5, 8, 2)
        save_image(cg_imgs[0][0], os.path.join(out_dir, 'img/gen_recon_image.png'))
        save_image(cg_imgs[0][1], os.path.join(out_dir, 'img/gen_image_sentence.png'))
        save_image(cg_imgs[1][0], os.path.join(out_dir, 'img/gen_sentence_image.png'))
        save_image(cg_imgs[1][1], os.path.join(out_dir, 'img/gen_recon_sentence.png'))

        test_selected_samples = get_some_CUBICC_samples(
            data_loaders['test'].dataset,
            len(data_loaders['test'].dataset), 16,
            device=args.device)
        image, sentence = test_selected_samples[0], test_selected_samples[1]

        cg_imgs = vae.self_and_cross_modal_generation(image, sentence, 1, 16, 2)
        save_image(cg_imgs[0][0], os.path.join(out_dir, 'img/Appendix_recon_image.png'))
        save_image(cg_imgs[0][1], os.path.join(out_dir, 'img/Appendix_image_sentence.png'))
        save_image(cg_imgs[1][0], os.path.join(out_dir, 'img/Appendix_sentence_image.png'))
        save_image(cg_imgs[1][1], os.path.join(out_dir, 'img/Appendix_recon_sentence.png'))

        cg_imgs = vae.self_and_cross_modal_generation_spec(image, sentence, 5, 16, 2)
        save_image(cg_imgs[0][0], os.path.join(out_dir, 'img/Appendix_gen_recon_image.png'))
        save_image(cg_imgs[0][1], os.path.join(out_dir, 'img/Appendix_gen_image_sentence.png'))
        save_image(cg_imgs[1][0], os.path.join(out_dir, 'img/Appendix_gen_sentence_image.png'))
        save_image(cg_imgs[1][1], os.path.join(out_dir, 'img/Appendix_gen_recon_sentence.png'))

        vae.tsne_plot(data_loaders['test'], out_dir, n=8)

    cors = cross_coherence(clf, data_loaders['test'], vae, args.device)
    for i in range(2):
        print("Conditional_coherence_m%dxm0: %.3f" % (i, cors[i]))

    clf_lr = train_clf_lr(data_loaders, vae, args.missing, args.device, n=8)
    accuracies_lc = linear_latent_classification(data_loaders['test'], vae, clf_lr, args.device, n=8)
    for key in accuracies_lc:
        print("Latent classify acc " + str(key) + ": " + str(accuracies_lc[key]))

    accuracies = clustering(data_loaders['test'], vae, n=8)
    for key in accuracies:
        print(str(key) + ' latent clustering ACC = {:6f} NMI = {:6f} ARI = {:6f} Purity = {:6f}'.format(
            accuracies[key][0], accuracies[key][1], accuracies[key][2], accuracies[key][3]))

    calculate_fid_routine(data_loaders['test'], vae, 'data',
                          os.path.join(out_dir, 'fid'),
                          'data/pt_inception-2015-12-05-6726825d.pth',
                          10000, args.device)


def main(args):
    data_loaders = setup_CUBICC_loaders(args.batch_size,
                                        sup_frac=args.sup_frac,
                                        missing=args.missing,
                                        root='data/datasets/CUBICC')

    if args.sup_frac != 1.0:
        pseudo_samples_a, pseudo_samples_b, _ = next(iter(data_loaders['unsup']))
    else:
        pseudo_samples_a, pseudo_samples_b, _ = next(iter(data_loaders['sup']))

    vae = MVAE_CUBICC(args, pseudo_samples_a=pseudo_samples_a.to(args.device),
                            pseudo_samples_b=pseudo_samples_b.to(args.device))

    vae.load_state_dict(torch.load(args.checkpoint, map_location=args.device), strict=False)
    vae.eval()

    print("Loaded checkpoint: %s" % args.checkpoint)
    print("null_img_a norm: %.4f, null_img_b norm: %.4f" % (
        vae.null_img_a.norm().item(), vae.null_img_b.norm().item()))

    clf = Clf_CUBICC()
    clf.load_state_dict(torch.load("pretrained/img_to_digit_clf_image.pth", map_location=args.device), strict=False)

    for ws_a in args.ws_a_values:
        for ws_b in args.ws_b_values:
            print("\n========== ws_a=%.2f  ws_b=%.2f ==========" % (ws_a, ws_b))
            vae.cfg_enabled = (ws_a > 0) or (ws_b > 0)
            vae.ws_a = ws_a
            vae.ws_b = ws_b

            out_dir = os.path.join(args.out_dir, "ws_a_%.2f__ws_b_%.2f" % (ws_a, ws_b))
            run_eval(vae, data_loaders, clf, out_dir, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model.rar')
    parser.add_argument('--ws_a_values', type=float, nargs='+', default=[0, 0.5, 1.0, 2.0],
                        help='CFG ws values for image source (feature-space CFG)')
    parser.add_argument('--ws_b_values', type=float, nargs='+', default=[0, 0.5, 1.0, 1.5],
                        help='CFG ws values for caption source (logit-space CFG)')
    parser.add_argument('--out_dir', type=str, default='data/eval_cfg_cubicc', help='Output directory')
    parser.add_argument('--cuda', type=bool, default=True)
    parser.add_argument('-sup', '--sup-frac', type=float, default=1)
    parser.add_argument('--missing', type=str, default='image')
    parser.add_argument('-zd', '--z_dim', type=int, default=48)
    parser.add_argument('-wd', '--w_dim', type=int, default=16)
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('-lr', '--learning_rate', type=float, default=1e-4)
    parser.add_argument('-bs', '--batch_size', type=int, default=16)
    parser.add_argument('--cfg_dropout_a', type=float, default=0.1)
    parser.add_argument('--cfg_dropout_b', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=0)

    args = parser.parse_args()
    args.device = torch.device("cuda:0" if args.cuda else "cpu")
    args.a_name = 'Image'
    args.b_name = 'Caption'
    main(args)
