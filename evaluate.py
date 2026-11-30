from models import ConvNeXtTiny, ResNet18, ResNet50, VGG19, DenseNet121, MobileNetV2
from dataset_loader import load_dataset_pair
from tools import load_set, SplitMergeDataset
from trainer import train_model, train_adv_model
from augmentations import cross_entropy, Cutout,CutMix,MixUp
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import argparse
import json

augs = {
        'none':
        transforms.Compose([
            transforms.ToTensor(),
        ]),
        'basic':
            transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]),
        'rotation':
            transforms.Compose([
            transforms.RandomRotation(20),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]),
        'perspective':
            transforms.Compose([
            transforms.RandomPerspective(distortion_scale=0.5, p=0.5, interpolation=3),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]),
        'grayscale':
            transforms.Compose([
            transforms.Grayscale(3),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]),
        'channelshuffle':
            transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x[torch.randperm(x.size(0)), :, :])
        ]),
        'cutout':
            transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(), 
            Cutout(0.25)
        ]),
        'cutmix':
            transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(), 
        ]),
        'mixup':
            transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(), 
        ]),
    }

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate PIL attack.')

    parser.add_argument('--model', default = 'resnet18', type=str, help='attacked model type, ' \
                        'choose `resnet18`, `resnet50`, `vgg19`, `densenet121`, `mobilenetv2`, or `convnext_tiny`.')
    parser.add_argument('--dataset', default='cifar10', type=str,
                        help='Case-insensitive torchvision dataset class name or ImageFolder.')
    parser.add_argument('--data_root', default='./data/clean', type=str,
                        help='Dataset root; ImageFolder expects train/test class folders or class folders directly.')
    parser.add_argument('--dataset_kwargs', default='{}', type=str,
                        help='JSON object with extra constructor options, e.g. \'{"split":"balanced"}\' for EMNIST.')
    parser.add_argument('--download', action='store_true',
                        help='Allow torchvision to download the dataset if it is missing.')
    parser.add_argument('--image_size', nargs=2, type=int, default=None, metavar=('HEIGHT', 'WIDTH'),
                        help='Resize images to this size; by default the first training image size is inferred.')
    parser.add_argument('--test_ratio', default=0.2, type=float,
                        help='Test fraction when the dataset has no official train/test split.')
    parser.add_argument('--split_seed', default=0, type=int,
                        help='Seed used for deterministic splits of datasets without official splits.')
    parser.add_argument('--num_classes', default=None, type=int,
                        help='Optional class-count override for datasets without class metadata.')
    parser.add_argument('--batch_size', default=64, type=int,
                        help='Batch size; reduce it for large images or increase it when memory allows.')
    parser.add_argument('--unlearnable_path', default = './data/ue/unlearnable_cifar10.pt', type=str, help='path to unlearnable datasets.')

    parser.add_argument('--partial_perturb', action='store_true', help='only perturb a proportion of the dataset.')
    parser.add_argument('--perturb_ratio', default=1.0, type=float, help='percentage ([0,1]) of perturbed data.')

    parser.add_argument('--augmentation', default = 'basic', type=str, help=f"augmentations during train, \
                        choose one from {', '.join([f'`{aug_name}`'  for aug_name,_ in augs.items()])}.")

    parser.add_argument('--AT', action='store_true', help='PGD-7 Adversarial training.')
    parser.add_argument('--AT_eps', default=8/255, type=float, help='Adversarial training radius.')

    parser.add_argument('--lr', default = 0.1, type=float, help='learning rate for training the model.')
    parser.add_argument('--iter', default = 100, type = int, help = ' number of iteration used to train the model.')
    parser.add_argument('--gc', default = None, type=int, help='grad clip threshold for training the model.')

    args = parser.parse_args()

    if args.augmentation not in augs.keys():
        raise ValueError(f'No augmentation called {args.augmentation}.')
    
    criterion = nn.CrossEntropyLoss()
    if 'mix' in args.augmentation:
        criterion = cross_entropy

    dataset_kwargs = json.loads(args.dataset_kwargs)
    if not isinstance(dataset_kwargs, dict):
        parser.error('--dataset_kwargs must be a JSON object.')
    unlearnable_set = load_set(path=args.unlearnable_path, transform=augs[args.augmentation])
    image_size = args.image_size or tuple(unlearnable_set.x.shape[-2:])
    clean_train_set, test_set, num_classes = load_dataset_pair(
        name=args.dataset,
        data_root=args.data_root,
        train_transform=augs[args.augmentation],
        test_transform=transforms.ToTensor(),
        download=args.download,
        dataset_kwargs=dataset_kwargs,
        image_size=image_size,
        test_ratio=args.test_ratio,
        split_seed=args.split_seed,
        num_classes=args.num_classes,
    )
    train_set = unlearnable_set
    if args.partial_perturb:
        train_set = SplitMergeDataset(unlearnable_set, clean_train_set, args.perturb_ratio)

    if args.augmentation == 'cutmix':
        train_set = CutMix(train_set, num_class=num_classes)
    elif args.augmentation == 'mixup':
        train_set = MixUp(train_set, num_class=num_classes)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              pin_memory=True, num_workers=8)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                             pin_memory=True, num_workers=8)
    model_map = {
        'resnet18': ResNet18,
        'resnet50': ResNet50,
        'vgg19': VGG19,
        'densenet121': DenseNet121,
        'mobilenetv2': MobileNetV2,
        'convnext_tiny': ConvNeXtTiny,
    }
    model = model_map[args.model](num_classes=num_classes)
    if args.AT :
        r = 8
        train_adv_model(model=model,
                    train_loader=train_loader,
                    test_loader=test_loader, 
                    num_epochs=args.iter,
                    learning_rate=args.lr,
                    grad_clip=args.gc,
                    criterion = criterion,
                    epsilon= args.AT_eps,
                    alpha= args.AT_eps/4,
                    num_steps=7)
    else:
        train_model(model=model,
                    train_loader=train_loader,
                    test_loader=test_loader, 
                    num_epochs=args.iter,
                    learning_rate=args.lr,
                    grad_clip=args.gc,
                    criterion = criterion)
    


