This is a fork of the [original pil project](https://github.com/jinlinll/pil).

# Perturbation-Induced Linearization: Constructing Unlearnable Data with Solely Linear Classifiers

This repository is the official PyTorch implementation of the paper:
**Perturbation-Induced Linearization: Constructing Unlearnable Data with Solely Linear Classifiers**

Our work has been accepted by ICLR 2026. For more details, please refer to the OpenReview link: https://openreview.net/forum?id=GBSGToE97J

![PIL visualization](./images/PIL_grid.png)
**Samples from PIL constructed CIFAR-10 unlearnable datasets.** We visualize clean images, normalized perturbations and perturbed images (top to bottom).

---

## Requirements

To install dependencies:

```bash
pip install -r requirements.txt
```

> Dataset loading is not limited to CIFAR or SVHN. Standard single-label image-classification datasets exposed by `torchvision.datasets` can be selected by class name. To download datasets, run:
>
> ```bash
> python download_data.py --dataset cifar10 EuroSAT FashionMNIST
> ```
>
> Dataset files are stored under `./data/clean`. Pass `--download` to `main.py` or `evaluate.py` to download a missing dataset during execution instead.

The downloader also accepts a list of datasets in one invocation:

```bash
python download_data.py \
  --dataset cifar10 cifar100 svhn FashionMNIST EMNIST DTD Flowers102 FGVCAircraft EuroSAT \
  --dataset_options '{"EMNIST":{"split":"balanced"}}'
```

For datasets that need additional constructor options, provide them as JSON. For example, EMNIST needs a label split:

```bash
python download_data.py --dataset EMNIST \
  --dataset_options '{"EMNIST":{"split":"balanced"}}'
python main.py --dataset EMNIST \
  --dataset_kwargs '{"split":"balanced"}'
```

Local datasets can use `ImageFolder` without adding dataset-specific code. Use either `root/train/<class>` and `root/test/<class>` directories, or put class directories directly under `root`; the latter is split deterministically into train and test subsets.

Images are converted to RGB, but their resolution is not forced to 32×32. By default, the first training image's size is used as the dataset's target size; override it with `--image_size HEIGHT WIDTH` if needed. Evaluation reuses the saved unlearnable data's dimensions by default. When a dataset has no official train/test split, the default deterministic, class-stratified test fraction is 20% and can be changed with `--test_ratio`.

---

## Training

`main.py` can run the complete generation and training pipeline on several datasets sequentially. The run gets a timestamped folder under `./results`, with a separate log and report for each dataset:

```bash
python main.py \
  --dataset cifar10 cifar100 svhn FashionMNIST EMNIST DTD Flowers102 FGVCAircraft EuroSAT \
  --dataset_kwargs '{"EMNIST":{"split":"balanced"}}' \
  --show_clean_test \
  --output_dir ./results
```

The generated structure is:

```text
results/run_<timestamp>/
  run_config.json
  summary.csv
  summary.json
  comparison.html
  <dataset>/
    run.log
    config.json
    metrics.csv
    metrics.json
    metrics.html
    unlearnable_<dataset>.pt
    summary.json
```

`metrics.csv` records epoch-level training loss, training accuracy, test accuracy, and epoch duration for linear pretraining and victim-model training. `summary.csv` contains the final clean/unlearnable accuracy, percentage-point drop, sample counts, image shape, and timings. The HTML reports use a fixed Plotly layout; `comparison.html` compares final results across datasets. `--show_clean_test` is needed to calculate the clean-to-unlearnable accuracy drop. Failed datasets are recorded in their own folder, and the batch run continues with the remaining datasets before returning a nonzero exit code.

Use `--batch_size` to adjust memory use for large images, and `--save_path` only when you want generated `.pt` files stored outside the timestamped result folder.

To generate the PIL-based unlearnable dataset **and train a victim model on it**, use:

```bash
python main.py \
  --dataset cifar10 \
  --attacked_model resnet18 \
  --pretrain_iter 30 \
  --lr_train 0.003 \
  --attack_iter 30 \
  --eps 0.0314 \
  --alpha 0.00314 \
  --lmd 0.9 \
  --lr_test 0.1 \
  --test_iter 30 \
```

**Explanation of key arguments:**

* `--dataset`: One or more case-insensitive torchvision dataset class names, or `ImageFolder`
* `--dataset_kwargs`: JSON object for extra dataset constructor options
* `--image_size`: Optional output image size; by default the first training image size is inferred
* `--batch_size`: Batch size (default `64`); reduce it for large images or increase it when memory allows
* `--pretrain_iter`, `--lr_train`: Pretraining settings for the linear classifier
* `--attack_iter`, `--eps`, `--alpha`, `--lmd`: Perturbation hyperparameters
* `--attacked_model`: Victim model to attack: `resnet18`, `resnet50`, `vgg19`, `densenet121`, `mobilenetv2`
* `--lr_test`, `--test_iter`: Training settings for the victim model
* `--show_clean_test`: Optionally train the same model on clean data for comparison
* `--save_path`: Optional override for generated perturbation files; by default they are stored in the dataset's result folder

> 📌 **On a single GPU**, generating PIL-based perturbations for the entire CIFAR-10 training set (50,000 images) takes only **\~1 minute**.

---

## Evaluation

To evaluate model robustness on a pre-generated unlearnable dataset:

```bash
python evaluate.py \
  --dataset cifar10 \
  --unlearnable_path ./data/ue/unlearnable_cifar10.pt \
  --model resnet18 \
  --augmentation basic \
  --lr 0.1 \
  --iter 100
```

**Additional options:**

* `--augmentation`: Choose from `none`, `basic`, `rotation`, `perspective`, `grayscale`, `channelshuffle`, `cutout`, `cutmix`, `mixup`
* `--partial_perturb`, `--perturb_ratio`: Mix clean and perturbed data, e.g., `--perturb_ratio 0.3`
* `--AT`, `--AT_eps`: Enable PGD-7 adversarial training

---

## Unlearnable dataset

 **PIL perturbations can be generated very efficiently**. For example, you can generate CIFAR-10 unlearnable dataset in 2 minutes using:

```bash
python main.py --dataset cifar10
```

This will save the perturbed dataset to:

```bash
./data/ue/unlearnable_cifar10.pt
```

---

## Results

The following table shows test accuracy (%) on clean test sets, comparing clean training vs. PIL-generated unlearnable training:

| Model        | SVHN (Clean / PIL) | CIFAR-10 (Clean / PIL) | CIFAR-100 (Clean / PIL) | ImageNet Subset (Clean / PIL) |
| ------------ | ------------------ | ---------------------- | ----------------------- | ----------------------------- |
| ResNet-18    | 95.64 / **15.94**  | 92.11 / **12.77**      | 72.70 / **2.11**        | 66.00 / **2.26**              |
| ResNet-50    | 95.30 / **18.19**  | 89.54 / **20.32**      | 65.90 / **1.18**        | 71.20 / **2.26**              |
| VGG-19       | 95.22 / **9.12**   | 90.61 / **15.22**      | 64.57 / **1.40**        | 36.04 / **1.36**              |
| DenseNet-121 | 95.88 / **11.57**  | 93.51 / **17.70**      | 75.22 / **1.23**        | 76.98 / **3.14**              |
| MobileNet-V2 | 95.95 / **28.48**  | 91.94 / **14.05**      | 70.66 / **0.99**        | 71.26 / **2.20**              |
