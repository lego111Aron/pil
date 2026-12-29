This is a fork of the [original pil project](https://github.com/jinlinll/pil).

# Perturbation-Induced Linearization: Constructing Unlearnable Data with Solely Linear Classifiers

## Requirements

To install dependencies:

```bash
pip install -r requirements.txt
```

## Download the selected datasets

Activate the project environment and run these commands from the repository root. Download all selected datasets in one invocation:

```bash
python download_data.py \
  --dataset cifar10 cifar100 EMNIST FashionMNIST SVHN \
  --dataset_options '{"EMNIST":{"split":"balanced"}}'
```

The files are stored under `./data/clean`.
The downloader uses `--dataset_options`; the training command uses `--dataset_kwargs`. Both pass the EMNIST `balanced` split so the same dataset variant is used in each step.

Images are converted to RGB, but their resolution is not forced to 32×32. By default, the first training image's size is used as the dataset's target size; override it with `--image_size HEIGHT WIDTH` if needed. Evaluation reuses the saved unlearnable data's dimensions by default. When a dataset has no official train/test split, the default deterministic, class-stratified test fraction is 20% and can be changed with `--test_ratio`.

---

## Training

  Run the complete generation and training pipeline on all five datasets sequentially:

```bash
python main.py \
  --dataset cifar10 cifar100 EMNIST FashionMNIST SVHN \
  --dataset_kwargs '{"EMNIST":{"split":"balanced"}}' \
  --batch_size 16 \
  --num_workers 8 \
  --lr_train 0.003 \
  --pretrain_iter 30 \
  --attack_iter 30 \
  --show_clean_test \
  --output_dir ./results
```

The run gets a timestamped folder under `./results`, with a separate log and report for each dataset:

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

Training stops for a dataset when its loss or gradient norm becomes non-finite and records the failing epoch and batch before an optimizer update. Non-finite values in reports are represented as `null` in JSON and empty fields in CSV.

The linear pretraining classifier keeps every input pixel, but scales its flattened input to keep its feature norm comparable across image resolutions. This prevents high-resolution datasets from causing disproportionately large SGD updates; images are not resized by this normalization.

Linear pretraining also applies global gradient-norm clipping with a maximum norm of `1.0` by default when the input has more features than a 32×32 RGB image. Smaller inputs keep the existing unclipped behavior. Override the limit with `--gc_train`; the effective value is recorded in each dataset summary. Training stops before an optimizer update if the loss or gradient norm is non-finite.

Victim models trained on clean and PIL-perturbed data use the same random horizontal-flip augmentation. Training loaders shuffle samples each epoch; perturbation generation keeps a deterministic sample order so saved images remain aligned with their labels and clean counterparts.

Use `--batch_size` to adjust memory use for large images, and `--save_path` only when you want generated `.pt` files stored outside the timestamped result folder. To run only a subset, pass only those dataset names to `--dataset`.

To run ConvNeXt-Tiny on the five selected datasets (excluding Flowers102), use:

```bash
python main.py \
  --dataset cifar10 cifar100 EMNIST FashionMNIST SVHN \
  --dataset_kwargs '{"EMNIST":{"split":"balanced"}}' \
  --attacked_model convnext_tiny \
  --batch_size 16 \
  --num_workers 8 \
  --lr_train 0.003 \
  --pretrain_iter 30 \
  --attack_iter 30 \
  --show_clean_test \
  --output_dir ./results
```

ConvNeXt-Tiny is initialized without pretrained weights. Its minimum input size is 32×32, so 28×28 EMNIST and FashionMNIST images are padded to 32×32 inside the model; larger inputs keep their original resolution.

**Explanation of key arguments:**

* `--dataset`: One or more case-insensitive torchvision dataset class names, or `ImageFolder`
* `--dataset_kwargs`: JSON object for extra dataset constructor options
* `--image_size`: Optional output image size; by default the first training image size is inferred
* `--batch_size`: Batch size (default `64`); reduce it for large images or increase it when memory allows
* `--pretrain_iter`, `--lr_train`: Pretraining settings for the linear classifier
* `--attack_iter`, `--eps`, `--alpha`, `--lmd`: Perturbation hyperparameters
* `--attacked_model`: Victim model to attack: `resnet18`, `resnet50`, `vgg19`, `densenet121`, `mobilenetv2`, `convnext_tiny`
* `--lr_test`, `--test_iter`: Training settings for the victim model
* `--show_clean_test`: Optionally train the same model on clean data for comparison
* `--save_path`: Optional override for generated perturbation files; by default they are stored in the dataset's result folder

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
