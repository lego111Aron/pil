import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_pil_image
import random
from dataset_loader import get_dataset


def get_free_gpu():
    if not torch.cuda.is_available():
        return "cpu"

    try:
        import pynvml
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        if device_count == 0:
            return "cuda:0"

        max_memory = 0
        best_gpu = 0
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            if memory_info.free > max_memory:
                max_memory = memory_info.free
                best_gpu = i

        return f'cuda:{best_gpu}'

    except (ImportError, RuntimeError):
        return "cuda:0"

class AverageMeter:
    def __init__(self):
        self.sum = 0
        self.count = 0

    def update(self, element):
        self.sum +=element
        self.count += 1

    def get_average(self):
        if self.count == 0:
            return 0
        return self.sum / self.count
    

class TrainingMetrics:
    def __init__(self):
        self.reset()

    def update(self, loss, outputs, labels):
        if labels.dim()>1:
            labels = torch.argmax(labels,dim = 1)
        _, predicted = torch.max(outputs, 1)
        batch_size = labels.size(0)
        self.loss_sum += loss.item() * batch_size
        self.correct += (predicted == labels).sum().item()
        self.count += batch_size

    def get_epoch_stats(self):
        if self.count == 0:
            return 0, 0
        return self.loss_sum / self.count, self.correct / self.count

    def reset(self):
        self.loss_sum = 0.0
        self.correct = 0
        self.count = 0

class TransformedTensorDataset(Dataset):
        def __init__(self, x, y, transform):
            self.x = x
            self.y = y
            self.transform = transform

        def __len__(self):
            return len(self.y)

        def __getitem__(self, index):
            img, label = self.x[index], self.y[index]
            if self.transform:
                img = to_pil_image(img)
                img = self.transform(img)
            return img, label


class TransformedDataset(Dataset):
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        if self.transform:
            image = self.transform(image)
        return image, label


def load_set(path, transform = None):

    unlearnable_data = torch.load(path)
    unlearnable_x = unlearnable_data['data']
    unlearnable_y = unlearnable_data['labels']

    dataset = TransformedTensorDataset(unlearnable_x, unlearnable_y, transform)
    return dataset

class SplitMergeDataset(Dataset):
    def __init__(self, dataset1, dataset2, ratio=1.0, seed=None):
        assert len(dataset1) == len(dataset2), "Both datasets must have the same length"
        assert 0 < ratio < 1, "Ratio must be between 0 and 1"

        self.dataset1 = dataset1
        self.dataset2 = dataset2
        self.total_len = len(dataset1)

        # Optional seed for reproducibility
        if seed is not None:
            random.seed(seed)

        indices = list(range(self.total_len))
        random.shuffle(indices)

        # Split indices based on the given ratio
        split_point = int(ratio * self.total_len)
        self.indices1 = set(indices[:split_point])
        self.indices2 = set(indices[split_point:])

    def __len__(self):
        return self.total_len

    def __getitem__(self, idx):
        if idx in self.indices1:
            img, label = self.dataset1[idx]
            if isinstance(label, int):
                label = torch.tensor(label)
            return img, label
        elif idx in self.indices2:
            img, label = self.dataset2[idx]
            if isinstance(label, int):
                label = torch.tensor(label)
            return img, label
        else:
            raise IndexError(f"Index {idx} is out of valid range")
