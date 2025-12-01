from torch.utils.data import Dataset

class DexterousDataset(Dataset):
    def __init__(self, data_paths):
        self.data_paths = data_paths

    def __len__(self):
        return len(self.data_paths)

    def __getitem__(self, idx):
        # Load file and return tensors
        return {}
