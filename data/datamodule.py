import lightning as L 
from torch.utils.data import Dataset, DataLoader

class DataModule(L.LightningDataModule):
    def __init__(self, 
                 train_dataset: Dataset,
                 val_dataset: Dataset = None,
                 test_dataset: Dataset = None,
                 train_batch_size: int = 64,
                 predict_batch_size: int = 256,
                 num_workers: int = 8,
                 pin_memory: bool = False,
                 persistent_workers: bool = False
                 ):
        super().__init__()

        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.train_batch_size = train_batch_size
        self.predict_batch_size = predict_batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            num_workers=self.num_workers,
            batch_size=self.train_batch_size,
            shuffle=True,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
        )
    
    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.predict_batch_size,
            num_workers=self.num_workers,
            persistent_workers=self.persistent_workers,
            pin_memory=self.pin_memory,
        )
    
    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.predict_batch_size,
            num_workers=self.num_workers,
            persistent_workers=self.persistent_workers,
            pin_memory=self.pin_memory,
        )