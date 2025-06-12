import lightning as L 
from torch.utils.data import Dataset, DataLoader

class ImageDataModule(L.LightningDataModule):
    def __init__(self, 
                 train_dataset: Dataset,
                 val_dataset: Dataset = None,
                 test_dataset: Dataset = None,
                 train_batch_size: int = 64,
                 predict_batch_size: int = 256
                 ):
        super().__init__()

        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.train_batch_size = train_batch_size
        self.predict_batch_size = predict_batch_size

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            num_workers=1,
            batch_size=self.train_batch_size,
            shuffle=True,
            pin_memory=True,
        )
    
    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.predict_batch_size,
        )
    
    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.predict_batch_size,
        )