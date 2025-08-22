from .base import BirdsetBase

class HSN(BirdsetBase):
    @property
    def num_classes(self):
        return 21