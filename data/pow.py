from .base import BirdsetBase
class POW(BirdsetBase):
    @property
    def num_classes(self):
        return 48