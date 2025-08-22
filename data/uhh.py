from .base import BirdsetBase
class UHH(BirdsetBase):
    @property
    def num_classes(self):
        return 27