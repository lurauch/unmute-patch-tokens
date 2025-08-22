from .base import BirdsetBase
class NBP(BirdsetBase):
    @property
    def num_classes(self):
        return 51