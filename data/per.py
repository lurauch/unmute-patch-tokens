from .base import BirdsetBase
class PER(BirdsetBase):
    @property
    def num_classes(self):
        return 132