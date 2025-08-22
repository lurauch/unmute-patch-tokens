from .base import BirdsetBase
class NES(BirdsetBase):
    @property
    def num_classes(self):
        return 89