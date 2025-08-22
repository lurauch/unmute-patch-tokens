from .base import BirdsetBase
class SSW(BirdsetBase):
    @property
    def num_classes(self):
        return 81