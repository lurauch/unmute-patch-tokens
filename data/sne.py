from .base import BirdsetBase
class SNE(BirdsetBase):
    @property
    def num_classes(self):
        return 56