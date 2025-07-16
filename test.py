#%%
from datasets import load_dataset


dataset = load_dataset("Chand0320/fsd50k_hf", cache_dir="/mnt/lrauch/datasets/FSD50k")

#%%

dataset["train"][0]

#%%
import torch 
features, labels = torch.load("/home/datasets/326ea5fbcf613b4d100d7570357c5251_eat_large_FSD50K.pth")



#%%

features.keys()

#%%

features["patch_features"][0].shape