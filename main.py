import hydra
import torch 
from omegaconf import OmegaConf
from lightning import seed_everything



@hydra.main(config_path="configs", config_name="image.yaml")
def main(args):
    seed_everything(args.seed)
    print(OmegaConf.to_yaml(args))
    