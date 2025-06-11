import hydra
import torch 
from omegaconf import OmegaConf
from lightning import seed_everything
from utils import build_dataset, build_model

@hydra.main(config_path="configs", config_name="dino.yaml")
def main(args):
    seed_everything(args.seed)
    print(OmegaConf.to_yaml(args))

    train_ds, test_ds, num_classes = build_dataset(args)
    model = build_model(args)


if __name__ == "__main__":
    main()