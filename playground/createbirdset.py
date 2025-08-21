#!/usr/bin/zsh
#SBATCH --job-name=birdset_64shot
#SBATCH --output=birdset_64shot_%j.log
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:0

source /mnt/home/lrauch/.zshrc
conda activate gadme_v1

python -u - <<'PY'
from datasets import DatasetDict, Dataset, load_dataset
import random
from birdset.datamodule.components.event_mapping import XCEventMapping
import soundfile as sf
import torch
import os, shutil

# ---------------- Conditions & helpers ----------------
class BaseCondition:
    def __call__(self, dataset: Dataset, idx:int , **kwds) -> bool:
        return True

class LenientCondition(BaseCondition):
    def __call__(self, dataset: Dataset, idx: int, **kwds):
        """
        Allows files up to 20s but only if no secondary ebird codes are present.
        """
        file_info = sf.info(dataset[idx]["filepath"])
        if file_info.duration <= 20 and (not dataset[idx]["ebird_code_secondary"]):
            return True

class StrictCondition(BaseCondition):
    def __call__(self, dataset: Dataset, idx: int, **kwds):
        """
        Allows files up to 5s to avoid event detection at sampling.
        """
        file_info = sf.info(dataset[idx]["filepath"])
        if file_info.duration <= 5:
            return True

def one_hot_encode_batch(batch, num_classes):
    label_list = batch["labels"]
    batch_size = len(label_list)
    one_hot = torch.zeros((batch_size, num_classes), dtype=torch.float32)
    for i, label in enumerate(label_list):
        one_hot[i, label] = 1
    return {"labels": one_hot}

def _remove_duplicates(batch: dict):
    """
    Removes samples entirely included in another sample (same recording).
    """
    removable_idx = set()
    num_samples = len(batch["filepath"])
    for b_idx in range(num_samples):
        for other_sample in range(b_idx + 1, num_samples):
            event_one = batch["detected_events"][b_idx]
            event_two = batch["detected_events"][other_sample]
            if event_one[0] < event_two[0] and event_one[1] > event_two[1]:
                removable_idx.add(other_sample)
            elif event_two[0] < event_one[0] and event_two[1] > event_one[1]:
                removable_idx.add(b_idx)

    new_batch = {}
    for key in batch.keys():
        new_batch[key] = []
        for b_idx in range(num_samples):
            if b_idx not in removable_idx:
                new_batch[key].append(batch[key][b_idx])
    return new_batch

def _map_recordings_to_samples(train_split: Dataset, all_labels: set, recording_indices: list):
    """
    Uses XCEventMapping to extract samples; splits into primary and leftover.
    One primary sample per recording is chosen at random.
    """
    mapper = XCEventMapping()
    primary = {label: [] for label in all_labels}
    leftover = {label: [] for label in all_labels}
    for idx in recording_indices:
        mapped_batch = mapper({k: [v] for k, v in train_split[idx].items()})
        mapped_batch = _remove_duplicates(mapped_batch)
        num_samples = len(mapped_batch["filepath"])
        if num_samples == 0:
            continue
        primary_idx = random.randrange(num_samples)
        for i in range(num_samples):
            sample = {k: mapped_batch[k][i] for k in mapped_batch.keys()}
            if i == primary_idx:
                primary[sample["ebird_code"]].append(sample)
            else:
                leftover[sample["ebird_code"]].append(sample)
    return primary, leftover

def create_few_shot_subset(dataset: DatasetDict, few_shot: int=64,
                           data_selection_condition: BaseCondition=LenientCondition(),
                           fill_up: bool=False, random_seed: int=1) -> DatasetDict:
    """
    Creates a few-shot subset from dataset['train'] with at most `few_shot` per label.
    """
    if random_seed is not None:
        print(f"Set random seed to {random_seed}.")
        random.seed(random_seed)

    train_split = dataset["train"]
    num_classes = train_split.features["ebird_code"].num_classes

    print("Applying condition to training data.")
    satisfying_indices = [i for i in range(len(train_split)) if data_selection_condition(train_split, i)]

    print("Mapping satisfying recordings.")
    all_labels = set(train_split["ebird_code"])
    primary_per_label, leftover_per_label = _map_recordings_to_samples(
        train_split, all_labels, satisfying_indices
    )

    print("Selecting samples for subset.")
    selected = []
    unfulfilled = {}
    for label, samples in primary_per_label.items():
        num_primary = len(samples)
        num_leftover = len(leftover_per_label[label])
        if (num_primary + num_leftover) < few_shot:
            selected.extend(samples)
            selected.extend(leftover_per_label[label])
            unfulfilled[label] = few_shot - (num_primary + num_leftover)
        elif num_primary < few_shot:
            selected.extend(samples)
            selected.extend(random.sample(leftover_per_label[label], k=(few_shot - num_primary)))
        else:
            selected.extend(random.sample(samples, few_shot))

    # Build new DatasetDict
    out = DatasetDict({"train": Dataset.from_list(selected), "test": dataset["test_5s"]})

    print("Selecting relevant columns and renaming...", flush=True)
    columns_to_keep = ["filepath", "ebird_code_multilabel", "detected_events", "start_time", "end_time"]
    out = DatasetDict({
        split: out[split].select_columns(columns_to_keep).rename_column("ebird_code_multilabel", "labels")
        for split in out.keys()
    })

    print("Applying one-hot encoding to labels...", flush=True)
    out = out.map(lambda batch: one_hot_encode_batch(batch, num_classes), batched=True)
    return out

# ---------------- Driver ----------------
DATASETS = ["NES", "PER", "POW", "SNE", "SSW", "UHH", "NBP"] # HSN
SHOT = 64
SEED = 1

HF_CACHE = "/mnt/work/lrauch/protopaper/data/hf_cache"   # for load_dataset
SAVE_ROOT = "/mnt/work/lrauch/protopaper/data/hf_cache"

os.makedirs(SAVE_ROOT, exist_ok=True)

for ds_name in DATASETS:
    print(f"\n=== Processing dataset: {ds_name} ===")
    try:
        ds = load_dataset(
            "DBD-research-group/BirdSet", 
            ds_name, 
            num_proc=3, 
            cache_dir=os.path.join(HF_CACHE, ds_name)
            ) 

        num_classes = ds["train"].features["ebird_code"].num_classes
        print(f"{ds_name} has {num_classes} classes.")

        few_shot_ds = create_few_shot_subset(
            ds,
            few_shot=SHOT,
            data_selection_condition=LenientCondition(),
            fill_up=True,
            random_seed=SEED
        )

        target_dir = os.path.join(SAVE_ROOT, ds_name, f"{ds_name}_disk_{SHOT}shot")
        os.makedirs(os.path.dirname(target_dir), exist_ok=True)
        if os.path.exists(target_dir):
            print(f"Target exists, removing: {target_dir}")
            shutil.rmtree(target_dir)

        print(f"Saving to: {target_dir}")
        few_shot_ds.save_to_disk(target_dir)
        print(f"Saved {ds_name} to {target_dir}")
    except Exception as e:
        print(f"Error processing {ds_name}: {e}")
        continue
PY