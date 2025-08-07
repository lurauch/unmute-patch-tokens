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

#%%

import optuna

#%%

optuna.integration.mlflow.MLflowCallback()

#%%

import mlflow

mlflow.set_tracking_uri("sqlite:///test.db")

for exp in mlflow.search_experiments():
    if exp.name.startswith("trial_") and exp.name.endswith("_desed_eat_base"):
        mlflow.delete_experiment(exp.experiment_id)

#%%

import mlflow

mlflow.set_tracking_uri("sqlite:///test.db")

# Delete the problematic experiment
for exp in mlflow.search_experiments(view_type=mlflow.entities.ViewType.ALL):
    if exp.name == "hyperopt_desed_eat_base":
        print(exp)
        mlflow.delete_experiment(exp.experiment_id)
        print(f"Deleted experiment: {exp.name}")


#%%

# inspect_mlflow.py
import mlflow
import sqlite3

def inspect_mlflow_db(db_path="test.db"):
    """Inspect what's in your MLflow database."""
    
    # MLflow view
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    experiments = mlflow.search_experiments()
    
    print("=== MLflow Experiments ===")
    for exp in experiments:
        print(f"  {exp.name} (ID: {exp.experiment_id}, Stage: {exp.lifecycle_stage})")
    
    # Direct SQLite view
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("SELECT experiment_id, name, lifecycle_stage FROM experiments")
    all_experiments = cursor.fetchall()
    
    print("\n=== All Database Entries ===")
    for exp_id, name, stage in all_experiments:
        print(f"  {name} (ID: {exp_id}, Stage: {stage})")
    
    conn.close()
#%%

inspect_mlflow_db()

#%%
#clean up 

import mlflow
import sqlite3

def clean_deleted_experiments(db_path="test.db"):
    """Actually remove deleted experiments from the database."""
    
    # Connect to the SQLite database
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Find deleted experiments
    cursor.execute("""
        SELECT experiment_id, name, lifecycle_stage 
        FROM experiments 
        WHERE lifecycle_stage = 'deleted'
    """)
    
    deleted_experiments = cursor.fetchall()
    print(f"Found {len(deleted_experiments)} deleted experiments:")
    
    for exp_id, name, stage in deleted_experiments:
        print(f"  - {name} (ID: {exp_id}, Stage: {stage})")
    
    if deleted_experiments:
        # Remove deleted experiments and their runs
        for exp_id, name, stage in deleted_experiments:
            print(f"Removing deleted experiment: {name}")
            
            # Delete runs first (foreign key constraint)
            cursor.execute("DELETE FROM runs WHERE experiment_id = ?", (exp_id,))
            
            # Delete experiment
            cursor.execute("DELETE FROM experiments WHERE experiment_id = ?", (exp_id,))
        
        conn.commit()
        print(f"Removed {len(deleted_experiments)} deleted experiments")
    else:
        print("No deleted experiments found")
    
    conn.close()

#%%
clean_deleted_experiments()



#%%


# feature extractor with subsets 


@torch.no_grad()
def _extract_features(self, model, dataset, batch_size, num_workers, device, feature_map):
    # Create temporary directory for intermediate saves
    save_every = 100
    temp_dir = os.path.join(os.path.dirname(self.cache_file), 'temp_features')
    os.makedirs(temp_dir, exist_ok=True)

    print('Extracting features from model')
    model.eval()
    model.to(device)

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    cls_features = []
    patch_features = []
    labels = []
    
    for batch_idx, batch in tqdm(enumerate(tqdm(dataloader, desc="Extracting features"))):
        if isinstance(batch[0], dict):
            # BEATs, processing in model
            audio_data = {
                'waveform': batch[0]['waveform'].to(device),
                'padding_mask': batch[0]['padding_mask'].to(device)
            }
            images = audio_data  
        else:
            # all others
            images = batch[0].to(device) # [batch_size, 3, 224, 224] for audio: [batch_size, 1, 1024, 128]            

        if feature_map: 
            if "dinov2" in self.name:
                features = model.get_intermediate_layers(images, n=1, reshape=True, return_class_token=True, norm=True)[0]
                cls_token = features[1] # [batch_size, hidden_dim]
                patch_tokens = features[0] # [batch_size, hidden_dim, patch_h, patch_w]
            elif "imae" in self.name:
                features = model.forward_features(images)     
                features_normed = model.norm(features)               
                cls_token = features_normed[:, 0]                   
                patch_tokens = features_normed[:, 1:] # [batch_size, h*w, hidden_dim]
                # align with dino features (taken from dino repo), normal reshape problem with last batch
                B, _, H, W = images.shape
                ps = model.patch_embed.patch_size[0]  # typically 16
                H_ps, W_ps = H // ps, W // ps
                patch_tokens = patch_tokens.reshape(B, H_ps, W_ps, -1).permute(0, 3, 1, 2).contiguous() # [batch_size, hidden_dim, 14, 14]  
            elif "capi" in self.name: 
                global_token, _, patch_tokens = model(images)
                cls_token = global_token
                patch_tokens = patch_tokens.permute(0,3,1,2) # [batch_size, hidden_dim, 16, 16]
            elif "eat_base" in self.name or "eat_large" in self.name or "sslam" in self.name:
                features = model.extract_features(images) #normalization etc. is done in the model
                cls_token = features[:,0]
                patch_tokens = features[:,1:]
                B, _, T, F = images.shape
                ps = model.model.local_encoder.proj.kernel_size[0]
                H_ps, W_ps = T // ps, F // ps #TODO CHECK!
                patch_tokens = patch_tokens.reshape(B, H_ps, W_ps, -1).permute(0, 3, 1, 2).contiguous() #batch, hidden_dim, 64, 8
            elif "amae" in self.name: 
                features = model.forward_features(images)
                cls_token = features[:,0]
                patch_tokens = features[:,1:]
                B, _, T, F = images.shape
                ps = model.patch_embed.proj.kernel_size[0]
                H_ps, W_ps = T // ps, F // ps #TODO CHECK!
                patch_tokens = patch_tokens.reshape(B, H_ps, W_ps, -1).permute(0, 3, 1, 2).contiguous() #batch, hidden_dim, 64, 8
            elif "beats" in self.name: 
                wav = images['waveform']
                padding_mask = images["padding_mask"]

                features, _ = model.extract_features(wav, padding_mask=padding_mask)

                cls_token = features.mean(dim=1)
                patch_size = model.patch_embedding.kernel_size[0]  #16x16
                
                # BEATs internal mel-spec: 128 mel bins, with 10ms frame shift
                # For 10s audio (160k samples at 16kHz) -> ~1000 time frames
                # Calculate actual dimensions from the features
                B, seq_len, D = features.shape
                
                # Mel-spectrogram dimensions after patch embedding
                # We need to figure out H_patches and W_patches
                mel_freq_bins = 128  # Fixed in BEATs
                
                # Estimate time frames from sequence length and patch size
                # seq_len = (time_patches * freq_patches)
                freq_patches = mel_freq_bins // patch_size  # 128 // 16 = 8
                time_patches = seq_len // freq_patches
                
                # Reshape features back to spatial layout
                patch_tokens = features.reshape(B, time_patches, freq_patches, D)
                patch_tokens = patch_tokens.permute(0, 3, 1, 2).contiguous()  # [B, D, time_patches, freq_patches]
            
            elif "asit" in self.name: 
                features = model.forward(images)
                cls_token = features[:,0]
                patch_tokens = features[:,1:]
                B, _, T, F = images.shape
                ps = model.patch_embed.proj.kernel_size[0]
                H_ps, W_ps = T // ps, F // ps #TODO CHECK!
                patch_tokens = patch_tokens.reshape(B, H_ps, W_ps, -1).permute(0, 3, 1, 2).contiguous() #batch, hidden_dim, 64, 8

            cls_features.append(cls_token.detach().cpu().half())
            patch_features.append(patch_tokens.detach().cpu().half())
        else: # not working yet
            if "dinov2" in self.name:
                cls_token = model.forward_features(images)["x_norm_clstoken"]
            elif "imae" in self.name: 
                features = model.forward_features(images)     
                features_normed = model.norm(features)               
                cls_token = features_normed[:, 0]                   
            elif "capi" in self.name:
                cls_token,_,_ = model(images)

            cls_features.append(cls_token.detach().cpu().half())
            patch_features.append(torch.empty(cls_token.size(0), 0, cls_token.size(-1)))  # empty patch features

        labels.append(batch[1].detach().cpu())

        # Save every save_every batches to reduce I/O overhead
        if (batch_idx + 1) % save_every == 0:
            # Concatenate current batches and save
            temp_cls = torch.cat(cls_features)
            temp_patch = torch.cat(patch_features)
            temp_labels = torch.cat(labels)
            
            # Save to temporary file using torch.save
            temp_file = os.path.join(temp_dir, f'chunk_{batch_idx//save_every:06d}.pth')
            torch.save((temp_cls, temp_patch, temp_labels), temp_file)
            
            # Clear memory
            del temp_cls, temp_patch, temp_labels
            cls_features = []
            patch_features = []
            labels = []
            
            # Clear GPU memory
            if device != 'cpu':
                torch.cuda.empty_cache()
        
        del batch, cls_token, patch_tokens
        
    # Save remaining batches
    if cls_features:
        temp_cls = torch.cat(cls_features)
        temp_patch = torch.cat(patch_features)
        temp_labels = torch.cat(labels)
        
        temp_file = os.path.join(temp_dir, f'chunk_final.pth')
        torch.save((temp_cls, temp_patch, temp_labels), temp_file)
    
    # Load and concatenate all temporary files
    print("Loading and concatenating temporary files...")
    all_cls_features = []
    all_patch_features = []
    all_labels = []
    
    # Get all temp files and sort them
    temp_files = sorted([f for f in os.listdir(temp_dir) if f.endswith('.pth')])
    
    for temp_file in tqdm(temp_files, desc="Loading temporary files"):
        temp_path = os.path.join(temp_dir, temp_file)
        temp_cls, temp_patch, temp_labels = torch.load(temp_path, map_location='cpu')
        all_cls_features.append(temp_cls)
        all_patch_features.append(temp_patch)
        all_labels.append(temp_labels)
        # Delete temp file after loading
        os.remove(temp_path)
    
    # Concatenate all chunks
    cls_features = torch.cat(all_cls_features)
    patch_features = torch.cat(all_patch_features)
    labels = torch.cat(all_labels)
    
    # Clean up temp directory
    os.rmdir(temp_dir)
    
    return {'cls_features': cls_features, 'patch_features': patch_features}, labels