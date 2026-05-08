import torch 
import torch.nn as nn 
import torch.optim as optim
from torch.utils.data import DataLoader 
from pathlib import Path 
from tqdm import tqdm 

from src.config import cfg
from src.tokenizer import MusicTokenizer 
from src.dataset import MIDIDataset 
from src.model import MusicTransformer 

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type != "cuda":
        print("Warning: CUDA not found, training will be slow...")

    print("Loading tokenizer...")
    tokenizer = MusicTokenizer()

    print("Preparing dataset...")
    dataset = MIDIDataset(
        midi_dir=cfg['paths']['midi_dir'],
        tokenizer=tokenizer,
        seq_len=cfg['data']['seq_len'],
        cache_path=cfg['paths']['cache_path']
    )

    dataloader = DataLoader(
        dataset,
        batch_size=cfg['training']['batch_size'],
        shuffle=True,
        pin_memory=True
    )

    print("Model initialization...")
    model = MusicTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=cfg['model']['d_model'],
        nhead=cfg['model']['nhead'],
        num_layers=cfg['model']['num_layers'],
        dim_feedforward=cfg['model']['dim_feedforward'],
        dropout=cfg['model']['dropout']
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=cfg['training']['learning_rate'])
    criterion = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler('cuda')

    Path(cfg['paths']['checkpoint_dir']).mkdir(exist_ok=True)

    epochs = cfg['training']['epochs']
    print(f"\nStarting training for {epochs} epochs...\n")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{epochs}")

        for x, y in pbar:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()

            with torch.amp.autocast('cuda'):
                logits = model(x)

                loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))

            scaler.scale(loss).backward()

            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            
            pbar.set_postfix({"Loss": f"{loss.item():.4f}"})

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch} completed. Avg Loss: {avg_loss:.4f}\n")

        if epoch % cfg['training']['save_every_epochs'] == 0:
            checkpoint_path = Path(cfg['paths']['checkpoint_dir']) / f"model_epoch_{epoch}.pth"

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, checkpoint_path)
            print(f"Checkpoint saved: {checkpoint_path}\n")


if __name__ == "__main__":
    main()