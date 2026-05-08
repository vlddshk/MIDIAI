import torch 
import torch.nn.functional as F 
from pathlib import Path 

from src.config import cfg 
from src.tokenizer import MusicTokenizer 
from src.model import MusicTransformer 

def generate_music(
    model_path,
    output_path="outputs/generated_music.mid",
    max_tokens=500,
    temperature=1.0,
    top_k=15):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = MusicTokenizer()

    model = MusicTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=cfg['model']['d_model'],
        nhead=cfg['model']['nhead'],
        num_layers=cfg['model']['num_layers'],
        dim_feedforward=cfg['model']['dim_feedforward'],
        dropout=0.0
    ).to(device)

    if not Path(model_path).exists():
        raise FileNotFoundError(f"Checkpoint not found at {model_path}")
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])

    model.eval()

    vocab = tokenizer.tokenizer.vocab
    bos_token = vocab.get("BOS_None", 0)

    generated_tokens = [bos_token]

    print(f"Generating (Temperature: {temperature}, Top-K: {top_k})")

    with torch.no_grad():
        for i in range(max_tokens):
            x = torch.tensor([generated_tokens], dtype=torch.long).to(device)

            if x.size(1) > cfg['data']['seq_len']:
                x = x[:, -cfg['data']['seq_len']:]

            logits = model(x)

            next_token_logits = logits[0, -1, :]

            next_token_logits = next_token_logits / temperature

            top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)

            probs = F.softmax(top_k_logits, dim=-1)

            next_token_index = torch.multinomial(probs, num_samples=1)
            next_token = top_k_indices[next_token_index].item()

            generated_tokens.append(next_token)

            eos_token = vocab.get("EOS_None", -1)
            if next_token == eos_token:
                print("Model finished generation.")
                break

    print(f"Generated {len(generated_tokens)} tokens.")

    tokenizer.decode(generated_tokens, output_path)
    

if __name__ == "__main__":
    CHECKPOINT_FILE = "models/checkpoints/model_epoch_30.pth" 
    OUTPUT_FILE = "outputs/ai_track.mid"
    
    try:
        generate_music(
            model_path=CHECKPOINT_FILE, 
            output_path=OUTPUT_FILE,
            max_tokens=1000,       
            temperature=0.5,       
            top_k=15
        )
    except Exception as e:
        print(f"Error: {e}")