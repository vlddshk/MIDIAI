import torch 
import torch.nn as nn 
import math 

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe) 

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class MusicTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=8, num_layers=6, dim_feedforward=1024, dropout=0.1):
        super().__init__()
        self.d_model = d_model 

        self.embedding = nn.Embedding(vocab_size, d_model)

        self.pos_encoder = PositionalEncoding(d_model, dropout)

        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)

        self.linear = nn.Linear(d_model, vocab_size)

    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, x):
        seq_len = x.size(1)

        mask = self.generate_square_subsequent_mask(seq_len).to(x.device)

        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)

        out = self.transformer(x, mask=mask, is_causal=True)

        out = self.linear(out)
        return out 


if __name__ == "__main__":
    print("Initializing model")

    model = MusicTransformer(vocab_size=400, d_model=128, nhead=4, num_layers=2)

    fake_input = torch.randint(0, 400, (2, 50))

    print(f"Input shape: {fake_input.shape} -> [Batch Size, Sequence Length]")

    output = model(fake_input)

    print(f"Output shape: {output.shape} -> [Batch Size, Sequence Length, Vocab Size]")
