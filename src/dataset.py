import torch 
from torch.utils.data import Dataset, DataLoader 
from pathlib import Path 
from tqdm import tqdm 

from src.tokenizer import MusicTokenizer 

class MIDIDataset(Dataset): 
    def __init__(self, midi_dir, tokenizer, seq_len=1024, cache_path="dataset_cache.pt"):
        self.seq_len = seq_len 
        self.chunks = []

        if Path(cache_path).exists():
            print(f"Loading cached dataset from {cache_path}...")
            self.chunks = torch.load(cache_path, weights_only=True) 
        else:
            print("Cache is missing. Processing MIDI files...")
            self._process_and_cache(midi_dir, tokenizer, cache_path)

        print(f"Dataset is ready. Total samples: {len(self.chunks)}")

    def _process_and_cache(self, midi_dir, tokenizer, cache_path): 
        midi_files = list(Path(midi_dir).glob("**/*.mid")) + list(Path(midi_dir).glob("**/*.midi"))

        if not midi_files:
            raise ValueError(f"No MIDI files in {midi_dir}")
        
        all_tokens = []

        for file in tqdm(midi_files, desc="Processing MIDI files"):
            try:
                tokens = tokenizer.encode(str(file))
                all_tokens.extend(tokens)
            except Exception as e:
                print(f"Error processing {file.name}: {e}")
                continue 

        print(f"Total tokens collected: {len(all_tokens)}")

        chunk_size = self.seq_len + 1 
        for i in range(0, len(all_tokens) - chunk_size, self.seq_len):
            chunk = all_tokens[i : i + chunk_size]

            if len(chunk) == chunk_size:
                self.chunks.append(torch.tensor(chunk, dtype=torch.long))

        torch.save(self.chunks, cache_path)
        print(f"Dataset cached to {cache_path}")

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        chunk = self.chunks[idx]

        x = chunk[:-1]
        y = chunk[1:]

        return x, y 


if __name__ == "__main__":
    test_dir = Path("test_midi_data")
    test_dir.mkdir(exist_ok=True)

    print("Tokenizer init")
    tokenizer = MusicTokenizer()

    try:
        dataset = MIDIDataset(midi_dir=str(test_dir), tokenizer=tokenizer, seq_len=128, cache_path="test_cache.pt")

        dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

        for x_batch, y_batch in dataloader:
            print("\nInput shape:", x_batch.shape)
            print("Target shape:", y_batch.shape)
            print("\nX example:", x_batch[0][:10])
            print("Y example:", y_batch[0][:10])
            break 

    except Exception as e:
        print("Error: {e}")
        print("Create a test MIDI file inside 'test_midi_data")

        