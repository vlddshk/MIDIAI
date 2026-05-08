from miditok import REMI, TokenizerConfig 
from symusic import Score, Note, Track 
from pathlib import Path 

#from .config import 

class MusicTokenizer:
    def __init__(self, params_path=None):
        if params_path and Path(params_path).exists():
            print(f"Downloading tokenizer from {params_path}...")
            self.tokenizer = REMI(params_path=params_path)
        else:
            print("Creating new REMI tokenizer...")
            self.config = TokenizerConfig(
                pitch_range=(21, 108),
                num_velocities=32,
                use_chords=True,
                use_programs=True,
                special_tokens=["PAD", "BOS", "EOS", "MASK"],
            )
            self.tokenizer = REMI(self.config)

    def train_bpe(self, midi_directory, vocab_size=5000, save_path="tokenizer.json"):
        print(f"Searching for MIDI files in {midi_directory}...")
        midi_paths = list(Path(midi_directory).glob("**/*.mid")) + list(Path(midi_directory).glob("**/*.midi"))

        if not midi_paths:
            print("Error: MIDI files not found.")
            return 

        print(f"Found {len(midi_paths)} MIDI files. Tokenizing (target vocab size: {vocab_size})...")
        self.tokenizer.train(vocab_size=vocab_size, file_paths=midi_paths)

        self.tokenizer.save_params(save_path)
        print(f"Tokenizer saved to {save_path}.")

    def encode(self, midi_path):
        score = Score(midi_path)
        tokens = self.tokenizer(score)

        return tokens.ids 

    def decode(self, token_ids, output_path):
        generated_score = self.tokenizer(token_ids)
        generated_score.dump_midi(output_path)
        print(f"MIDI saved to {output_path}.")

    @property
    def vocab_size(self):
        return len(self.tokenizer)

if __name__ == "__main__":
    music_tok = MusicTokenizer()
    print(f"Vocab size: {music_tok.vocab_size} tokens.")

    test_score = Score()
    track = Track(program=0, is_drum=False)
    track.notes.append(Note(time=0, duration=400, pitch=60, velocity=80)) #C4
    track.notes.append(Note(time=0, duration=400, pitch=64, velocity=80)) #E4
    track.notes.append(Note(time=480, duration=400, pitch=67, velocity=90)) #G4
    test_score.tracks.append(track)
    test_score.dump_midi("miditok_test_input.mid")

    tokens = music_tok.encode("miditok_test_input.mid")
    print("\nGenerated tokens for test accord:")
    print(tokens)

    music_tok.decode(tokens, "miditok_test_output.mid")
    print("MIDI test completed. Files created.")    