"""Baseline tokenizer: raw UTF-8 bytes, vocab of 256. Simple, never fails on
unseen text — and treats a Devanagari character as 3 tokens. Think about
what that does to your model's context window and your token budget on the
Hindi part of the corpus.

You may replace this with anything you train ON THE PROVIDED CORPUS ONLY
(e.g., BPE), as long as:
  1. it can encode ARBITRARY UTF-8 text (byte-level fallback) and it is
     LOSSLESS: decode(encode(text)) == text, exactly. The scorer and the
     graders both verify this round-trip — a lossy tokenizer makes bpb
     meaningless and disqualifies the run.
  2. this file keeps exposing:  load() -> tokenizer object with
     .encode(str) -> list[int], .decode(list[int]) -> str, .vocab_size.
     train.py and evaluate.py call load() with NO arguments — keep any
     extra parameters optional.
  3. anything it needs is saved under your submission folder and loaded by
     load() with no internet. Grading runs with cwd = your folder; resolve
     saved files relative to __file__ to be safe.
"""
import os
import json

class ByteLevelBPETokenizer:
    def __init__(self, merges=None, vocab_size=256):
        self.vocab_size = vocab_size
        self.merges = merges or {}  # Map: (id1, id2) -> merged_id
        
        # Reverse map for decoding
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (p1, p2), v in self.merges.items():
            self.vocab[v] = self.vocab[p1] + self.vocab[p2]

    def encode(self, text: str) -> list[int]:
        # Step 1: Convert raw string to UTF-8 byte stream representation (0-255)
        ids = list(text.encode("utf-8"))
        
        if not self.merges:
            return ids
            
        # Step 2: Iteratively apply merges
        while len(ids) >= 2:
            # Find candidate pairs in current text representation
            pairs = list(zip(ids, ids[1:]))
            
            # Look up which candidate pair has the lowest merge rank (trained first)
            best_pair = min(pairs, key=lambda p: self.merges.get(p, float('inf')))
            
            if best_pair not in self.merges:
                break  # No more possible merge matches found
                
            new_id = self.merges[best_pair]
            
            # Perform replacement
            new_ids = []
            skip = False
            for i in range(len(ids)):
                if skip:
                    skip = False
                    continue
                if i < len(ids) - 1 and (ids[i], ids[i+1]) == best_pair:
                    new_ids.append(new_id)
                    skip = True
                else:
                    new_ids.append(ids[i])
            ids = new_ids
            
        return ids

    def decode(self, ids: list[int]) -> str:
        # Reconstruct raw byte stream by looking up merged pieces
        raw_bytes = bytearray()
        for idx in ids:
            if idx in self.vocab:
                raw_bytes.extend(self.vocab[idx])
            else:
                # Absolute fallback safety check
                raw_bytes.append(idx % 256)
                
        # Decode back into a lossless UTF-8 string
        return raw_bytes.decode("utf-8", errors="replace")


def load(path=None):
    """Loads the tokenizer. Calls without arguments resolve relative to this file."""
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "tokenizer_rules.json")
        
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                data = json.load(f)
            
            # Reconstruct merges map with integer tuples
            raw_merges = data["merges"]
            merges = {}
            for k, v in raw_merges.items():
                p1, p2 = map(int, k.split(","))
                merges[(p1, p2)] = v
                
            return ByteLevelBPETokenizer(merges=merges, vocab_size=data["vocab_size"])
        except Exception as e:
            print(f"Warning: Failed to load trained tokenizer. Falling back to byte baseline. Error: {e}")
            
    # Fallback to base byte-level representation (guarantees run never breaks)
    return ByteLevelBPETokenizer(merges=None, vocab_size=2048)