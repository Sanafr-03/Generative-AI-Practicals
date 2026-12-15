# Practical 5: Implementing Transformer-based Text Generation (PyTorch)
import torch
import torch.nn as nn

torch.manual_seed(42)

# 1. Training corpus (character-level language modelling)
corpus = """Generative AI is a branch of artificial intelligence that learns
patterns from data and creates entirely new content. Generative models such as
GANs, VAEs and transformers can write text, compose music and produce images.
The transformer architecture relies on self attention to model long range
dependencies in sequences. Large language models are transformers trained on
massive text corpora. They generate fluent sentences by predicting the next
token again and again. Generative AI is transforming education, healthcare,
art, finance and software development across the world."""
chars = sorted(set(corpus))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
vocab = len(chars)
data = torch.tensor([stoi[c] for c in corpus])
print("Transformer-based Text Generation (character-level mini-GPT)")
print(f"Corpus length: {len(data)} chars | Vocabulary size: {vocab}\n")

# 2. Mini GPT: token + positional embeddings, causal self-attention blocks
class Block(nn.Module):
    def __init__(self, n_embd, n_head, block):
        super().__init__()
        self.attn = nn.MultiheadAttention(n_embd, n_head, batch_first=True)
        mask = torch.triu(torch.ones(block, block), diagonal=1).bool()
        self.register_buffer("mask", mask)
        self.ff = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.GELU(),
                                 nn.Linear(4 * n_embd, n_embd))
        self.ln1, self.ln2 = nn.LayerNorm(n_embd), nn.LayerNorm(n_embd)
    def forward(self, x):
        T = x.size(1)
        a, _ = self.attn(x, x, x, attn_mask=self.mask[:T, :T],
                          need_weights=False)
        x = self.ln1(x + a)
        return self.ln2(x + self.ff(x))

class MiniGPT(nn.Module):
    def __init__(self, vocab, n_embd=128, n_head=4, n_layer=3, block=96):
        super().__init__()
        self.block = block
        self.tok = nn.Embedding(vocab, n_embd)
        self.pos = nn.Embedding(block, n_embd)

        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block)
                                      for _ in range(n_layer)])
        self.head = nn.Linear(n_embd, vocab)
    def forward(self, idx):
        T = idx.size(1)
        x = self.tok(idx) + self.pos(torch.arange(T))
        return self.head(self.blocks(x))

model = MiniGPT(vocab)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {n_params:,}\n")
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

# 3. Train: predict the next character at every position
STEPS, BATCH, BLOCK = 1600, 48, 96
for step in range(1, STEPS + 1):
    ix = torch.randint(0, len(data) - BLOCK - 1, (BATCH,))
    xb = torch.stack([data[i:i + BLOCK] for i in ix])
    yb = torch.stack([data[i + 1:i + BLOCK + 1] for i in ix])
    logits = model(xb)
    loss = nn.functional.cross_entropy(logits.view(-1, vocab), yb.view(-1))
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 200 == 0:
        print(f"Step {step:4d}/{STEPS} | Loss = {loss.item():.4f}")

# 4. Generate new text with temperature sampling
model.eval()
prompt = "Generative models"
idx = torch.tensor([[stoi[c] for c in prompt]])
with torch.no_grad():
    for _ in range(300):
        logits = model(idx[:, -BLOCK:])[:, -1, :] / 0.8
        probs = torch.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, 1)
        idx = torch.cat([idx, nxt], dim=1)
generated = "".join(itos[int(i)] for i in idx[0])
print("\n---- Generated Text ----")
print(generated)
