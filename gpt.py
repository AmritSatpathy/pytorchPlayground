import math
from pathlib import Path
from urllib.request import urlretrieve

import torch
from torch import nn


# ============================================================
# 1. CONFIGURATION
# ============================================================

torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"

batch_size = 16
block_size = 64
embed_dim = 64
num_heads = 4
num_layers = 2

learning_rate = 3e-4
max_steps = 1000

eval_interval = 200
eval_iters = 10


# ============================================================
# 2. CAUSAL MULTI-HEAD ATTENTION
# ============================================================

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()

        assert num_heads > 0
        assert embed_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.query = nn.Parameter(
            torch.empty(embed_dim, embed_dim)
        )
        self.key = nn.Parameter(
            torch.empty(embed_dim, embed_dim)
        )
        self.value = nn.Parameter(
            torch.empty(embed_dim, embed_dim)
        )
        self.out = nn.Parameter(
            torch.empty(embed_dim, embed_dim)
        )

        # Weight initialization
        for param in self.parameters():
            nn.init.xavier_uniform_(param)

    def forward(self, x):
        B, S, D = x.shape

        # Generate Q, K, V
        Q = x @ self.query
        K = x @ self.key
        V = x @ self.value

        # Split into attention heads
        Q = Q.reshape(
            B, S, self.num_heads, self.head_dim
        ).transpose(1, 2)

        K = K.reshape(
            B, S, self.num_heads, self.head_dim
        ).transpose(1, 2)

        V = V.reshape(
            B, S, self.num_heads, self.head_dim
        ).transpose(1, 2)

        # Scaled dot-product attention
        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        # Causal masking
        mask = torch.triu(
            torch.ones(
                S, S,
                dtype=torch.bool,
                device=x.device
            ),
            diagonal=1
        )

        scores = scores.masked_fill(
            mask, float("-inf")
        )

        # Attention weights
        weights = torch.softmax(scores, dim=-1)

        # Weighted value aggregation
        output = weights @ V

        # Merge attention heads
        output = output.transpose(1, 2)
        output = output.reshape(B, S, D)

        # Output projection
        output = output @ self.out

        return output, weights


# ============================================================
# 3. TRANSFORMER BLOCK
# ============================================================

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()

        self.attention = MultiHeadAttention(
            embed_dim, num_heads
        )

        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim)
        )

    def forward(self, x):

        # LayerNorm + Attention + Residual
        attn_output, _ = self.attention(self.ln1(x))
        x = x + attn_output

        # LayerNorm + FFN + Residual
        x = x + self.ffn(self.ln2(x))

        return x


# ============================================================
# 4. GPT MODEL
# ============================================================

class GPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim,
        num_heads,
        num_layers,
        block_size
    ):
        super().__init__()

        self.block_size = block_size

        # Token embeddings
        self.token_embedding = nn.Embedding(
            vocab_size, embed_dim
        )

        # Positional embeddings
        self.position_embedding = nn.Embedding(
            block_size, embed_dim
        )

        # Stack transformer blocks
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(embed_dim, num_heads)
                for _ in range(num_layers)
            ]
        )

        # Final normalization
        self.ln = nn.LayerNorm(embed_dim)

        # Language modelling head
        self.lm_head = nn.Linear(
            embed_dim, vocab_size
        )

    def forward(self, idx):
        B, S = idx.shape

        assert S <= self.block_size

        # Position indices
        positions = torch.arange(
            S, device=idx.device
        )

        # Embeddings
        token_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(positions)

        x = token_emb + pos_emb

        # Transformer blocks
        x = self.blocks(x)

        # Final normalization
        x = self.ln(x)

        # Output logits
        logits = self.lm_head(x)

        return logits

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):

        for _ in range(max_new_tokens):

            # Restrict input to context length
            idx_cond = idx[:, -self.block_size:]

            # Forward pass
            logits = self(idx_cond)

            # Get prediction from last token
            logits = logits[:, -1, :]

            # Convert logits into probabilities
            probs = torch.softmax(logits, dim=-1)

            # Sample next token
            next_token = torch.multinomial(
                probs, num_samples=1
            )

            # Append generated token
            idx = torch.cat(
                (idx, next_token), dim=1
            )

        return idx


def main():

    # ========================================================
    # 5. DOWNLOAD AND TOKENIZE DATASET
    # ========================================================

    path = Path("input.txt")

    if not path.exists():
        urlretrieve(
            "https://raw.githubusercontent.com/karpathy/"
            "char-rnn/master/data/tinyshakespeare/input.txt",
            path
        )

    text = path.read_text(encoding="utf-8")

    # Create character-level vocabulary
    chars = sorted(set(text))
    vocab_size = len(chars)

    # Character-to-integer mapping
    stoi = {
        ch: i
        for i, ch in enumerate(chars)
    }

    # Integer-to-character mapping
    itos = {
        i: ch
        for i, ch in enumerate(chars)
    }

    def encode(text):
        return [stoi[ch] for ch in text]

    def decode(tokens):
        return "".join(itos[i] for i in tokens)

    # Tokenize entire dataset
    data = torch.tensor(
        encode(text), dtype=torch.long
    )

    # Training and validation split
    n = int(0.9 * len(data))

    train_data = data[:n]
    val_data = data[n:]


    # ========================================================
    # 6. GENERATE TRAINING BATCHES
    # ========================================================

    def get_batch(split):

        source = (
            train_data
            if split == "train"
            else val_data
        )

        # Sample random starting positions
        starts = torch.randint(
            len(source) - block_size,
            (batch_size,)
        )

        # Input sequences
        x = torch.stack([
            source[i:i + block_size]
            for i in starts
        ])

        # Target sequences shifted by one token
        y = torch.stack([
            source[i + 1:i + block_size + 1]
            for i in starts
        ])

        return x.to(device), y.to(device)


    # ========================================================
    # 7. INITIALIZE MODEL, OPTIMIZER AND LOSS
    # ========================================================

    config = {
        "vocab_size": vocab_size,
        "embed_dim": embed_dim,
        "num_heads": num_heads,
        "num_layers": num_layers,
        "block_size": block_size
    }

    model = GPT(**config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )

    loss_fn = nn.CrossEntropyLoss()

    print("Device:", device)
    print("Vocabulary size:", vocab_size)

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )


    # ========================================================
    # 8. LOSS CALCULATION
    # ========================================================

    def calculate_loss(x, y):

        logits = model(x)

        B, S, C = logits.shape

        # Flatten batch and sequence dimensions
        logits = logits.reshape(B * S, C)
        targets = y.reshape(B * S)

        return loss_fn(logits, targets)


    # ========================================================
    # 9. EVALUATION
    # ========================================================

    @torch.no_grad()
    def estimate_loss():

        results = {}

        model.eval()

        for split in ["train", "val"]:

            losses = []

            for _ in range(eval_iters):

                x, y = get_batch(split)

                loss = calculate_loss(x, y)

                losses.append(loss.item())

            results[split] = sum(losses) / len(losses)

        model.train()

        return results


    # ========================================================
    # 10. TRAINING
    # ========================================================

    model.train()

    for step in range(1, max_steps + 1):

        # Get training batch
        x, y = get_batch("train")

        # Reset gradients
        optimizer.zero_grad()

        # Forward pass and loss
        loss = calculate_loss(x, y)

        # Backpropagation
        loss.backward()

        # Update parameters
        optimizer.step()

        # Periodic evaluation
        if (
            step == 1
            or step % eval_interval == 0
            or step == max_steps
        ):

            losses = estimate_loss()

            print(
                f"Step {step:4d} | "
                f"Train loss: {losses['train']:.4f} | "
                f"Val loss: {losses['val']:.4f}"
            )

    print("Training complete!")


    # ========================================================
    # 11. AUTOREGRESSIVE TEXT GENERATION
    # ========================================================

    model.eval()

    prompt = "ROMEO:"

    context = torch.tensor(
        [encode(prompt)],
        dtype=torch.long,
        device=device
    )

    generated = model.generate(
        context,
        max_new_tokens=500
    )

    print("\nGenerated text:\n")

    print(
        decode(generated[0].tolist())
    )


    # ========================================================
    # 12. SAVE MODEL
    # ========================================================

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocabulary": chars,
            "config": config
        },
        "mini_gpt.pth"
    )

    print("\nSaved mini_gpt.pth")


if __name__ == "__main__":
    main()