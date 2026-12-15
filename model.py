import re
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

PAD, UNK = 0, 1
MAX_LEN = 200

def tokenize(text):
    text = re.sub(r"<.*?>", " ", text.lower())
    return re.findall(r"[a-z']+", text)

def encode(text, vocab, max_len=MAX_LEN):
    ids = [vocab.get(w, UNK) for w in tokenize(text)][:max_len]
    length = max(len(ids), 1)
    ids += [PAD] * (max_len - len(ids))
    return ids, length

class SentimentRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=100, hidden_dim=128, dropout=0.4, pretrained=None):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        if pretrained is not None:
            self.embed.weight.data.copy_(pretrained)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 4, 1)          # final state (2H) + attention (2H)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.embed(x), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        out, (h, _) = self.lstm(packed)
        final = torch.cat([h[-2], h[-1]], dim=1)                      # the path that worked before

        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        scores = self.attn(out).squeeze(2).masked_fill(x == PAD, -1e9)
        weights = torch.softmax(scores, dim=1).unsqueeze(2)
        context = (out * weights).sum(dim=1)

        return self.fc(self.drop(torch.cat([final, context], dim=1))).squeeze(1)
