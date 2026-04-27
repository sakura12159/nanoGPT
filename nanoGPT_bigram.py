import time

import torch
from torch import nn
from torch.nn import functional as F

# 读取数据
text = open('./tinyshakespeare.txt', 'r', encoding='utf-8').read()
# print('length of data: %s chars' % len(text))

# 参数部分
N_EMBED = 384
BLOCK_SIZE = 256
HEAD_SIZE = 16  # 注意力头大小
N_HEAD = 4  # 多头注意力的注意力头数量
N_LAYER = 6  # 注意力模块堆叠数量

BATCH_SIZE = 64
MAX_ITERS = 5000
EVAL_INTERVALS = 500
EVAL_ITERS = 200
LR = 3e-4
DROPOUT = 0.2

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# DEVICE = 'cpu'

chars = sorted(set(text))
VOCAB_SIZE = len(chars)

torch.manual_seed(42)  # 设定生成随机数

stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
encoder = lambda s: [stoi[_s] for _s in s]  # 编码器
decoder = lambda nums: ''.join(itos[num] for num in nums)  # 解码器

# 创建数据集
data = torch.tensor(encoder(text), dtype=torch.long)
# print('all data size: %d' % data.shape)

n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]
# print('train data size: %d, val data size: %d' % (len(train_data), len(val_data)))

# 创建训练数据与对应的标签
# 通过长度不超过 BLOCK_SIZE 的输入来预测下一个字符
# 每个 epoch 随机抽取小批次数据进行训练
def get_epoch(f='train'):
    data = train_data if f == 'train' else val_data
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([data[i:i + BLOCK_SIZE] for i in ix])
    y = torch.stack([data[i + 1:i + BLOCK_SIZE + 1] for i in ix])
    x, y = x.to(device=DEVICE), y.to(device=DEVICE)
    return x, y

# 按 EVAL_INTERVALS 为间隔同时评估模型在训练与验证集上的平均损失
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            xb, yb = get_epoch()
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


class FeedForward(nn.Module):
    def __init__(self, features_in, features_out) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(features_in, 4 * features_out),
            nn.ReLU(),
            nn.Linear(4 * features_out, features_out),  # 残差需要的投影层
            nn.Dropout(DROPOUT)
        )

    def forward(self, x):
        return self.net(x)


class Head(nn.Module):
    def __init__(self, head_size) -> None:
        super().__init__()
        self.q = nn.Linear(N_EMBED, head_size, bias=False)
        self.k = nn.Linear(N_EMBED, head_size, bias=False)
        self.v = nn.Linear(N_EMBED, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))  # 掩码矩阵
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        """
        atten = softmax(Q @ K.T / sqrt(HEAD_SIZE)) @ V
        x: BATCH_SIZE * BLOCK_SIZE * N_EMBED
        """
        B, T, C = x.shape

        q = self.q(x)  # (B, T, HEAD_SIZE)
        k = self.k(x)  # (B, T, HEAD_SIZE)
        v = self.v(x)  # (B, T, HEAD_SIZE)

        x = q @ k.transpose(-2, -1)  # (B, T, HEAD_SIZE) @ (B, HEAD_SIZE, T) = (B, T, T)
        x = x.masked_fill(self.tril[:T, :T] == 0, float('-inf'))  # 取至 T 是处理输入长度不足 BLOCK_SIZE 的情况
        x = F.softmax(x, dim=-1) * C ** -0.5  # 标准化，除以注意力头大小的平方根
        x = self.dropout(x)
        x = x @ v  # (B, T, T) @ (B, T, HEAD_SIZE) = (B, T, HEAD_SIZE)
        return x
    

class MultiHeadAttention(nn.Module):
    def __init__(self, head_size) -> None:
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(N_HEAD)])
        self.proj = nn.Linear(N_EMBED, N_EMBED)  # 残差需要的投影层
        self.dropout = nn.Dropout(DROPOUT)
    
    def forward(self, x):
        """
        多头注意力，各单头注意力的结果相拼接
        """
        x = torch.cat([head(x) for head in self.heads], dim=-1)
        x = self.proj(x)
        x = self.dropout(x)
        return x
    

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa_heads = MultiHeadAttention(N_EMBED // N_HEAD)  # 多头注意力
        self.ffwd = FeedForward(N_EMBED, N_EMBED)  # 前馈网络
        self.ln1 = nn.LayerNorm(N_EMBED)
        self.ln2 = nn.LayerNorm(N_EMBED)

    def forward(self, x):
        x = x + self.sa_heads(self.ln1(x))  # pre-norm + 残差
        x = x + self.ffwd(self.ln2(x))  # pre-norm + 残差
        return x
    

class Bigram(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.token_embedding_table = nn.Embedding(VOCAB_SIZE, N_EMBED)  # 字符本身的含义编码
        self.position_embedding_table = nn.Embedding(BLOCK_SIZE, N_EMBED)  # 对于 BLOCK_SIZE 中每个位置的编码
        self.blocks = nn.Sequential(*[Block() for _ in range(N_LAYER)])  # 堆叠注意力模块
        self.ln_final = nn.LayerNorm(N_EMBED)  # 跟随注意力模块的标准化层
        self.lm_head = nn.Linear(N_EMBED, VOCAB_SIZE)  # language model head
    
    # 前向传播
    def forward(self, indices, targets=None):
        """
        indices: tensor, BATCH_SIZE * BLOCK_SIZE
        targets: tensor, BATCH_SIZE * BLOCK_SIZE
        """
        _, T = indices.shape
        token_emb = self.token_embedding_table(indices)
        pos_emb = self.position_embedding_table(torch.arange(T, device=DEVICE))
        x = token_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_final(x)
        logits = self.lm_head(x)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss
    
    # 从模型中采样
    def generate(self, indices, max_tokens):
        """
        indices: tensor, BATCH_SIZE * BLOCK_SIZE
        max_tokens: int
        """
        for _ in range(max_tokens):
            indices_crop = indices[:, -BLOCK_SIZE:]
            logits, _ = self(indices_crop)  # logits: BATCH_SIZE * BLOCK_SIZE * VOCAL_SIZE
            logits = logits[:, -1, :]  # 取最后一个字符预测分布
            probs = F.softmax(logits, dim=1)  # 取概率
            nxt_ix = torch.multinomial(probs, num_samples=1)  # 从概率中按概率采样
            indices = torch.cat((indices, nxt_ix), dim=1)  # 在 BLOCK_SIZE 轴上拼接
        return indices

model = Bigram()
model = model.to(device=DEVICE)

# 模型训练
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

t0 = time.time()
for it in range(MAX_ITERS + 1):
    if it % EVAL_INTERVALS == 0:
        out = estimate_loss()
        print('step %d, train loss: %.4f | val loss: %.4f' % (it, out['train'], out['val']))

    xb, yb = get_epoch()
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

print('\nTraining finished in %.3fs' % (time.time() - t0))
# 从模型中采样
cxt = model.generate(torch.zeros((1, 1), dtype=torch.long, device=DEVICE), max_tokens=10000)
print(decoder(cxt.tolist()[0]))
