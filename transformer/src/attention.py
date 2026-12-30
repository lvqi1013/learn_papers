import torch

print(torch.cuda.is_available())
from torch import nn
import math

class SelfAttention(nn.Module):
    def __init__(self, d_model, d_k):
        super().__init__()

        self.d_k = d_k
        # TODO 1：定义三个线性投影层
        self.W_Q = nn.Linear(d_model,d_k,bias=False)
        self.W_K = nn.Linear(d_model,d_k,bias=False)
        self.W_V = nn.Linear(d_model,d_k,bias=False)

    def forward(self, x):
        # TODO 2：计算 Q、K、V
        Q:torch.Tensor = self.W_Q(x) # (seq_len, d_model) x (d_model, d_k) = (seq_len, d_k)
        K: torch.Tensor = self.W_K(x) # (seq_len, d_model) x (d_model, d_k) = (seq_len, d_k)
        V: torch.Tensor = self.W_V(x) # (seq_len, d_model) x (d_model, d_k) = (seq_len, d_k)

        # TODO 3：计算注意力得分
        attention_scores = Q @ K.transpose(-2, -1) # (seq_len, d_k) x (d_k, seq_len) = (seq_len, seq_len)

        # TODO 4：缩放
        attention_scores = attention_scores / math.sqrt(self.d_k)
        
        # TODO 5：Softmax
        weights = torch.softmax(attention_scores, dim=-1) # dim = -1 表示沿着列方向走(即对这一行的数据进行归一化)

        # TODO 6：加权求和        
        output = weights @ V

        return output, weights

if __name__ == '__main__':
    torch.manual_seed(42)
    
    # 输入维度：(batch_size=2, seq_len=4, d_model=512
    x = torch.randn(2,4,512)
    model = SelfAttention(512, 64)

    output, weights = model(x)

    print("Input:", x.shape)
    print("Output:", output.shape)
    print("Attention:", weights.shape)
    print("Row sums:", weights.sum(dim=-1))    





