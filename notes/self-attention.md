# Background

假设输入序列包含$n$个token，每个token的维度是$d_{model}$，输入矩阵$X \in R^{n \times d_{model}}$

Self-Attention 允许每个 Token 根据与其他 Token 的相关程度，聚合它们的信息，形成包含上下文的新表示。

# Q,K,V
对于输入矩阵$X$,分别经过==三个可学习==的线性变换，得到三个矩阵Q(Query，查询)，K(Key,键)，V(Value,值):
$$
\begin{align*}
    Q &= XW_Q \\
    K &= XW_K \\
    V &= XW_V
\end{align*}
$$
其中,$W_Q$,$W_K$,$W_V$均为通过模型训练过程中学习得到的权重矩阵（线性层的参数）

| 符号 | 英文 | 直观理解 |
|---|---|---|
| Q | Query | 表示当前token需要寻找什么信息 |
| K | Key | 表示其他token具有什么特征，可以被匹配，能提提供什么信息 |
| V | Value | 我能够提供什么信息，包含语义的信息 |

假设采用单头注意力，投影维度为64
```text
                     X [4, 512]
                         │
           ┌─────────────┼─────────────┐
           ▼             ▼             ▼
          W_Q           W_K           W_V
        [512,64]      [512,64]      [512,64]
           │             │             │
           ▼             ▼             ▼
           Q             K             V
         [4,64]        [4,64]        [4,64]
```

# Attention核心公示
$$
Attention(Q,K,V) = Softmax(\frac{QK^T}{\sqrt{d_k}})V
$$

## Step1:计算相关性
物理意义：计算Query与Key之间的匹配度，
计算Query和Key之间的相关性
$$
S = QK^T
$$
S表示注意力得分矩阵(Attention Scores)，衡量每一个Query和每一个Key之间的匹配程度。得分越高，说明两个token在语义或上下文关联紧密。

矩阵维度的变化为
$$
(n,d_k)\times(d_k,n)=(n,n)
$$
得到的结果是一个$n \times n$的矩阵，每个元素表示一个Query和一个Key的匹配得分。矩阵中第i行第j列的元素$S_{ij}$表示序列中第i个token对第j个token的关注程度。

## Step2:缩放
$$
S = \frac{QK^T}{\sqrt{d_k}}
$$
防止向量维度增大时，点积数值过大，使得Softmax进入饱和区域

## Step3:归一化
$$
Attention Weights = Softmax(S)
$$
这个矩阵中的数值，本质上是模型在前向传播时，为了融合上下文信息而计算出的信息混合比例。
## Step4：加权求和
$$
Output = Softmax(S)V
$$
模型正是用这些权重（如 0.70、0.60 等）去对各个token的 V（Value，值向量，即实际包含的语义信息）进行加权求和

