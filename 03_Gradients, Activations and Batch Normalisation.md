
- We do not want the hpreact matrix to have values that are too low ---> no activation (tanh = 0)
- too high ---> saturate the tanh leading to dead neuron

- Hence we want standard deviation = 1 and normalized the hpreact ---> embcat @ W1 + b1
- We want them to be distributed in **gaussian manner**: Batch normalization

x - mu / std

batch normalization mean = hpreact.mean(dim=0, keepdim=True) === bnmean
batch normalization std = hpreact.std(dim=0, keepdim=True) === bnstd

bngain and bnbias are for scaling and shifting

hpreact = bngain * (hpreact - bnmean) / (bnstd + bnbias)

h = hpreact.tanh()

logits = h @ W2 + b2
