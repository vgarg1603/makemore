# Bigram Neural Net:
1. We initialise weight matrix of size 28, 28 (26 alpha + 1 dot + 1 '-') using [[#2. torch.randn((28, 28), generator=g, requires_grad = True) -> To store each weights' gradient]]
2. **Forward Pass:
	1. xs contains the first letter of pair while ys contains second letter that is followed by xs 
	2. Perform one-hot encoding on xs to convert dimension from 1D to 2D of size:
			len of word * 28
	3. Calculate logits = xenc @ W (@ is matrix multiplication). 
		1. **NOTE: logits matrix is equivalent to [[02.1 Makemore from scratch (Bigram)]] N matrix in the bigram model
	4. Calculate counts = logits.exp()
	5. p = counts / counts.sum(1, keepdims=True)
	6. loss = -p[torch.arange(len of xs), ys].log().mean() --->{negative average log likelihood}

3. Backward Pass:
	1. Zero-grad by writing W.grad = NONE
	2. loss.backward() to populate W.grads

4. Optimization:
	1. W.data += -(learning rate) * W.grad
# Pytorch Function Used:

## 1.  [[02.1 Makemore from scratch (Bigram)#PyTorch IMPORTANT FUNCTIONS USED]]

## 2. torch.randn((28, 28), generator=g, requires_grad = True) -> To store each weights' gradient
