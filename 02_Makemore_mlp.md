![[makemore_mlp.excalidraw]]

# Dataset:
words contain array of hindi names of girls and boys from various cultures

X is split into:
1. Training set -> Xtrain = 80% of dataset === build_dataset(words[:n1])
2. Validation set -> Xdev = 10% of dataset === build_dataset(words[n1:n2])
3. Test Set -> Xtest = 10% of dataset === build_dataset(words[n2:])

X contains array of all contexts present in the dataset: (each element is context of 4 stoi indx)
Y contains array of all letters coming based on context (previous block_size(4) letters)

# Input Layer:
- C is randomly generated values of size 28, no. of dimension used to represent each letter
- emb = C[X]  ----> for each context you have 4 columns of indices (block_size) those indices are of letter which in return are represented in no. of dimensions
- emb is of size ----> 28, block_size, no. of dimensions

# Hidden Layer:
- W weights of size ----> no. of features === block_size * no. of dimensions, no. of neurons (>=100)
- B bias of size ----> no. of neurons (>=100)

# Output Layer:
- W weights of size -----> no. of neurons in hidden layer, 28 letters in english alphabet
- B bias of size 28

# Training the MLP:

### Mini-batch construct:
- ix = torch.randint(0, Xtrain.shape[0], (64, )) -------> train only 64 rows of dataset in each iteration
## Forward Pass:
- emb = C[Xtrain[ix]], 64, block_size, no. of dimensions
- h = torch.tanh(emb.view(-1, block_size * no. of dimensions) @ W1 + b1) ----> -1 same as 64 to make it Fully Connected Layer we multiply block_size with no. of dimensions
- logits = h @ W2 + b2
- loss = F.cross_entropy(logits, Ytrain[ix])

## Backward Pass:
- Zero grad by setting all parameters' gradient to None
- call: loss.backward()

## Updation Step:
Set an appropriate learning rate lr =  0.1 if i < 100000 else 0.01 if i < 150000 else 0.001
Set p.data += -lr * p.grad


# Calculate Model loss:
emb = C[Xdev]
h = torch.tanh(emb.view(-1, block_size * no. of dimensions) @ W1 + b1)
logits = h @ W2 + b2
loss = F.cross_entropy(logits, Ydev)
print(loss.item())

# To view letter embeddings in 2D:
plt.figure(figsize=(8, 8))
plt.scatter(C[:, 0].data, C[:, 1].data, s = 200)
for i in range(C.shape[0]):
	plt.text(C[i, 0].item(), C[i, 1].item(), itos[i], ha='center', va='center', color = 'white')
plt.gird('minor')

# Sampling from the model:
for _ in range(20):

	out = []

	context = [0] * 4

	while True:

		emb = C[torch.tensor([context])]

		h = torch.tanh(emb.view(1,-1) @ W1 + b1)

		logits = h @ W2 + b2

		probs = F.softmax(logits, dim=1)
	
		ix = torch.multinomial(probs, num_samples=1, generator=g).item()

		context = context[1:] + [ix]

		out.append(ix)

		if(ix == 0):

			break

	print(''.join(itos[i] for i in out))


# Hyperparamter Tuning:

- Change block_size
- Change no. of dimensions for each letter
- Change no. of neurons in hidden layer
- Try different learning rate 
- Try different batch size

# MISTAKES THAT LEAD TO TERRIBLE MODEL TRAINING:

# 1.  Loss at first eval is too high than expected maximum loss:
- If all letters had equal probability of occuring next that is probs matrix is all-equal element has a loss of:
	- -log(1/27) = 3.298
	- However our initial loss is 27 which is pretty high
- To overcome this we need probs matrix to be equal which is obtained by making all elements in logits matrix to be normally distributed i.e. near to zero which can be achieved by making W2 and b2 to be near zero at initialisation.
# 2. Some neurons in a layer may become dead (stop learning after some time and improving):

- A neuron can stop learning when its activation enters into saturated region.
		- derivative of tanh = 1 - $tanh^2$(x)
		- Its pre activation value x becomes very large or very small: tanh(x) = 1 or -1
		- Then 1 - $tanh^2(x)$ = 0
		- So during backpropogation $grad_{local} = 0$

- The weights now receive almost no updates, causing the neuron to stop learning

- To overcome this we want the preactivation matrix of this to be near to zero. 
- So we make the input layer weights and biases nearer to zero by multiplying by smaller number:
	- W1 * 0.2
	- b1 * 0.01

# Kaiming Init:
- Instead of using magic numbers like 0.2, 0.01 to mutliply with the weights and biases
- We use kamining init more precisely: torch.nn.init.kaming_init which is:
	- std = gain / $(fan_{in})^{0.5}$

