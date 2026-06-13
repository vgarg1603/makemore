# Karpathy Zero to Hero

Combined notes from:

- `01 Micrograd From Scratch.md`
- `02.1 Makemore from scratch (Bigram).md`
- `02.2 Makemore from scratch (Bigram NN).md`
- `02.3 Makemore MLP.md`
- `02.4 Batch Normalization.md`

## Contents

1. [Micrograd From Scratch](#1-micrograd-from-scratch)
2. [Makemore from Scratch (Bigram)](#2-makemore-from-scratch-bigram)
3. [Makemore from Scratch (Bigram NN)](#3-makemore-from-scratch-bigram-nn)
4. [Makemore MLP](#4-makemore-mlp)
5. [Batch Normalization](#5-batch-normalization)

## 1. Micrograd From Scratch

### Derivative Function

$$ \frac{dy}{dx} = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h} $$

### Chain Rule

For a single neuron:

- `d(output) / d(output) = 1`
- `d(o) / d(n)` is the derivative of the activation function, where `n = x1w1 + x2w2 + b`
- `d(o) / d(b) = d(o) / d(n) * d(n) / d(b)`
- `d(o) / d(x1w1 + x2w2) = d(o) / d(n) * d(n) / d(x1w1 + x2w2)`
- `d(o) / d(x1w1) = d(o) / d(x1w1 + x2w2) * d(x1w1 + x2w2) / d(x1w1)`

Backpropagation can be applied recursively to measure how each weight and bias influences the final output and then update parameters using the gradient.

The core idea is:

$$
\frac{d\,\text{output}}{d\,\text{current state}} =
\frac{d\,\text{output}}{d\,\text{next state}}
\cdot
\frac{d\,\text{next state}}{d\,\text{current state}}
$$

To automatically perform backpropagation, call each node's `_backward` function in topological order.

### Implementing Backpropagation with PyTorch

- Initialize inputs like `torch.Tensor([-2.0])`
- Use `.double()` to convert default `float32` tensors to `float64` for consistency with Micrograd
- Use `torch.tanh(output)` for the activation function on `w1x1 + w2x2 + ... + b`

### Neuron Class

#### Initializing a Neuron

1. Pass the number of inputs (`nin`) into `Neuron(nin)`
2. Initialize one weight per input
3. Initialize the bias term `b`

#### Calling a Neuron: `Neuron(x)`

1. Compute `sum(w_i * x_i) + b`
2. Apply the activation function
3. Return the result

### Layer Class

#### Initializing a Layer

1. Provide the number of inputs `nin`
2. Provide the number of output neurons `nout`
3. Create `nout` neurons, each as `Neuron(nin)`

#### Calling a Layer: `Layer(x)`

Each neuron in the layer produces an output:

- `output_i = Neuron_i(x)`

### MLP (Multi-Layer Perceptron)

#### Initializing an MLP

1. Set the number of inputs to the first layer
2. Provide a list for the number of neurons in each layer

#### Calling an MLP

1. Pass `x` through each layer in sequence
2. Overwrite `x = layer(x)` after each layer
3. Return the final output

### Training a Neural Net

#### 1. Forward Pass

Calculate the loss, for example:

`(ypred - yactual) ** 2`

#### 2. Backward Pass

1. Zero all parameter gradients each iteration so old gradients do not accumulate
2. Call `loss.backward()` to compute gradients

#### 3. Parameter Update

Update each parameter, for example:

`p.data += -0.01 * p.grad`

## 2. Makemore from Scratch (Bigram)

### Bigram Language Model

1. Build a dataset of names
2. Model the probability of a letter following another letter using adjacent pairs

### Method

1. Insert `.` at the start and end of each word
2. Take adjacent pairs using `zip(word, word[1:])`
3. Create a matrix where row `i` and column `j` track how often letter `i` is followed by letter `j`
4. Build `stoi` (string-to-index) and `itos` (index-to-string) mappings
5. Convert the count matrix into probabilities by normalizing each row:

`p(i, j) = p(i, j) / p(i).sum()`

### Sampling

1. Start from the `.` token row
2. Use `torch.multinomial` to sample the next letter from the row probability distribution
3. Move to the sampled letter's row and repeat
4. Stop when the sampled index is `0` (the end token)
5. Store the generated word

Example:

```python
p = N[idx].float()
p = p / p.sum()
idx = torch.multinomial(
    p,
    num_samples=1,
    replacement=True,
    generator=g,
).item()
```

### Loss Function

Use Maximum Likelihood Estimation:

- Maximize likelihood
- Equivalent to maximizing log likelihood
- Equivalent to minimizing negative log likelihood
- Equivalent to minimizing average negative log likelihood

If a pair has probability `0`, then `log(0)` becomes `-inf`, so the negative log likelihood becomes `+inf`.

To avoid this, add `1` to the count matrix before normalization. This is model smoothing.

### Important PyTorch Functions

#### `torch.Generator.manual_seed(seed)`

Used to generate reproducible results.

#### `torch.multinomial(input, num_samples, replacement=False, generator=None)`

Selects sample indices from a probability distribution.

- `replacement=True` allows reuse
- `generator=g` makes the result reproducible

#### `torch.sum(input, dim, keepdim=False, dtype=None)`

If `keepdim=False`, the reduced dimension disappears. That can create broadcasting issues later.

#### Broadcasting Semantics

When aligning tensor shapes from the trailing dimension:

- Dimensions must match, or
- One of them must be `1`, or
- One of them must not exist

## 3. Makemore from Scratch (Bigram NN)

### Bigram Neural Net

1. Initialize a weight matrix `W` of shape `(28, 28)`
2. The `28` classes correspond to `26` letters plus `.` and `-`

Use:

`torch.randn((28, 28), generator=g, requires_grad=True)`

### Forward Pass

1. `xs` contains the first letter in each pair
2. `ys` contains the target next letter
3. One-hot encode `xs` into shape `(num_examples, 28)`
4. Compute logits:

`logits = xenc @ W`

This plays the same role as the bigram count matrix from the previous section.

5. Convert logits into counts:

`counts = logits.exp()`

6. Normalize into probabilities:

`p = counts / counts.sum(1, keepdims=True)`

7. Compute the loss:

`loss = -p[torch.arange(len(xs)), ys].log().mean()`

This is the negative average log likelihood.

### Backward Pass

1. Set `W.grad = None`
2. Call `loss.backward()`

### Optimization

Update:

`W.data += -learning_rate * W.grad`

### Key PyTorch Functions

- `torch.Generator.manual_seed(...)`
- `torch.multinomial(...)`
- `torch.randn((28, 28), generator=g, requires_grad=True)`

## 4. Makemore MLP

### Dataset

The dataset contains Hindi names of girls and boys from different cultures.

Split the data as:

- `Xtrain`: 80%
- `Xdev`: 10%
- `Xtest`: 10%

`X` stores context windows of `4` token indices.

`Y` stores the next letter corresponding to each context.

### Input Layer

- `C` is an embedding table of shape `(28, embedding_dim)`
- `emb = C[X]`
- For each 4-character context, each token is replaced by its embedding vector

So:

- `emb` has shape `(batch_size, block_size, embedding_dim)`

### Hidden Layer

- `W1` shape: `(block_size * embedding_dim, hidden_neurons)`
- `b1` shape: `(hidden_neurons,)`

### Output Layer

- `W2` shape: `(hidden_neurons, 28)`
- `b2` shape: `(28,)`

### Training the MLP

#### Mini-batch Construction

```python
ix = torch.randint(0, Xtrain.shape[0], (64,))
```

Train on 64 rows at a time.

#### Forward Pass

```python
emb = C[Xtrain[ix]]
h = torch.tanh(emb.view(-1, block_size * embedding_dim) @ W1 + b1)
logits = h @ W2 + b2
loss = F.cross_entropy(logits, Ytrain[ix])
```

#### Backward Pass

1. Set each parameter gradient to `None`
2. Call `loss.backward()`

#### Update Step

Use a learning-rate schedule such as:

- `0.1` for early iterations
- `0.01` later
- `0.001` near the end

Then update:

`p.data += -lr * p.grad`

### Calculating Validation Loss

```python
emb = C[Xdev]
h = torch.tanh(emb.view(-1, block_size * embedding_dim) @ W1 + b1)
logits = h @ W2 + b2
loss = F.cross_entropy(logits, Ydev)
print(loss.item())
```

### Viewing Letter Embeddings in 2D

```python
plt.figure(figsize=(8, 8))
plt.scatter(C[:, 0].data, C[:, 1].data, s=200)
for i in range(C.shape[0]):
    plt.text(C[i, 0].item(), C[i, 1].item(), itos[i], ha="center", va="center", color="white")
plt.grid("minor")
```

### Sampling from the Model

```python
for _ in range(20):
    out = []
    context = [0] * 4

    while True:
        emb = C[torch.tensor([context])]
        h = torch.tanh(emb.view(1, -1) @ W1 + b1)
        logits = h @ W2 + b2
        probs = F.softmax(logits, dim=1)
        ix = torch.multinomial(probs, num_samples=1, generator=g).item()
        context = context[1:] + [ix]
        out.append(ix)
        if ix == 0:
            break

    print("".join(itos[i] for i in out))
```

### Hyperparameter Tuning

- Change `block_size`
- Change embedding dimension
- Change number of hidden neurons
- Try different learning rates
- Try different batch sizes

### Common Training Problems

#### 1. Initial Loss Is Too High

If all letters are equally likely:

`-log(1/27) = 3.298`

If the initial loss is much larger, the output logits are badly scaled.

To improve this:

- Initialize `W2` and `b2` closer to zero
- That makes the initial probabilities more uniform

#### 2. Dead Neurons

A neuron can stop learning when its activation saturates.

For `tanh`:

`derivative = 1 - tanh(x)^2`

If `x` becomes very large or very small:

- `tanh(x)` becomes `1` or `-1`
- The derivative becomes close to `0`
- Gradients vanish during backpropagation

To reduce this risk:

- Keep pre-activations closer to zero
- Initialize `W1` and `b1` with smaller values, such as:
  - `W1 * 0.2`
  - `b1 * 0.01`

### Kaiming Initialization

Instead of hand-picked constants like `0.2` or `0.01`, use Kaiming initialization:

`std = gain / sqrt(fan_in)`

For example:

`torch.nn.init.kaiming_normal_(...)`

## 5. Batch Normalization

We do not want the pre-activation matrix `hpreact` to be:

- Too low, which leads to very weak activation
- Too high, which saturates `tanh` and can kill gradients

So we want `hpreact` to be normalized and roughly Gaussian.

### Batch Normalization Steps

```python
bnmean = hpreact.mean(dim=0, keepdim=True)
bnstd = hpreact.std(dim=0, keepdim=True)
hpreact = bngain * (hpreact - bnmean) / (bnstd + bnbias)
h = hpreact.tanh()
logits = h @ W2 + b2
```

### Key Idea

- Normalize the hidden pre-activations
- Keep activations in a healthy range
- Improve optimization stability

