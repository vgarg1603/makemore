# 1. Bigram Language Model:

1. I have created a dataset of indian names (male and female) from social media accounts in various dialects (Gujrati, Tamil, Urdu, Hindu), etc. of about 30K records
2. We detect probability of a letter coming after a given letter in adjacent pairs in a word (Bigram)

### Method:
1. We separate the adjacent pairs of letters by inserting '.' at start and end of each word then taking out the ***zip of combined word (incl '.') and combined word[1:]***
2. First create a matrix of size: ***no. of letters overall in the string*** 
3. inside the matrix each element at ith row and jth column represents:
	 ***first letter at ith row and second letter at jth column***

4. Create a mapping of each letter to a unique index name as stoi
5. Create mapping of unique index to each letter named as itos
6. #In the bigram matrix (N in the notebook) convert elements which denote no. of occurrences of first letter i followed by second letter j to a floating point number to operate in probabilities by calculating:
	# ***p(i, j) = p(i, j) / p(i).sum()***
7. To create a word we select a letter starting from 0th row using **torch.multinomial** which selects a letter based on the probability and a random generator g with replacement to re-use  letter afterwards. **NOTE: It returns integer equivalent of the letter using stoi**
			p = N[idx].float()
			p = p / p.sum()
		idx = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
8. After selecting first letter select a letter from row equivalent to selected letter in step 7
9. End this loop if row equivalent of current letter points to 0
10. Store the generated word

# LOSS Function:
We use Maximum Likelihood Estimation to calculate loss:
We take the product of each probability in the probability matrix [[#Method]](see step 7.)
And we have to maximise the maximum likelihood estimation.
GOAL: Maximise the likelihood estimation
equivalent to maximising the log likelihood 
equivalent to minimising the negative log likelihood
equivalent to minimising the average negative log likelihood

However if a pair say jq has probability 0 then log(0) = -INF. Hence negative log becomes +INF
To avoid this anomaly we usually add 1 to the in the N matrix [[#Method]] (see step 3) 
**AKA model smoothing**

# PyTorch IMPORTANT FUNCTIONS USED:

## 1. torch.Generator.manual_seed(_seed_) → [Generator](https://docs.pytorch.org/docs/2.12/generated/torch.Generator.html#torch.Generator "torch.Generator")[#](https://docs.pytorch.org/docs/2.12/generated/torch.Generator.html#torch.Generator.manual_seed "Link to this definition")

***Used for generating reproducible results for everyone using the notebook***

## 2. torch.multinomial(_input_, _num_samples_, _replacement=False_, _*_, _generator=None_, _out=None_)→ LongTensor[#](https://docs.pytorch.org/docs/2.12/generated/torch.multinomial.html#torch.multinomial "Link to this definition")
***Based on probabilities array selecting n_samples from the array specifying replacement for re-using letters and generator g for reproducible outputs***
Returns: An array of indexes chosen from the probabilities array

# MOST IMPORTANT FUNCTIONS FOR EFFICIENCY:
## 3. torch.sum(_input_, _dim_, _keepdim=False_, _*_, _dtype=None_) → [Tensor](https://docs.pytorch.org/docs/2.12/tensors.html#torch.Tensor "torch.Tensor")
***NOTE: If keepdim = False, the output tensor dimensions reduce by 1. i.e if input tensor has 2 dimensions ouput tensor will have only 1 dimension which may lead to issues in [[#4. Broadcasting Semantics]] leading to unexpected behaviour

## 4. Broadcasting Semantics:
- When iterating over the dimension sizes, starting at the trailing dimension, the dimension sizes must either be equal, one of them is 1, or one of them does not exist.
