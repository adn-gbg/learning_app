# AI Engineering, Research and Ops: A Focus-Friendly Field Guide

Written for one learner: a data scientist who knows traditional ML, wants to understand AI engineering, AI research and AI ops, is not a math savant, has trouble holding attention on long text, and owns an **NVIDIA RTX 3070 Ti (8 GB video memory) with 32 GB RAM**.

The topic list follows the five courses on fanout.sh, as seen on 16 December 2026: AI Engineering (43 lessons), AI Research (108), Inference Engineering (55), System Design (200) and ML Math (47). Related lessons share one card. **Appendix A** lists every lesson and the card that covers it. All explanations here are original text, written from the lesson titles and standard knowledge of each topic. The site's lesson text was not copied or read. The free sources under each card are for going deeper and checking.

Each card has two layers: a **short version** you can finish in a few minutes, and a **Deep dive** you open when you want to really understand it. Under each deep dive, **Read for this card** lists the files that were actually opened while writing that card. A card that says "Written from general knowledge" was not checked against a source.

---

## How to use this guide

1. **One card at a time.** The short version is 2 to 4 minutes, the deep dive about 5 more, plus time to run the code. Stop after one layer if that is all you have. That counts.
2. Read **Big idea** first. If it already makes sense, skim the rest.
3. Answer the **Check** question before looking at the answer. Recalling something fixes it in memory far better than re-reading it.
4. Cards with ⭐ are the **core path**: the table below gives their order. Read the rest when a project needs them.
5. Never read more than three cards without typing some code.
6. Do not open the source links while reading a card. Collect them for later, or you will have 30 tabs.

**A 25-minute session:** one card with its deep dive (10 min), answer the checks (3 min), run or change its code (12 min).

## Running the code in the deep dives

```bash
pip install numpy pandas scikit-learn torch flask transformers sentence-transformers faiss-cpu
```

The examples are small and run on a laptop CPU. **E-01, E-02 and I-05 download a model** the first time, and **I-06 needs a local model server running**. Those four were only tried with stand-in models, so expect to adjust names or versions.

## The three jobs you are learning

| Job | The question it answers | Daily work |
|---|---|---|
| AI research | "Can we make the model better, and how do we know?" | Read papers, form a hypothesis, run a controlled experiment, report honestly |
| AI engineering | "Can we build something useful with a model?" | Prompts, retrieval, tools, agents, evaluation |
| AI ops | "Can it run reliably and cheaply?" | Serving, deployment, monitoring, cost, rollback |

Your traditional ML habits carry over: train/test splits, leakage checks, baselines, and picking a metric before looking at results. What is new is that the model is huge, you usually do not train it from scratch, and its output is free text, which is harder to score.

## Core path (about 8 weeks at 45 to 60 minutes a day with short versions; 10 to 12 weeks with every core deep dive)

| Week | Read these cards | Build |
|---|---|---|
| 1 | M-04, M-06, M-09, R-02, R-05 | Tensors in PyTorch, one neuron from scratch |
| 2 | E-01, E-06, E-07, E-09, E-10, E-11 | Tiny GPT (nanoGPT) on your GPU |
| 3 | E-02, E-04, E-05, E-08, S-17 | Project 1: retrieval part |
| 4 | E-17, E-18, E-19, R-19 | Project 1: agent and evaluation |
| 5 | R-20, R-21, R-22, I-13 | Project 2: fine-tuning |
| 6 | I-01, I-02, I-05, I-08, I-09 | Serve your model and benchmark it |
| 7 | R-24, R-25, R-27, S-15, S-24, S-25 | Project 3: package, deploy, monitor |
| 8 | R-28, M-13, M-15 | Write up one small experiment like a paper |

Card codes: **M** = math, **E** = AI engineering, **R** = AI research, **I** = inference, **S** = system design.

## Your hardware, in one minute

| Fits on the 3070 Ti | Needs care | Does not fit |
|---|---|---|
| Models of about 3 to 4 billion parameters in 4-bit, with room for context | 7 to 9 billion parameter models in 4-bit: short context only | 13B+ models at usable speed |
| Embedding and reranker models | QLoRA fine-tuning 7 to 8B: tiny batch, short sequences | Full fine-tuning of billion-parameter models |
| QLoRA fine-tuning of 3 to 4B models | Running a language model and an embedder at once | Training a useful LLM from scratch |
| Training a small GPT of a few million parameters | FP8 inference: your card (Ampere generation) has no FP8 hardware | Real multi-GPU work (read about it, or try it on a free two-GPU notebook) |

Memory rule of thumb: **weights in GB ≈ parameters in billions × bytes per parameter**. 16-bit = 2 bytes, 8-bit = 1, 4-bit ≈ 0.55 to 0.65. Then leave 1.5 to 3 GB for the KV cache and overhead.

If you use Windows, run everything inside WSL2 (Ubuntu). Most GPU tools assume Linux.

---

# Part 1: ML Math (the parts you actually use)

Do not read this part front to back. Read the ⭐ cards, then return when another card sends you here.

### M-01 Sets: the language of "which things"
**Covers:** ml-math 01.01 Introduction to set theory; ml-math 01.02 Set operations; ml-math 01.03 Properties of sets

**Big idea:** A set is a collection of distinct things, and most ML definitions start by saying which set something lives in.

`x ∈ ℝ^768` reads "x is a list of 768 real numbers". That is all it means. `{x : x > 0}` is **set-builder notation**: "all x such that x is positive". Union (A ∪ B) is "in either", intersection (A ∩ B) is "in both", and the **Cartesian product** A × B is every possible pair, like a grid of all hyperparameter combinations. An **indicator function** 1[condition] is 1 when the condition is true and 0 otherwise. Accuracy is just the average of an indicator.

Two words show up in loss functions. **argmax** answers "which input gives the biggest value", while max answers "what is the biggest value". **Supremum** and **infimum** are "the ceiling" and "the floor" of a set even when no element actually touches them: the numbers below 1 have supremum 1 but no maximum. **Interior** points have breathing room inside a set; **boundary** points sit on the edge, which matters when an optimizer is constrained.

**Math in plain words:** scores = [2, 9, 4]. max = 9. argmax = position 1 (counting from 0). A classifier outputs argmax, not max.

**Check:** What is 1[3 > 5] + 1[2 = 2]? → *1. The first is false (0), the second true (1).*

> **Build this:** "Venn playground". Two draggable circles filled with dots. Buttons for ∪, ∩, difference highlight the matching dots and show the set-builder sentence.

**Free sources:** [Book of Proof](https://richardhammack.github.io/BookOfProof/); [Mathematics for Machine Learning](https://mml-book.github.io/)

#### Deep dive

##### How it works
Think of a set as the answer to "which things are allowed here?". Two rules define it: order does not matter, and nothing appears twice. `{1, 2, 3}` and `{3, 2, 1}` are the same set. A list or a column of data is different, because order and repeats matter there.

Papers use a handful of named sets again and again. ℝ is all real numbers. ℝ^d is every list of d real numbers, so an embedding lives in ℝ^768. {0, 1} is the label set of a binary classifier. ℝ^(m×n) is every table of numbers with m rows and n columns. When you read `f: ℝ^d → [0, 1]`, say it aloud: "f takes d numbers and returns one number between 0 and 1". That single line tells you the input shape and the output range of a model.

The operations are the ones you know from SQL. **Union** is like combining two tables and removing duplicates. **Intersection** is like an inner join on identical rows. **Difference** A \ B means "in A but not in B". **Subset** A ⊆ B means everything in A is also in B.

The **size** of a set is written |A|. The formula |A ∪ B| = |A| + |B| − |A ∩ B| stops you counting the overlap twice. It appears directly in the **Jaccard similarity**, |A ∩ B| ÷ |A ∪ B|, used to compare two sets of tokens or two sets of retrieved documents.

##### Worked example
A retrieval system returns documents {1, 4, 7, 9}. The truly relevant ones are {4, 9, 12}.

- Intersection: {4, 9}, size 2.
- Union: {1, 4, 7, 9, 12}, size 5.
- Precision = 2 ÷ 4 = 0.5 (share of what you returned that is relevant).
- Recall = 2 ÷ 3 ≈ 0.67 (share of relevant items you found).
- Jaccard = 2 ÷ 5 = 0.4.

So precision and recall are just sizes of intersections divided by sizes of sets. Once you see that, confusion matrices become a picture of two overlapping circles.

##### In code
```python
found = {1, 4, 7, 9}
relevant = {4, 9, 12}
both = found & relevant
print(both)
print(len(both) / len(found), len(both) / len(relevant))
print(len(both) / len(found | relevant))
print(found - relevant)
```
`&` is intersection, `|` is union, `-` is difference. The last line prints the false positives.

##### When to use it
Use set thinking whenever you check data splits. The train and test ID sets should have an empty intersection; if they do not, you have leakage. Use it to compare two model versions too: the cases one catches and the other misses are two set differences, and reading them teaches you more than one overall score.

##### Common mistakes
- Treating "max" and "argmax" as the same thing. One is a value, the other is the input that gives it.
- Forgetting that converting a list to a set silently removes duplicates, which can hide repeated rows.
- Reading ℝ^768 as "768 vectors". It is the space of vectors that each have 768 numbers.

##### Check yourself
1. What does `x ∈ {0, 1}^10` mean? → *x is a list of 10 values, each 0 or 1.*
2. Train IDs and test IDs share 3 elements. What is wrong? → *The intersection should be empty; those rows leak.*
3. |A| = 10, |B| = 6, |A ∩ B| = 4. What is |A ∪ B|? → *12.*

##### Read for this card
Written from general knowledge.

---

### M-02 Logic: true, false and "if... then"
**Covers:** ml-math 02.01 Statements, predicates and truth; ml-math 02.02 Conditional logic; ml-math 02.03 Boolean algebra

**Big idea:** Logic is the rulebook for conditions, and you already use it every time you filter a DataFrame.

A **statement** is true or false. A **predicate** is a statement with a blank in it, such as "x > 10", which becomes true or false once you fill the blank. `∀` means "for all" and `∃` means "there exists". **Boolean algebra** combines truth values with AND, OR and NOT. De Morgan's law is the one worth memorising: NOT (A AND B) = (NOT A) OR (NOT B).

The trap is the **conditional**. "If P then Q" is only false when P is true and Q is false. It does not promise the reverse. "If the model overfits, test loss is high" does not mean high test loss proves overfitting. The **contrapositive** (if not Q then not P) is always equally true. This matters when you read experiment conclusions.

**Check:** "If it is fine-tuned, it follows the format." The model ignores the format. What can you conclude? → *It was not fine-tuned (the contrapositive), assuming the rule really holds.*

> **Build this:** "Truth-table toggler". Switches for P and Q, live output for AND, OR, NOT, IF-THEN, with the failing row of IF-THEN highlighted in red.

**Free sources:** [Book of Proof](https://richardhammack.github.io/BookOfProof/)

#### Deep dive

##### How it works
Logic gives you exact words for conditions. A **truth table** lists every combination of inputs and the result. For AND, the result is true only when both are true. For OR, it is true when at least one is true. NOT flips the value.

The conditional P → Q surprises people. Read it as a promise: "if P happens, I guarantee Q". The promise is broken only when P happens and Q does not. When P is false, nothing was promised, so the statement counts as true.

Four forms get mixed up. For "if it is fraud, the rule fires":

| Form | Sentence | Same meaning as the original? |
|---|---|---|
| Original | fraud → fires | yes |
| Converse | fires → fraud | no |
| Inverse | not fraud → not fires | no |
| Contrapositive | not fires → not fraud | yes |

The converse is about precision; the original is about recall. A rule can have the original nearly true (catches all fraud) and the converse badly false (mostly false alarms).

**Quantifiers** say how widely a claim applies. ∀x means "for every x". ∃x means "at least one x". Negating them swaps them: "not every case is handled" means "there exists a case that is not handled". That is how you disprove a claim: one counterexample is enough.

##### Worked example
You want rows that are **not** (young AND high-amount). De Morgan says this equals (not young) OR (not high-amount).

Take four rows: (young, high), (young, low), (old, high), (old, low). Only the first is excluded. The other three satisfy "not young or not high". A common bug is writing "not young AND not high", which keeps only the fourth row and silently drops two thirds of what you wanted.

##### In code
```python
import itertools
for p, q in itertools.product([True, False], repeat=2):
    implies = (not p) or q
    print(p, q, implies, (not (p and q)) == ((not p) or (not q)))
```
The third column is P → Q, written as (not P) or Q. The last column is True on every row, which proves De Morgan's law by checking all cases. In pandas, use `~`, `&` and `|`, and put brackets around each condition.

##### When to use it
Use it to write rule engine conditions, to filter data, and to read conclusions in papers. When an abstract says "our method improves results when data is scarce", ask: does that say anything about plentiful data? It does not. It also helps in testing: to show an invariant such as "every answer has a citation" is false, find one answer without one.

##### Common mistakes
- Concluding the converse: "high test loss, so it must be overfitting". It could be a broken pipeline or a shifted distribution.
- Using Python `and` on pandas Series, which raises an error; use `&`.
- Forgetting that NOT turns "all" into "at least one is not", rather than "none".

##### Check yourself
1. Negate "all alerts were reviewed". → *At least one alert was not reviewed.*
2. "If it rains, the road is wet." The road is wet. Did it rain? → *Not necessarily; that is the converse.*
3. Simplify NOT (A OR B). → *(NOT A) AND (NOT B).*

##### Read for this card
Written from general knowledge.

---

### M-03 Linear systems: many equations at once
**Covers:** ml-math 03.01 Lines, planes and geometric constraints; ml-math 03.02 Determinants and singularity; ml-math 03.03 Solving linear systems by row reduction; ml-math 03.04 Matrix invertibility; ml-math 03.05 Affine transformations

**Big idea:** A matrix equation Ax = b asks "which input x produces output b?"

Each equation is a line (2D), a plane (3D) or a hyperplane (more). The solution is where they all cross: one point, no point, or infinitely many. **Row reduction** is the school method of eliminating variables, written as a table. A square matrix is **invertible** when you can undo it. The **determinant** measures how much the matrix stretches area or volume; if it is 0, the space was flattened and cannot be un-flattened. Such a matrix is **singular**. In your tabular work, this is what perfectly collinear features do to linear regression.

An **affine transformation** is "multiply by a matrix, then shift": y = Wx + b. That is exactly one neural network layer before the activation. Stacking affine layers alone gives another affine layer, which is why networks need non-linear activations between them.

**Math in plain words:** x + y = 3 and x − y = 1. Add them: 2x = 4, so x = 2, y = 1.

**Check:** Why can't two identical features give unique regression weights? → *The matrix is singular: many weight pairs give the same predictions.*

> **Build this:** "Grid warper". Sliders for the four entries of a 2×2 matrix and a shift vector. A grid and a unit square deform live; determinant shown as the square's area.

**Free sources:** [Immersive Linear Algebra](https://immersivemath.com/ila/index.html); [3Blue1Brown linear algebra](https://www.3blue1brown.com/?topic=linear-algebra)

#### Deep dive

##### How it works
A system such as 2x + y = 5 and x − y = 1 asks for values that satisfy both at once. In matrix form it is Ax = b: A holds the numbers in front of the unknowns, x holds the unknowns, b holds the right-hand sides.

**Row reduction** (Gaussian elimination) uses three safe moves: swap two equations, multiply one by a non-zero number, and add a multiple of one to another. None of them changes the solutions. You use them to remove unknowns one at a time until the answer can be read off from the bottom up.

The **determinant** of a 2×2 matrix [[a, b], [c, d]] is ad − bc. It is the area of the shape that the unit square turns into. Zero area means the matrix squashed the plane onto a line. Different inputs now land on the same output, so there is no way back: the matrix has no inverse.

In floating point, "exactly zero" rarely happens. A matrix can be nearly singular: tiny changes in b then cause huge changes in x. The **condition number** measures that sensitivity. Highly correlated features give a large condition number and unstable regression coefficients.

##### Worked example
Solve 2x + y = 5 and x − y = 1.

1. Add the two equations: 3x = 6, so x = 2.
2. Put x = 2 into the second: 2 − y = 1, so y = 1.
3. Check the first: 2·2 + 1 = 5. Correct.

The determinant is (2)(−1) − (1)(1) = −3. It is not zero, so there is exactly one solution. Now change the second equation to 4x + 2y = 10. It is just the first one doubled. The determinant becomes (2)(2) − (1)(4) = 0, and every point on the line 2x + y = 5 is a solution.

##### In code
```python
import numpy as np
A = np.array([[2.0, 1.0], [1.0, -1.0]])
b = np.array([5.0, 1.0])
print(np.linalg.solve(A, b))
print(np.linalg.det(A), np.linalg.cond(A))
near = np.array([[1.0, 1.0], [1.0, 1.0001]])
print(np.linalg.solve(near, [2.0, 2.0001]), np.linalg.solve(near, [2.0, 2.0002]))
```
The last line shows the danger. A change of 0.0001 in b moves the answer from (1, 1) to (0, 2).

##### When to use it
Call `solve` or `lstsq` rather than computing an inverse; it is faster and more accurate. Think about this card when coefficients flip sign between retrains, or when a solver warns about a singular matrix. The affine layer y = Wx + b is the same object, used forwards instead of solved backwards.

##### Common mistakes
- Computing `inv(A) @ b` by habit.
- Keeping both a one-hot encoding of every category and an intercept, which makes columns dependent.
- Assuming a solution always exists. With more equations than unknowns there is usually none, and you want the closest one (card M-08).

##### Check yourself
1. What does determinant 0 tell you? → *The matrix flattens space and cannot be inverted.*
2. Why do two stacked affine layers add nothing? → *W₂(W₁x + b₁) + b₂ is again one affine map.*
3. Coefficients swing wildly between samples. A likely cause? → *Nearly collinear features (ill-conditioned matrix).*

##### Read for this card
Written from general knowledge.

---

### M-04 ⭐ Vectors, matrices and spaces
**Covers:** ml-math 04.01 Vectors, spans and dependence; ml-math 04.02 Subspaces, columns and null spaces; ml-math 04.03 Bases as coordinate systems; ml-math 04.04 Dimension, rank and nullity

**Big idea:** A vector is a list of numbers you can also picture as an arrow, and a matrix is a machine that moves arrows.

In AI, everything becomes a vector: a word, an image patch, a customer. The **span** of some vectors is every point you can reach by scaling and adding them. If one vector can be built from the others, the set is **linearly dependent**: it carries no new direction. A **basis** is a minimal set of directions that reaches everything, and the number of them is the **dimension**.

**Rank** is how many independent directions a matrix really keeps. The **null space** is what gets crushed to zero. Rank is the key to LoRA (card R-20): you change a big model with a small **low-rank** update, meaning it only moves things along a few directions.

**In practice:** Your customer table is already a matrix: one row per customer, one column per feature. A neural layer multiplies it by another matrix to build new columns that mix the old ones. When you read model code, write the shape next to every variable. Most confusion disappears once you see that (batch, 768) times (768, 256) gives (batch, 256): each row now has 256 new features.

**Math in plain words:** A matrix of shape (3, 2) takes a 2-number vector and returns a 3-number vector. For matrix multiplication (m × n)·(n × p) = (m × p): the inner sizes must match and then disappear.

**Check:** A 1000×1000 matrix equals A·B where A is 1000×8 and B is 8×1000. Its rank is at most? How many numbers are stored? → *Rank at most 8; 16,000 numbers instead of 1,000,000.*

> **Build this:** "Span explorer". Drag two arrows in a plane; the reachable area shades in. When the arrows line up, the area collapses to a line and a "rank 1" badge appears.

**Free sources:** [3Blue1Brown linear algebra](https://www.3blue1brown.com/?topic=linear-algebra); [Mathematics for Machine Learning](https://mml-book.github.io/)

#### Deep dive

##### How it works
A matrix does its work column by column. To compute Ax, take x's first number times A's first column, plus x's second number times the second column, and so on. So the output is always a **mix of the columns**. Everything A can ever produce is the span of its columns, called the **column space**.

That gives three ideas one home:

- **Rank** = the dimension of the column space: how many truly different output directions exist.
- **Null space** = all inputs that give zero output. Information along these directions is lost.
- **Rank + null space dimension = number of columns.** Every input direction is either kept or crushed.

Matrix multiplication AB means "apply B, then A". Order matters: AB and BA are usually different, and often one of them is not even a legal shape.

A single row of a weight matrix has a picture too. The points where w·x equals some threshold form a flat boundary, a **hyperplane**, at right angles to w. On one side the neuron is above threshold, on the other side below. A linear classifier is one such cut. A deep network keeps moving the points until a simple cut can separate them.

##### Worked example
A = [[1, 2], [2, 4], [3, 6]] has shape 3×2.

The second column is twice the first, so only one direction is new: rank = 1. The input [2, −1] gives 2·column1 − 1·column2 = 0, so it lies in the null space. Check: rank 1 + null dimension 1 = 2 columns.

Now count parameters. A full 1000×1000 matrix has 1,000,000 numbers. A rank-8 version written as B (1000×8) times C (8×1000) has 16,000. That is 1.6% of the size, and it is exactly the trick behind LoRA.

##### In code
```python
import numpy as np
A = np.array([[1, 2], [2, 4], [3, 6]])
print(np.linalg.matrix_rank(A))
print(A @ np.array([2, -1]))
X = np.random.randn(32, 768)
W = np.random.randn(768, 256)
print((X @ W).shape)
B, C = np.random.randn(1000, 8), np.random.randn(8, 1000)
print(np.linalg.matrix_rank(B @ C), B.size + C.size)
```
Read the shapes aloud as you go: 32 rows of 768 features become 32 rows of 256 features.

##### When to use it
Use shape checking every time you write or read model code. Use rank thinking when features are redundant, when you compress embeddings, or when you read about low-rank adapters. Use the hyperplane picture to explain why a linear model cannot separate a circle from the ring around it.

##### Common mistakes
- Mixing up `*` (element by element) and `@` (matrix product) in NumPy and PyTorch.
- Silent broadcasting: adding a (32, 1) array to a (32,) array gives (32, 32) with no error.
- Thinking more columns always means more information. Duplicated columns add none.

##### Check yourself
1. Shapes (8, 512) @ (512, 64) give? → *(8, 64).*
2. A 5-column matrix has rank 3. Null space dimension? → *2.*
3. What is at right angles to w? → *The decision boundary w·x = constant.*

##### Read for this card
- [d2l-ai/d2l-en: geometry-linear-algebraic-ops.md](https://github.com/d2l-ai/d2l-en/blob/HEAD/chapter_appendix-mathematics-for-deep-learning/geometry-linear-algebraic-ops.md): hyperplanes and linear transformations

---

### M-05 Eigenvectors and spectral decomposition
**Covers:** ml-math 05.01 Invariant directions and spectra; ml-math 05.02 Spectral decomposition

**Big idea:** Some directions survive a matrix without rotating; they only stretch.

If Av = λv, then v is an **eigenvector** and λ (lambda) is its **eigenvalue**, the stretch factor. The set of eigenvalues is the **spectrum**. For a symmetric matrix (like a covariance matrix) you can write A = QΛQᵀ: rotate into the eigen-directions, stretch each one, rotate back. That is **spectral decomposition**.

Why care? Applying a matrix repeatedly multiplies by λ repeatedly. If λ > 1 values explode, if λ < 1 they vanish. This is the intuition behind exploding and vanishing gradients, and why normalisation layers exist.

**Math in plain words:** A = [[2,0],[0,0.5]]. The x-axis is stretched by 2, the y-axis halved. After 10 applications: x ×1024, y ×0.001.

**Check:** Which eigenvalue size keeps a repeated signal stable? → *Close to 1 in absolute value.*

> **Build this:** "Stubborn arrows". A circle of arrows is transformed by a 2×2 matrix; arrows that do not rotate glow. A "repeat ×10" button shows explosion or collapse.

**Free sources:** [Setosa: eigenvectors](https://setosa.io/ev/eigenvectors-and-eigenvalues/); [3Blue1Brown linear algebra](https://www.3blue1brown.com/?topic=linear-algebra)

#### Deep dive

##### How it works
Most vectors change direction when a matrix is applied. An eigenvector does not: it only gets longer, shorter or flipped. To find them, rewrite Av = λv as (A − λI)v = 0. A non-zero v can be crushed to zero only if (A − λI) is singular, so its determinant must be zero. Solving that equation gives the eigenvalues; then each eigenvalue gives its eigenvectors.

If there are enough independent eigenvectors, put them as columns of V and the eigenvalues on the diagonal of Λ. Then A = VΛV⁻¹. Powers become easy: A¹⁰ = VΛ¹⁰V⁻¹, because the V⁻¹V pairs in the middle cancel. You only raise the individual numbers to the power.

Symmetric matrices are the friendly case: eigenvalues are real and eigenvectors are at right angles, so V⁻¹ = Vᵀ. Covariance matrices are symmetric. Their eigenvectors are the directions in which data varies, and eigenvalues are how much. That is PCA (card M-08).

Not every matrix behaves nicely. A rotation in 2D turns every real vector, so it has no real eigenvectors.

##### Worked example
A = [[2, 1], [2, 3]].

1. det(A − λI) = (2 − λ)(3 − λ) − 2 = λ² − 5λ + 4 = (λ − 4)(λ − 1).
2. Eigenvalues: 4 and 1.
3. For λ = 4: −2x + y = 0, so v = [1, 2].
4. For λ = 1: x + y = 0, so v = [1, −1].
5. Check: A·[1, 2] = [4, 8] = 4·[1, 2].

Apply A many times to almost any vector and the λ = 4 direction wins, because 4¹⁰ is about a million while 1¹⁰ is 1. Repeating "multiply, then rescale to length 1" finds that top direction. This is **power iteration**, the idea inside PageRank.

##### In code
```python
import numpy as np
A = np.array([[2.0, 1.0], [2.0, 3.0]])
values, vectors = np.linalg.eig(A)
print(values)
v = np.array([1.0, 0.0])
for _ in range(20):
    v = A @ v
    v /= np.linalg.norm(v)
print(v, v @ A @ v)
```
The loop ends near [0.447, 0.894], which is [1, 2] scaled to length 1, with value 4.

##### When to use it
Think of eigenvalues when something is applied repeatedly: recurrent networks, long chains of layers, iterative algorithms, graph importance scores. For non-square matrices use SVD instead (card M-07).

##### Common mistakes
- Expecting `eig` to return your scaling. It returns unit vectors, and the sign is arbitrary.
- Using `eig` on a symmetric matrix when `eigh` is faster and returns sorted, real values.
- Reading a single large eigenvalue as "one important feature". It is one important **combination** of features.

##### Check yourself
1. All eigenvalues are 0.5. What happens after many applications? → *Everything shrinks towards zero.*
2. Why is A¹⁰ cheap after decomposition? → *Only the eigenvalues are raised to the power.*
3. What do a covariance matrix's eigenvectors point along? → *The directions of greatest and least variation.*

##### Read for this card
- [d2l-ai/d2l-en: eigendecomposition.md](https://github.com/d2l-ai/d2l-en/blob/HEAD/chapter_appendix-mathematics-for-deep-learning/eigendecomposition.md): definition, finding eigenvalues, powers of matrices

---

### M-06 ⭐ Dot product, norms and projection
**Covers:** ml-math 06.01 Geometry from inner products; ml-math 06.02 Orthogonal structure; ml-math 06.03 Projection and orthonormalization

**Big idea:** The dot product measures how much two vectors point the same way. It powers attention and vector search.

Multiply matching entries and add: a · b = Σ aᵢbᵢ. A large positive value means "similar direction", zero means **orthogonal** (at right angles, unrelated), negative means opposite. The **norm** ‖a‖ is the length of a vector. **L2** is straight-line length; **L1** is the sum of absolute values. Dividing the dot product by both lengths gives **cosine similarity**, which ignores length and keeps only direction.

**Projection** is the shadow one vector casts on another: the closest point you can reach using only that direction. **Orthonormal** vectors are all length 1 and at right angles to each other, which makes projections trivial. **Gram-Schmidt** is the recipe for turning any independent set into an orthonormal one by subtracting shadows.

**In practice:** Semantic search is exactly this card run a million times: turn the question into a vector, take the dot product with every document vector and keep the largest. Attention does the same between the words of one sentence. If two libraries give different rankings for the same vectors, check whether one normalises to length 1 and the other does not. That single difference is a very common source of odd results.

**Math in plain words:** a = [1, 2], b = [3, 0]. a · b = 3. ‖a‖ = √5 ≈ 2.24, ‖b‖ = 3. Cosine = 3 / (2.24 × 3) ≈ 0.45.

**Check:** Two embeddings are normalised to length 1. Is cosine different from dot product? → *No. They are identical.*

> **Build this:** "Shadow lamp". Drag two arrows; see the projection shadow, the dot product and cosine update, and the colour turn from green (similar) to red (opposite).

**Free sources:** [Mathematics for Machine Learning](https://mml-book.github.io/); [3Blue1Brown linear algebra](https://www.3blue1brown.com/?topic=linear-algebra)

#### Deep dive

##### How it works
The dot product has two readings that give the same number. The arithmetic one: multiply matching entries and add. The geometric one: ‖a‖ · ‖b‖ · cos θ, where θ is the angle between the arrows. So the result grows with both lengths and with alignment.

A **norm** is any sensible measure of size. It must be zero only for the zero vector, must scale when you scale the vector, and must obey the triangle inequality (a detour is never shorter than the direct path). L2 squares entries, so large ones dominate. L1 adds absolute values, so it is less sensitive to outliers and, used as a penalty, tends to push weights to exactly zero.

Projection of a onto b is (a·b ÷ b·b) × b. The leftover, a minus that projection, is at right angles to b. This split into "explained part" and "residual" is the heart of regression.

Three similarity measures are used in vector search: dot product, cosine and Euclidean distance. For vectors of length 1 they rank identically, because ‖a − b‖² = 2 − 2(a·b). That is why many systems normalise embeddings once and then use the cheap dot product.

##### Worked example
Query q = [1, 1]. Document A = [2, 2]. Document B = [5, 0].

| | dot | length | cosine |
|---|---|---|---|
| A | 4 | 2.83 | 1.00 |
| B | 5 | 5.00 | 0.71 |

The dot product prefers B, because B is long. Cosine prefers A, because A points exactly the same way as the query. Neither is wrong; they answer different questions. Use the one your embedding model was trained with.

##### In code
```python
import numpy as np
q = np.array([1.0, 1.0])
docs = np.array([[2.0, 2.0], [5.0, 0.0]])
dot = docs @ q
cos = dot / (np.linalg.norm(docs, axis=1) * np.linalg.norm(q))
print(dot, cos.round(2))
b = np.array([3.0, 0.0])
a = np.array([1.0, 2.0])
proj = (a @ b) / (b @ b) * b
print(proj, (a - proj) @ b)
```
The last number is 0: the leftover is orthogonal to b.

##### When to use it
Use cosine for text embeddings by default unless the model card says otherwise. Use L2 norm to clip gradients and to see whether activations are exploding. Attention scores are dot products divided by √d, so they do not grow just because vectors have more entries.

##### Common mistakes
- Comparing similarity scores across different embedding models. The numbers have no shared scale.
- Treating cosine 0.8 as "80% similar". It is only useful for ranking and for thresholds you have tested.
- Normalising documents at indexing time but forgetting the query.

##### Check yourself
1. a·b = 0 means? → *The vectors are at right angles.*
2. When do dot product and cosine rank the same? → *When all vectors have the same length, for example 1.*
3. L1 norm of [3, −4]? L2? → *7 and 5.*

##### Read for this card
- [d2l-ai/d2l-en: linear-algebra.md](https://github.com/d2l-ai/d2l-en/blob/HEAD/chapter_preliminaries/linear-algebra.md): norms

---

### M-07 Curvature and SVD: finding what matters most
**Covers:** ml-math 07.01 Curvature and quadratic objectives; ml-math 07.02 Singular value decomposition

**Big idea:** SVD splits any matrix into "rotate, stretch, rotate", and the biggest stretches carry most of the information.

A **quadratic** objective is a bowl. **Curvature** says how steep the bowl is in each direction. A narrow valley (steep one way, flat the other) makes plain gradient descent zig-zag, which is why optimizers such as Adam rescale each direction.

**SVD** writes A = UΣVᵀ. The values on the diagonal of Σ are **singular values**, sorted large to small. Keep only the top k and you get the best possible rank-k approximation of A. This is compression with a guarantee, and the mental model behind LoRA and PCA.

**In practice:** Picture a table of 10,000 customers and 200 features where many features are near copies of each other. SVD would show a few large singular values and a long tail of tiny ones: the data is really much smaller than it looks. The same observation about weight updates is why LoRA can change a huge model using very few numbers. You rarely call SVD yourself, but you use the idea often.

**Math in plain words:** singular values [10, 5, 0.1, 0.05]. Keeping two keeps 10² + 5² = 125 of 125.0125 total "energy", more than 99.9%, using half the directions.

**Check:** Why can we throw away small singular values? → *They contribute very little to the reconstructed matrix.*

> **Build this:** "Image compressor". Load a grayscale image, slider for k, show the rebuilt image, numbers stored, and a bar chart of singular values.

**Free sources:** [Mathematics for Machine Learning](https://mml-book.github.io/); [d2l.ai](https://d2l.ai)

#### Deep dive

##### How it works
**Curvature.** For a function of several variables, the matrix of second derivatives is the **Hessian**. Its eigenvalues are the steepness of the bowl along its main directions. All positive means a minimum. Mixed signs mean a **saddle point**: up in one direction, down in another. In very large networks, saddles and flat regions are common.

Gradient descent uses one step size for all directions. The steepest direction limits how big it may be, so the flat directions crawl. The ratio of largest to smallest curvature is the condition number. Momentum averages past gradients, which cancels the zig-zag and builds speed along the floor of the valley.

**SVD.** Any matrix, any shape, can be written A = UΣVᵀ. Read right to left: Vᵀ rotates the input, Σ stretches each axis by a singular value (and may add or drop dimensions), U rotates the result. Singular values are never negative. The number of non-zero ones is the rank. For each pair, A vᵢ = σᵢ uᵢ.

Keeping the k largest singular values gives the closest rank-k matrix to A. The error left behind is exactly the singular values you threw away.

##### Worked example
**Curvature.** f(x, y) = 10x² + y². The gradient is (20x, 2y). With step size 0.09, x is multiplied by 1 − 0.09·20 = −0.8 each step: it jumps from side to side and shrinks slowly. y is multiplied by 1 − 0.09·2 = 0.82: it creeps. With step size 0.11, x is multiplied by −1.2 and blows up.

**Compression.** A 1000×500 matrix holds 500,000 numbers. Keeping k = 20 stores U (1000×20), 20 values and V (500×20): 30,020 numbers, about 6%.

##### In code
```python
import numpy as np
rng = np.random.default_rng(0)
A = rng.normal(size=(100, 3)) @ rng.normal(size=(3, 40)) + 0.01 * rng.normal(size=(100, 40))
U, s, Vt = np.linalg.svd(A, full_matrices=False)
print(s[:6].round(2))
k = 3
A_k = (U[:, :k] * s[:k]) @ Vt[:k]
print(np.linalg.norm(A - A_k) / np.linalg.norm(A))
```
Three singular values are large and the rest tiny, because the data was built from three directions plus noise. The relative error is well under 1%.

##### When to use it
Use SVD for PCA, for compressing embeddings, and to find how many directions your data really has. Use the curvature picture when training is unstable: lower the learning rate, add warm-up, or use an adaptive optimizer.

##### Common mistakes
- Choosing k by habit. Plot the singular values and look for the drop.
- Running SVD for PCA without subtracting the column means first.
- Assuming a small singular value is useless. A rare but important signal, such as fraud, can live there.

##### Check yourself
1. Loss zig-zags and barely improves. What is the shape? → *A narrow valley with very different curvatures.*
2. What does rank-k truncation guarantee? → *The closest possible rank-k matrix.*
3. Hessian eigenvalues 5 and −2: minimum? → *No, a saddle point.*

##### Read for this card
Written from general knowledge.

---

### M-08 Least squares, linear regression and PCA
**Covers:** ml-math 08.01 Residual minimization; ml-math 08.02 Linear regression; ml-math 08.03 Principal component analysis

**Big idea:** Familiar tools are projections in disguise, which makes them a good bridge to deep learning.

A **residual** is actual minus predicted. Linear regression picks weights that make the sum of squared residuals smallest, which geometrically means projecting the target onto the span of your features. The closed form is w = (XᵀX)⁻¹Xᵀy, but large problems use gradient descent instead, exactly as neural networks do.

**PCA** rotates data so the first axis has the most variance, the second the next most, and so on. It is SVD applied to centred data. In AI work you use it to draw 768-dimensional embeddings on a 2D screen. The picture loses a lot, so treat clusters as hints, not proof.

**Check:** Why centre the data before PCA? → *Otherwise the first component mostly points at the mean instead of the direction of spread.*

> **Build this:** "Best line". Draggable points; the regression line and residual squares redraw live. A second tab shows PCA's axis on the same points to compare.

**Free sources:** [Setosa: PCA](https://setosa.io/ev/principal-component-analysis/); [Mathematics for Machine Learning](https://mml-book.github.io/)

#### Deep dive

##### How it works
You have more rows than unknowns, so no weight vector hits every target exactly. Least squares picks the weights whose predictions Xw are **closest** to y. The closest point in the column space of X is the projection of y onto it. At that point the residual is at right angles to every feature: Xᵀ(y − Xw) = 0. Rearranged, this is XᵀXw = Xᵀy, the normal equations.

In plain words: when you are done, no feature has anything left to explain in the errors. If a residual plot still shows a pattern against a feature, the model is missing a shape.

Why squares? Assume the errors are Gaussian. Then maximising the likelihood of the data is the same as minimising squared error (card M-15). If errors have heavy tails, squares let a few outliers steer the line, and absolute error is safer.

**Ridge** regression adds λ‖w‖². It shrinks weights and makes XᵀX + λI invertible, even with collinear features.

**PCA** asks a different question: not "how do I predict y?" but "which directions of X vary most?". Centre each column, take the SVD, and the right singular vectors are the principal axes.

##### Worked example
Fit y = w·x (no intercept) to points (1, 2), (2, 3), (3, 7).

- w = Σxy ÷ Σx² = (2 + 6 + 21) ÷ (1 + 4 + 9) = 29 ÷ 14 ≈ 2.07.
- Predictions: 2.07, 4.14, 6.21.
- Residuals: −0.07, −1.14, 0.79.
- Check: Σ x·residual = −0.07 − 2.29 + 2.36 ≈ 0.

That zero is the "right angle" condition from above.

##### In code
```python
import numpy as np
X = np.array([[1.0], [2.0], [3.0]])
y = np.array([2.0, 3.0, 7.0])
w, *_ = np.linalg.lstsq(X, y, rcond=None)
print(w, X.T @ (y - X @ w))
rng = np.random.default_rng(0)
Z = rng.normal(size=(500, 2)) @ np.array([[3.0, 1.0], [1.0, 0.5]])
Z -= Z.mean(axis=0)
_, s, Vt = np.linalg.svd(Z, full_matrices=False)
print((s**2 / (s**2).sum()).round(3), Vt[0].round(2))
```
The second part shows that one direction holds nearly all the variance.

##### When to use it
Linear regression is still the best first baseline for any number. In LLM work it appears as a **linear probe**: fit a simple model on a network's hidden vectors to test whether some information is present. PCA is good for a quick look at embeddings and for removing redundancy before clustering.

##### Common mistakes
- Fitting PCA on all the data before splitting, which leaks test information.
- Forgetting to scale features with different units before PCA; the biggest unit wins.
- Reading a regression weight as a causal effect.

##### Check yourself
1. What is at right angles to the features after fitting? → *The residuals.*
2. Why add λ‖w‖²? → *To shrink weights and stabilise solutions with collinear features.*
3. Does PCA use the labels? → *No.*

##### Read for this card
Written from general knowledge.

---

### M-09 ⭐ Derivatives and gradients
**Covers:** ml-math 09.01 Geometry of multivariable surfaces; ml-math 09.02 Local change in many variables; ml-math 09.03 Gradients and vector-valued maps

**Big idea:** Training means repeatedly asking "if I nudge this number, does the loss go up or down?"

A **derivative** is the slope: change in output per tiny change in input. With many inputs you take one **partial derivative** at a time (∂L/∂w: nudge w, freeze the rest). Stack them all into one vector and you have the **gradient** ∇L. It points uphill, so you step the other way: w ← w − η∇L, where η (eta) is the **learning rate**.

Picture the loss as a landscape. A model with a billion weights lives in a billion-dimensional landscape, but the rule is unchanged: feel the slope, take a small step downhill.

**In practice:** You have used gradient boosting, where each new tree corrects the errors pointed to by the gradient. Neural training uses the same compass, but instead of adding a tree it nudges every weight a little. When training misbehaves, look at the learning rate first: too high and the loss jumps or turns into NaN, too low and the curve barely moves. Plot the loss; do not guess.

**Math in plain words:** L(w) = (w − 3)². Slope is 2(w − 3). Start at w = 0: slope −6. With η = 0.1, new w = 0.6. Repeat and w walks to 3.

**Check:** What happens with η = 1.1 here? → *Each step overshoots further; it diverges.*

> **Build this:** "Ball on a hill". Choose a curve or 2D surface, set learning rate with a slider, press step. The ball rolls, overshoots or diverges; loss chart beside it.

**Free sources:** [3Blue1Brown calculus](https://www.3blue1brown.com/?topic=calculus); [Paul's Online Math Notes](https://tutorial.math.lamar.edu/)

#### Deep dive

##### How it works
A derivative answers a practical question: if I change the input by a tiny ε, the output changes by about ε times the derivative. For many inputs, the changes add up: ΔL ≈ ∇L · Δw. That is a dot product, so from card M-06 it is most negative when Δw points exactly opposite to ∇L. This is why gradient descent steps along −∇L: it is the steepest way down, locally.

"Locally" is the important word. The slope is only accurate near where you stand. A learning rate that is too large jumps past the region where the estimate holds, and the loss can rise.

At a minimum the gradient is zero. The reverse is not true: a zero gradient can also be a maximum or a saddle.

In real training you do not use all data for each step. A **mini-batch** gives a noisy estimate of the gradient, far cheaper to compute. **Momentum** averages recent gradients. **Adam** also tracks how large each parameter's gradients usually are and scales the step per parameter. **AdamW** adds weight decay separately and is the common default for transformers.

##### Worked example
L(a, b) = a² + 3b², starting at (2, 1).

1. ∇L = (2a, 6b) = (4, 6). Loss = 7.
2. With η = 0.1: new point = (2 − 0.4, 1 − 0.6) = (1.6, 0.4). Loss = 2.56 + 0.48 = 3.04.
3. Next gradient = (3.2, 2.4). New point = (1.28, 0.16). Loss ≈ 1.72.

Now try η = 0.5 from the start: (0, −2). Loss = 12, worse than 7. The step was too big in the steep b direction.

##### In code
```python
import numpy as np
def loss(w): return w[0]**2 + 3*w[1]**2
def grad(w): return np.array([2*w[0], 6*w[1]])
for lr in (0.1, 0.34):
    w = np.array([2.0, 1.0])
    for step in range(10):
        w = w - lr * grad(w)
    print(lr, loss(w))
h = 1e-5
w = np.array([2.0, 1.0])
print((loss(w + [h, 0]) - loss(w - [h, 0])) / (2*h), grad(w)[0])
```
At 0.1 the loss becomes small; at 0.34 it grows. The last line is a **gradient check**: nudging numerically agrees with the formula.

##### When to use it
Use the learning rate as your first suspect when training misbehaves. Loss becoming NaN or exploding usually means too large; a flat loss can mean too small, or a bug that stops gradients reaching the weights. A gradient check is the quickest way to test a layer you wrote yourself.

##### Common mistakes
- Forgetting to clear old gradients in PyTorch (`optimizer.zero_grad()`), so they accumulate.
- Believing the gradient points to the minimum. It points uphill from here only.
- Comparing gradient sizes across parameters with very different scales.

##### Check yourself
1. ∇L = (4, −2). Which way do you move? → *In the direction (−4, 2).*
2. Gradient is zero. Certain minimum? → *No, it could be a saddle or maximum.*
3. Why mini-batches? → *Much cheaper steps with a usable estimate of the gradient.*

##### Read for this card
- [d2l-ai/d2l-en: multivariable-calculus.md](https://github.com/d2l-ai/d2l-en/blob/HEAD/chapter_appendix-mathematics-for-deep-learning/multivariable-calculus.md): geometry of gradients and gradient descent

---

### M-10 Jacobians and matrix calculus
**Covers:** ml-math 09.04 Jacobians and local approximation; ml-math 09.05 Matrix calculus

**Big idea:** When a function takes a vector and returns a vector, its derivative is a table called the Jacobian.

Entry (i, j) says how output i reacts to input j. Near any point, the function behaves almost like multiplying by that table. This is the **linear approximation**: f(x + d) ≈ f(x) + J·d.

The **chain rule** for layers multiplies Jacobians. Frameworks never build the full table (it would be enormous). Starting from a single loss number, they push a vector backwards, a **vector-Jacobian product**, layer by layer. That is why training one scalar loss against billions of weights is affordable. You do not need to derive these by hand; you do need to know that shapes must line up.

**Check:** A function maps 4 inputs to 3 outputs. Jacobian shape? → *3 × 4.*

> **Build this:** "Sensitivity table". Small function with sliders for inputs; the Jacobian heatmap updates, with a tooltip saying "output i changes by this much per unit of input j".

**Free sources:** [The Matrix Calculus You Need for Deep Learning](https://explained.ai/matrix-calculus/); [d2l.ai](https://d2l.ai)

#### Deep dive

##### How it works
Take f with n inputs and m outputs. Its Jacobian J has shape m×n: row i is the gradient of output i. The linear approximation f(x + d) ≈ f(x) + J·d says that, very close to x, the function behaves like a matrix.

For a chain h = g(f(x)), the Jacobian is J_g · J_f. Matrix products can be grouped either way, and the grouping decides the cost. **Forward mode** starts at the inputs and costs one pass per input. **Reverse mode** starts at the output and costs one pass per output. A loss is one number and weights are billions, so reverse mode wins by an enormous margin. Reverse mode applied to a network is **backpropagation**.

The price is memory: the forward pass must keep intermediate values for the backward pass to use. This is why training needs far more GPU memory than inference.

Three results cover most layers. For y = Wx, the Jacobian with respect to x is W. For an element-wise activation, it is diagonal: multiply each entry by the slope there. For softmax with cross-entropy, the gradient with respect to the logits is simply (predicted probabilities − one-hot target).

##### Worked example
f(x, y) = [x·y, x + y²] at (2, 3).

J = [[y, x], [1, 2y]] = [[3, 2], [1, 6]].

Predict the effect of d = [0.01, 0]: J·d = [0.03, 0.01]. Actual: f(2.01, 3) = [6.03, 11.01], compared with [6, 11]. The match is exact here. Try d = [0.5, 0.5] and the prediction misses by a little, because the approximation is only local.

##### In code
```python
import numpy as np
def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()
def loss(z, t): return -np.log(softmax(z)[t])
z = np.array([2.0, 1.0, 0.0])
analytic = softmax(z) - np.eye(3)[0]
numeric = [(loss(z + 1e-5*e, 0) - loss(z - 1e-5*e, 0)) / 2e-5 for e in np.eye(3)]
print(analytic.round(4))
print(np.array(numeric).round(4))
```
Both lines match: about [−0.335, 0.245, 0.090]. The gradient pushes the correct class up and the others down, in proportion to their probability.

##### When to use it
You rarely derive by hand. You use this to debug shape errors, to understand why some operations are memory-hungry, and to read papers that write ∂L/∂h. When memory runs out in fine-tuning, **gradient checkpointing** drops stored intermediates and recomputes them, trading time for memory.

##### Common mistakes
- Transposing the Jacobian by mixing up which dimension is input.
- Building a full Jacobian in code when a vector-Jacobian product is enough.
- Calling `.detach()` or converting to NumPy in the middle of a model, which silently cuts the gradient.

##### Check yourself
1. f: ℝ^768 → ℝ^10. Jacobian shape? → *10 × 768.*
2. Why reverse mode for training? → *One scalar output and a very large number of inputs.*
3. Gradient of cross-entropy with respect to logits? → *Probabilities minus the one-hot target.*

##### Read for this card
- [d2l-ai/d2l-en: multivariable-calculus.md](https://github.com/d2l-ai/d2l-en/blob/HEAD/chapter_appendix-mathematics-for-deep-learning/multivariable-calculus.md): chain rule and matrix calculus context

---

### M-11 Integration and optimization
**Covers:** ml-math 09.06 From partitions to volume; ml-math 09.07 Integration over two variables; ml-math 09.08 Constrained and unconstrained optimization

**Big idea:** Integrals add up infinitely many tiny pieces; optimization finds the best point, sometimes within limits.

An **integral** is area or volume built from thin slices. In ML you mostly meet it as probability: the area under a density curve between two values is the chance of landing there. An **expected value** is an integral (or sum) of value × probability, usually estimated by averaging samples.

**Unconstrained** optimization is "go anywhere to lower the loss". **Constrained** optimization adds a rule, such as "keep weights small" or "do not move far from the old policy" (used in PPO, card R-16). A **Lagrange multiplier** turns the rule into a penalty with a price. A **convex** problem has one valley; deep learning is not convex, so different runs end in different places.

**Check:** Weight decay is which kind of idea? → *A penalty that keeps weights small, a soft constraint.*

> **Build this:** "Slice adder". Area under a curve filled with rectangles; a slider increases their number and the estimate converges.

**Free sources:** [Paul's Online Math Notes](https://tutorial.math.lamar.edu/); [Mathematics for Machine Learning](https://mml-book.github.io/)

#### Deep dive

##### How it works
An integral is a limit of sums: cut the area into thin rectangles, add them, then make them thinner. The fundamental theorem of calculus links it to derivatives: the rate at which accumulated area grows is the height of the curve there.

In high dimensions, grids of rectangles become impossible: 10 slices per axis in 100 dimensions is 10¹⁰⁰ boxes. So we **sample** instead: draw random points and average. This is **Monte Carlo** estimation, and every mini-batch loss is one.

**Optimization in ML is not the same as pure optimization.** You minimise loss on the training sample, but you care about loss on new data. A perfect training minimum can generalise badly. That gap is why we use validation sets, early stopping and regularisation.

**Constraints** appear as hard limits or as penalties. "Minimise f subject to g ≤ c" can be written "minimise f + λ·g". A larger λ enforces the limit more strongly. Weight decay is such a penalty. **KL penalties** in preference tuning keep a new model close to the old one.

##### Worked example
Expected fraud loss on a payment: probability 0.02 of losing Rp5,000,000, otherwise 0. Expected value = 0.02 × 5,000,000 = Rp100,000.

Constrained choice: minimise x² subject to x ≥ 2. Without the limit the answer is 0. With it, the answer sits on the boundary, x = 2. As a penalty, minimise x² + λ·(2 − x) for x below 2: the minimum is x = λ/2. With λ = 1 you get 0.5 (limit badly broken). With λ = 4 you get 2 (limit met).

##### In code
```python
import numpy as np
rng = np.random.default_rng(0)
for n in (100, 10_000, 1_000_000):
    x = rng.uniform(0, 1, n)
    print(n, (x**2).mean())
for lam in (1, 4):
    xs = np.linspace(0, 3, 3001)
    print(lam, xs[np.argmin(xs**2 + lam * np.maximum(0, 2 - xs))])
```
The first loop approaches 1/3, the true area under x² from 0 to 1. The error falls like 1/√n.

##### When to use it
Read integrals in papers as "average over all possibilities". Read a penalty term in a loss as "a soft rule with a price". When someone reports that training loss fell, ask what validation loss did.

##### Common mistakes
- Treating lower training loss as a better model.
- Trusting a Monte Carlo estimate from very few samples.
- Choosing λ once and never testing other values.

##### Check yourself
1. Why sample instead of using a grid in high dimensions? → *The number of grid cells grows exponentially.*
2. What does increasing λ do? → *Enforces the constraint more strongly.*
3. Optimisation goal versus learning goal? → *Low training objective versus low error on new data.*

##### Read for this card
- [d2l-ai/d2l-en: integral-calculus.md](https://github.com/d2l-ai/d2l-en/blob/HEAD/chapter_appendix-mathematics-for-deep-learning/integral-calculus.md): area, fundamental theorem of calculus
- [d2l-ai/d2l-en: optimization-intro.md](https://github.com/d2l-ai/d2l-en/blob/HEAD/chapter_optimization/optimization-intro.md): optimisation versus generalisation, challenges

---

### M-12 Probability and Bayes
**Covers:** ml-math 10.01 Probability rules and Bayesian updating

**Big idea:** A language model is a probability machine, and Bayes' rule is how evidence changes a belief.

P(A|B) reads "probability of A given B". A language model computes P(next token | previous tokens). The probability of a whole sentence is those conditionals multiplied together (the **chain rule of probability**). Because multiplying tiny numbers underflows, we add **log probabilities** instead.

**Bayes' rule:** P(A|B) = P(B|A) · P(A) / P(B). You know this trap from fraud work: with a rare event, even a good detector produces mostly false alarms.

**In practice:** An LLM's answer is a chain of conditional choices, so one unlucky early token can steer everything that follows. That is why the same prompt can give different answers. Bayes matters for evaluation too: if only 2% of answers are unsafe, a judge that is 95% accurate will still raise many false alarms. Always ask what the base rate is before trusting a detector.

**Math in plain words:** fraud rate 0.1%, detector catches 99% of fraud and wrongly flags 1% of good cases. In 100,000 cases: 100 frauds, 99 caught; 99,900 good, 999 flagged. Precision = 99 / 1098 ≈ 9%.

**Check:** Why use sums of logs instead of products of probabilities? → *Products of many small numbers become zero in floating point.*

> **Build this:** "1000 dots". Sliders for base rate, recall and false-positive rate; dots recolour and precision updates.

**Free sources:** [Seeing Theory](https://seeing-theory.brown.edu/)

#### Deep dive

##### How it works
Three rules do nearly all the work.

- **Product rule:** P(A, B) = P(A | B) · P(B).
- **Sum rule:** P(B) = Σ P(B | A) · P(A) over every case A.
- **Bayes:** combine the two to turn P(evidence | cause) into P(cause | evidence).

The words matter. The **prior** is your belief before the evidence. The **likelihood** is how well each explanation predicts the evidence. The **posterior** is the updated belief. A strong signal cannot rescue a tiny prior on its own.

Probability has two readings. For repeatable events it is a long-run frequency. For one-off events it is a degree of belief. Both obey the same rules.

**Independence** means knowing B tells you nothing about A. **Conditional independence** means that once C is known, B adds nothing. Naive Bayes assumes features are conditionally independent given the class. It is often wrong and often still useful.

For a language model, the probability of a sentence is P(w₁) · P(w₂ | w₁) · P(w₃ | w₁, w₂) and so on. In log space the product becomes a sum, and the average negative log probability per token is the training loss.

##### Worked example
Fraud prior 0.1%. A device signal appears in 60% of fraud and 2% of genuine cases.

Of 100,000 cases: 100 fraud, 60 show the signal. 99,900 genuine, 1,998 show it. Posterior = 60 ÷ 2,058 ≈ 2.9%. The signal raised risk about 29 times, and the case is still very probably genuine.

Now a second, independent signal appears in 50% of fraud and 5% of genuine cases. Fraud with both: 30. Genuine with both: about 100. Posterior ≈ 23%.

##### In code
```python
import math
def update(prior, p_if_fraud, p_if_ok):
    a = prior * p_if_fraud
    return a / (a + (1 - prior) * p_if_ok)
p = update(0.001, 0.60, 0.02)
print(p, update(p, 0.50, 0.05))
probs = [0.2, 0.05, 0.6, 0.1]
print(math.prod(probs), sum(math.log(x) for x in probs))
```
The second update uses the first posterior as its new prior. This chaining is only valid if the signals are independent within each class.

##### When to use it
Use it whenever a detector meets a rare event, when you combine evidence, and when you read "log-likelihood" or "perplexity" (the exponential of average loss). It is also the honest way to explain to a business owner why a good detector still raises many false alarms.

##### Common mistakes
- Swapping P(signal | fraud) with P(fraud | signal).
- Multiplying signals that are really the same information twice.
- Ignoring that the prior differs by channel, segment and month.

##### Check yourself
1. Prior very small, detector very accurate. Precision? → *Can still be low.*
2. Why add logs? → *Products of many small numbers underflow.*
3. What is the posterior? → *The belief after taking the evidence into account.*

##### Read for this card
- [d2l-ai/d2l-en: probability.md](https://github.com/d2l-ai/d2l-en/blob/HEAD/chapter_preliminaries/probability.md): interpretations of probability and Bayes

---

### M-13 ⭐ Distributions and moments
**Covers:** ml-math 10.02 Continuous random variables; ml-math 10.03 Transforming random variables; ml-math 10.04 Moments, means and variability; ml-math 10.05 Discrete probability distributions; ml-math 10.06 Continuous probability distributions

**Big idea:** A distribution says how likely each value is; the mean and variance summarise it.

A **discrete** distribution gives probabilities to separate outcomes (Bernoulli: yes/no; categorical: one of many, such as the next token). A **continuous** one uses a density, where probability is area (Gaussian, uniform, exponential). Latency is usually skewed with a long tail, so the average hides the pain; report **percentiles** too.

**Moments:** the mean is the centre, **variance** the average squared distance from it, **standard deviation** its square root. Transforming a variable changes these predictably: scaling by c scales variance by c². This explains a line in the attention formula: dot products of long vectors have variance that grows with dimension d, so we divide by √d to keep them in a sensible range.

**In practice:** When someone reports a single average, ask what the shape looks like. A model can score well on average while failing every long document, and a server can have a fine mean latency while one user in twenty waits ten times longer. Split results into groups (length, language, topic) and look at each distribution. This habit finds more problems than any new metric.

**Math in plain words:** latencies 1,1,1,1,21 s. Mean 5 s. Median 1 s. Both are true; neither alone is enough.

**Check:** If X has variance 64, what is the variance of X/8? → *1.*

> **Build this:** "Shape lab". Pick a distribution, move parameter sliders, draw samples that pile into a histogram; mean, median and p95 markers move.

**Free sources:** [Seeing Theory](https://seeing-theory.brown.edu/); [OpenIntro Statistics](https://www.openintro.org/book/os/)

#### Deep dive

##### How it works
A **random variable** is a number decided by chance. Its **distribution** lists how chance is spread. For discrete values, probabilities add to 1. For continuous values, the **density** is not a probability; area under it is. A single exact value has probability 0.

The **cumulative distribution function** (CDF) gives P(X ≤ x). Its inverse gives **percentiles**: P99 latency is the value that 99% of requests stay under.

Learn five shapes. **Bernoulli:** one yes or no. **Binomial:** number of yes answers in n tries. **Poisson:** count of events in a time window, such as requests per second. **Exponential:** waiting time between such events. **Gaussian:** sums of many small effects.

**Expectation is linear:** E[aX + b] = aE[X] + b. **Variance** ignores shifts and squares scales: Var(aX + b) = a²Var(X). For independent variables, variances add. So the average of n independent values has variance σ²/n, which is why larger batches give less noisy gradients.

##### Worked example
Why attention divides by √d. Let q and k each have d independent entries with mean 0 and variance 1. Each product qᵢkᵢ has mean 0 and variance 1. Their sum has variance d, so standard deviation √d.

For d = 64, typical scores are around ±8. Softmax of [8, 0, −8] puts almost all weight on one item, and its gradient nearly vanishes. Divide by 8 and the scores become [1, 0, −1]: weights about 0.67, 0.24, 0.09, which still learn.

##### In code
```python
import numpy as np
rng = np.random.default_rng(0)
for d in (16, 256):
    q, k = rng.normal(size=(2, 100_000, d))
    s = (q * k).sum(axis=1)
    print(d, s.std().round(2), (s / np.sqrt(d)).std().round(2))
lat = rng.lognormal(mean=0.0, sigma=1.0, size=100_000)
print(lat.mean().round(2), np.percentile(lat, [50, 99]).round(2))
```
The first output shows spread growing as √d and returning to 1 after scaling. The second shows a long tail: the P99 is many times the median.

##### When to use it
Use percentiles for latency and amounts. Use Poisson and exponential thinking for traffic and queues. Use the variance rules to reason about initialisation and normalisation layers.

##### Common mistakes
- Assuming data is Gaussian because a formula is convenient. Transaction amounts and latencies are usually heavily skewed.
- Averaging percentiles from several servers; it is not a valid P99.
- Adding standard deviations instead of variances.

##### Check yourself
1. Var(3X) if Var(X) = 2? → *18.*
2. Standard deviation of the mean of 100 samples with σ = 5? → *0.5.*
3. Which distribution for requests per second? → *Poisson is a common first choice.*

##### Read for this card
Written from general knowledge.

---

### M-14 Joint variables, covariance and correlation
**Covers:** ml-math 11.01 Two discrete variables; ml-math 11.02 Two continuous variables; ml-math 11.03 Moments of joint distributions; ml-math 11.04 Covariance and correlation; ml-math 11.05 Gaussian combinations

**Big idea:** Joint distributions describe two things at once, including how they move together.

The **joint** distribution gives the chance of each pair. Summing out one variable gives a **marginal**; fixing one gives a **conditional**. **Independent** means the joint is just the product of marginals. **Covariance** is positive when both tend to be high together; **correlation** rescales it to between −1 and 1. It only measures straight-line relationships.

Sums of independent Gaussians stay Gaussian, with means and variances added. This is used when initialising network weights and when adding noise in diffusion models.

**Check:** Correlation is 0. Are the variables independent? → *Not necessarily; y = x² on symmetric x has zero correlation.*

> **Build this:** "Correlation dial". Slider from −1 to 1 reshapes a scatter cloud and its marginal histograms.

**Free sources:** [Seeing Theory](https://seeing-theory.brown.edu/); [OpenIntro Statistics](https://www.openintro.org/book/os/)

#### Deep dive

##### How it works
A joint table holds P(X = x, Y = y) for every pair. Add along a row or column to get a marginal. Divide a cell by its row total to get a conditional.

**Covariance** is the average of (X − mean X)(Y − mean Y). Its size depends on units, so **correlation** divides by both standard deviations. With several variables, all pairwise covariances form the **covariance matrix**: symmetric, with variances on the diagonal. Its eigenvectors are PCA's axes.

Correlation sees straight lines only. Let X be spread evenly between −1 and 1 and Y = X². Y depends completely on X, yet their correlation is 0. **Spearman** correlation uses ranks and catches any steadily rising relationship. **Mutual information** catches any dependence.

For sums: Var(X + Y) = Var(X) + Var(Y) + 2·Cov(X, Y). Positive covariance makes the total riskier; negative covariance smooths it. The same formula explains **ensembling**: averaging models helps most when their errors are not strongly correlated.

##### Worked example
| | Y = 0 | Y = 1 |
|---|---|---|
| X = 0 | 0.4 | 0.1 |
| X = 1 | 0.1 | 0.4 |

Marginals are both 0.5. If independent, each cell would be 0.25, so they are not. Cov = E[XY] − E[X]E[Y] = 0.4 − 0.25 = 0.15. Each variance is 0.25. Correlation = 0.15 ÷ 0.25 = 0.6.

Ensemble: two models, each with error variance 1 and correlation ρ. The variance of their average is (1 + ρ)/2. With ρ = 0 it halves; with ρ = 0.9 it only falls to 0.95.

##### In code
```python
import numpy as np
x = np.linspace(-1, 1, 201)
print(np.corrcoef(x, x**2)[0, 1].round(3))
rng = np.random.default_rng(0)
for rho in (0.0, 0.9):
    e = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], 200_000)
    print(rho, e.mean(axis=1).var().round(2))
```
The first line prints 0 despite a perfect relationship. The loop confirms the ensemble formula.

##### When to use it
Use it to spot redundant features, to judge whether ensembling is worth the cost, and to read covariance matrices. In fraud or credit data, check correlations over time, since relationships drift.

##### Common mistakes
- Concluding independence from zero correlation.
- Concluding cause from non-zero correlation.
- Letting one outlier create a large correlation. Plot the data.

##### Check yourself
1. Correlation 0: independent? → *Not necessarily.*
2. When does averaging two models help most? → *When their errors are weakly correlated.*
3. Diagonal of a covariance matrix? → *The variances.*

##### Read for this card
Written from general knowledge.

---

### M-15 ⭐ Sampling, likelihood and confidence intervals
**Covers:** ml-math 12.01 Sampling behavior and estimators; ml-math 12.02 Likelihood-based estimation; ml-math 12.03 Interval estimation

**Big idea:** Your evaluation score is an estimate from a sample, so it has uncertainty. Say how much.

An **estimator** is a recipe that turns a sample into a guess, such as the sample mean. Its spread shrinks like 1/√n, so four times the data only halves the error. **Likelihood** asks how probable the observed data is under given parameters. **Maximum likelihood** picks the parameters that make the data most probable; minimising cross-entropy loss is exactly this.

A **confidence interval** is a range that would capture the true value in a stated share of repeated experiments. For a proportion p on n examples, a rough 95% interval is p ± 1.96·√(p(1−p)/n). A **bootstrap** (resample your results many times) gives an interval for almost any metric.

**In practice:** This is the card that protects you from fooling yourself. Before claiming an improvement, run both versions on the same examples and count where one is right and the other wrong. If only two or three answers changed, you have learned almost nothing. Either collect more test cases or say plainly that the difference is not yet clear. Both are respectable results.

**Math in plain words:** 40 of 50 answers correct: 0.80 ± 0.11. So "model B got 0.84" on the same 50 questions is not clear evidence of improvement.

**Check:** How many examples to halve that interval? → *About 200.*

> **Build this:** "Eval confidence". Inputs: correct count and total for models A and B; draws both intervals and says "clear difference" or "cannot tell yet".

**Free sources:** [OpenIntro Statistics](https://www.openintro.org/book/os/); [Seeing Theory](https://seeing-theory.brown.edu/)

#### Deep dive

##### How it works
**Likelihood** reads probability backwards: the data is fixed and you ask which parameter value explains it best. For 9 heads in 13 flips, the likelihood θ⁹(1 − θ)⁴ peaks at θ = 9/13. Because products get tiny, we maximise the log, or minimise the negative log. For a classifier that is exactly cross-entropy.

An estimator can be **biased** (wrong on average) or have high **variance** (jumps between samples). The **standard error** is the typical size of the jump.

A 95% confidence interval has a careful meaning. If you repeated the whole experiment many times, about 95% of the intervals built this way would contain the true value. It does **not** mean this particular interval has a 95% chance.

The **bootstrap** is the practical tool: resample your n test cases with replacement, recompute the metric, repeat a thousand times, and take the 2.5th and 97.5th percentiles. It works for precision, F1, PR-AUC or any score.

To compare two models, evaluate both on the **same** cases and bootstrap the difference. Paired comparison removes the variation caused by easy and hard questions, so it detects real differences much sooner.

##### Worked example
80% accuracy on n = 50: standard error = √(0.8 × 0.2 ÷ 50) ≈ 0.057, interval 0.80 ± 0.11. On n = 500: ± 0.035. On n = 5,000: ± 0.011. Each extra digit of precision costs about 100 times more data.

Paired case: on 200 questions, B fixes 14 that A got wrong and breaks 4 that A got right. Only those 18 carry information. 14 against 4 is unlikely by chance, even though accuracy moved by just 5 points.

##### In code
```python
import numpy as np
rng = np.random.default_rng(0)
a = np.zeros(200, int); b = np.zeros(200, int)
a[:150] = 1
b[:146] = 1
b[150:164] = 1
diff = b - a
boots = [diff[rng.integers(0, 200, 200)].mean() for _ in range(5000)]
print(diff.mean(), np.percentile(boots, [2.5, 97.5]).round(3))
```
The interval for the difference stays above 0, so B's gain is unlikely to be noise.

##### When to use it
Every time you report an LLM evaluation. State n and an interval. Decide the smallest improvement that would matter **before** you look, then pick a test set large enough to see it.

##### Common mistakes
- Comparing two scores from different test sets.
- Testing many prompts on one set and reporting the best; that set is now part of training.
- Using the normal formula when p is near 0 or 1, or n is tiny.

##### Check yourself
1. Halve the interval width: how much more data? → *About four times.*
2. Why pair comparisons? → *It removes difficulty differences between cases.*
3. What does maximum likelihood maximise? → *The probability of the observed data under the parameters.*

##### Read for this card
- [d2l-ai/d2l-en: maximum-likelihood.md](https://github.com/d2l-ai/d2l-en/blob/HEAD/chapter_appendix-mathematics-for-deep-learning/maximum-likelihood.md): likelihood and the coin example
- [d2l-ai/d2l-en: statistics.md](https://github.com/d2l-ai/d2l-en/blob/HEAD/chapter_appendix-mathematics-for-deep-learning/statistics.md): confidence intervals and their interpretation

---

# Part 2: AI Engineering

Building useful things on top of models.

### E-01 ⭐ What AI engineering is, and one model call end to end
**Covers:** ai-eng 01.01 What AI engineering is; ai-eng 01.02 The AI engineering stack; ai-eng 01.03 One model call, end to end

**Big idea:** AI engineering is building reliable products around a model you mostly did not train.

In your ML work you collect labels, train a model and serve a score. Here you start with a model that already reads and writes, and you shape its behaviour with instructions, supplied context, tools and, occasionally, fine-tuning. The stack from bottom to top: **hardware**, **serving engine**, **model**, **orchestration** (prompts, retrieval, tools), **application**, with **evaluation and monitoring** running down the side.

Follow one call. Your text is wrapped in a **chat template** (system, user, assistant markers). A **tokenizer** cuts it into **tokens**, pieces of roughly a word or less. The model turns each token into a vector, runs it through its layers, and outputs a score for every possible next token. A **sampler** picks one. That token is appended and the loop repeats until a stop token. Text is detokenized and streamed to you.

You pay, in money or time, for input tokens and output tokens. The **context window** is the maximum tokens the model can attend to at once. It is working memory, not long-term memory: the model remembers nothing between calls unless you send it again.

**In practice:** Think of the model as a very fast new colleague with broad reading and no knowledge of your company. Your work is to hand it the right instructions and material for each task, check what comes back, and log what happened. Most of the effort in a real project is not in the model call, which can be five lines of code, but in preparing inputs and checking outputs.

**Check:** You chat for 20 turns. Why does each turn get slower or dearer? → *The whole history is re-sent as input every time (unless cached).*

> **Build this:** "Life of a request". An animated conveyor: text → template → tokens → model → probability bars → picked token → loop. Play, pause and step buttons.

**Free sources:** [Hugging Face LLM course](https://huggingface.co/learn/llm-course); [LLM Visualization](https://bbycroft.net/llm)

#### Deep dive

##### How it works
Every text model call has three stages around the network itself.

**Preprocessing.** The tokenizer splits text into tokens, maps each to an integer ID and adds special tokens. It must be the same tokenizer the model was trained with; a different one produces IDs that mean something else.

**Model.** The IDs go through the network, which returns **logits**: one raw score per vocabulary entry for the next position.

**Postprocessing.** Softmax turns logits into probabilities, a sampler chooses a token, and the loop repeats. At the end, IDs are turned back into text.

Chat models add a step in front: the **chat template** joins your system, user and assistant messages into one long string with special markers. To the model, a "conversation" is just one document that it continues. That is why the API is stateless: your application stores the history and sends it again each time, so long chats cost more per turn.

Three broad model families exist. **Decoder-only** (GPT-like) models predict the next token and power chat. **Encoder-only** (BERT-like) models read a whole text at once and are used for classification and embeddings. **Encoder-decoder** (T5-like) models turn one sequence into another.

##### Worked example
A support assistant: system prompt 600 tokens, retrieved documents 2,000, question 100, answer 300.

- Input per call = 2,700 tokens. Output = 300.
- With illustrative prices of $1 per million input and $4 per million output tokens: 2,700 × 0.000001 + 300 × 0.000004 = $0.0039.
- At 10,000 calls a day: about $39 a day, and more than two thirds of it is input.

So trimming retrieved text often saves more than shortening answers. On your own GPU the same numbers become time: reading 2,700 tokens, then writing 300 one by one.

##### In code
```python
from transformers import AutoTokenizer, AutoModelForCausalLM
name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name)
chat = [{"role": "user", "content": "What is a token?"}]
ids = tok.apply_chat_template(chat, add_generation_prompt=True, return_tensors="pt", return_dict=True)
print(tok.decode(ids["input_ids"][0]))
out = model.generate(**ids, max_new_tokens=60)
print(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
```
This downloads a small model (about 1 GB). The first print shows the template markers that are normally hidden from you.

##### When to use it
Use a hosted API to prototype quickly. Run an open model yourself when data must stay local, when volume makes it cheaper, or when you want to learn how it works. Before using any AI, ask whether a rule, a query or a small classifier would do.

##### Common mistakes
- Expecting the model to remember an earlier call.
- Counting cost by words instead of tokens. Indonesian text often needs more tokens per word than English, so measure with the real tokenizer.
- Sending an instruct model raw text without its chat template, then blaming the model.

##### Check yourself
1. What does the network return? → *A score for every possible next token.*
2. Why do long chats get more expensive? → *The whole history is sent again each turn.*
3. Which family produces embeddings most naturally? → *Encoder models.*

##### Read for this card
- [huggingface/course: 2.mdx](https://github.com/huggingface/course/blob/HEAD/chapters/en/chapter2/2.mdx): the steps behind one model call
- [huggingface/course: 4.mdx](https://github.com/huggingface/course/blob/HEAD/chapters/en/chapter1/4.mdx): transformer model families

---

### E-02 ⭐ Embeddings: meaning as coordinates
**Covers:** ai-eng 02.01 From data to vectors; ai-eng 02.02 Vector embeddings and semantic space

**Big idea:** An embedding model turns content into a vector so that similar meanings land close together.

In tabular ML you hand-craft features. An **embedding** is a learned feature vector, typically a few hundred to a few thousand numbers, that no human designed and whose individual dimensions have no clear meaning. Only **distances** and **directions** matter. "How do I reset my password" and "I cannot log in" end up near each other although they share almost no words.

Embedding models are trained with **contrastive learning**: pull matching pairs together, push unrelated pairs apart. So "similar" means whatever the training pairs said it means. A general model may not separate the distinctions your domain cares about, so test on your own examples. Also: never mix vectors from two different models in one index; their coordinate systems are unrelated.

**In practice:** Before choosing an embedding model, write 20 pairs from your own domain: ten that should match and ten that look similar but should not. Embed them and compare the scores. If the two groups overlap, try another model or add a reranker. This ten-minute test tells you more than a public leaderboard. Remember that negation is often weak: 'approved' and 'not approved' can land close together.

**Math in plain words:** similarity is usually cosine (card M-06). 1 means same direction, around 0 means unrelated. Scores are not probabilities, and a "good" threshold differs per model.

**Check:** You upgrade your embedding model. What must you redo? → *Re-embed every document and rebuild the index.*

> **Build this:** "Meaning map". Type sentences; they appear as dots on a 2D projection. Hover shows the nearest neighbours and their cosine scores.

**Free sources:** [Sentence-Transformers](https://www.sbert.net); [Pinecone Learn](https://www.pinecone.io/learn/)

#### Deep dive

##### How it works
A text goes through an encoder that outputs one vector per token. **Pooling** combines them into one vector for the whole text, usually by taking the mean or a special first token. That vector is often normalised to length 1.

Training teaches the geometry. In **contrastive learning** the model sees a batch of pairs such as (question, its answer). For each question, its own answer should score high and every other answer in the batch low. **Hard negatives**, wrong answers that look right, teach the finest distinctions.

Two consequences follow. First, many models treat a query and a document differently and ask you to add a prefix to each; skipping it quietly lowers quality. Second, each model has a maximum input length, and text beyond it is cut off without any error.

Embeddings are lossy. A 1,024-number vector cannot keep every detail of a page. Numbers, names, negation ("approved" versus "not approved") and codes are often blurred. That is why keyword search still matters (card E-05).

Multilingual models place the same meaning in different languages close together, so a question in Bahasa Indonesia can find an English document.

##### Worked example
Query vector q = [0.6, 0.8]. Documents: password reset [0.8, 0.6], card limit [−0.6, 0.8], opening hours [0, −1].

All have length 1, so the dot product is the cosine: reset 0.96, limit 0.28, hours −0.80. Reset wins clearly. In real systems scores sit much closer together, such as 0.82 against 0.79, so judge by ranking on test questions, not by the raw number.

##### In code
```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("intfloat/multilingual-e5-small")
docs = ["passage: Reset your password in Settings.",
        "passage: Card limits can be changed in the app.",
        "passage: Branches open at 08.00."]
query = "query: saya lupa kata sandi"
D = model.encode(docs, normalize_embeddings=True)
q = model.encode(query, normalize_embeddings=True)
for score, text in sorted(zip(D @ q, docs), reverse=True):
    print(round(float(score), 3), text)
```
The Indonesian question finds the English password document. The "query:" and "passage:" prefixes are what this model family expects.

##### When to use it
Use embeddings for search, deduplication, clustering, routing and simple classification (embed, then train logistic regression on top, which is a very strong baseline with few labels). For exact lookup by ID or code, use a database index.

##### Common mistakes
- Changing the embedding model without re-indexing everything.
- Choosing a model only from a public leaderboard. Test 50 of your own queries.
- Embedding a whole long document as one vector and losing the details.

##### Check yourself
1. What is a hard negative? → *A wrong match that looks similar, used to sharpen training.*
2. Why might "not eligible" and "eligible" be close? → *Embeddings can blur negation.*
3. You switch models. What must happen? → *Re-embed every document.*

##### Read for this card
Written from general knowledge.

---

### E-03 Storing and compressing vectors
**Covers:** ai-eng 02.03 Matching storage to your workload; ai-eng 02.04 Vector compression; ai-eng 02.05 Compression and quantization

**Big idea:** Vectors are bulky, so pick storage by workload and compress when memory hurts.

One million vectors of 1024 numbers at 32 bits is about **4 GB** before any index. Under roughly a few hundred thousand vectors, a NumPy array or FAISS flat index on your machine is genuinely fine. Need filters and transactions next to your data: **pgvector** in PostgreSQL. Large or distributed: a dedicated vector database.

**Compression** options, gentle to aggressive: **scalar quantization** stores each number in 8 bits (4× smaller, little loss). **Binary quantization** keeps only the sign of each number (32× smaller, more loss). **Product quantization** cuts the vector into chunks and replaces each chunk with the ID of its closest entry in a small codebook. **Matryoshka** embeddings are trained so you can simply truncate them. The standard trick to recover quality is **rescoring**: search fast on compressed vectors, then re-rank the top results with full-precision ones.

**Math in plain words:** 1,000,000 × 1024 × 4 bytes = 4.1 GB. With int8: 1.0 GB. Binary: 128 MB.

**Check:** What does rescoring buy you? → *Most of the accuracy of full vectors at nearly the memory and speed of compressed ones.*

> **Build this:** "Memory calculator". Inputs: number of vectors, dimension, format. Bars show RAM for float32, int8, binary and PQ against a 32 GB line.

**Free sources:** [FAISS wiki](https://github.com/facebookresearch/faiss/wiki); [Qdrant documentation](https://qdrant.tech/documentation/); [DeepLearning.AI: retrieval optimization](https://deeplearning.ai/short-courses/retrieval-optimization-from-tokenization-to-vector-quantization)

#### Deep dive

##### How it works
**Scalar quantization** maps each float to one of 256 levels using the minimum and maximum of that dimension. The ranking barely changes because every value moves only slightly.

**Binary quantization** keeps one bit per dimension: positive or not. Distance becomes the **Hamming distance**, the number of differing bits, which computers count extremely fast. It works best with long vectors from models whose dimensions are centred around zero.

**Product quantization** splits a 1,024-number vector into, say, 64 pieces of 16 numbers. For each piece, k-means learns 256 typical patterns. A vector is then stored as 64 bytes of pattern IDs. To search, you compute the query's distance to all patterns once, then add up table lookups.

**Matryoshka** training makes the first 256 dimensions a usable embedding on their own, so you choose size at query time.

**Rescoring** repairs the loss: retrieve perhaps 200 candidates with compressed codes, then rank them with the full vectors kept on disk.

##### Worked example
10 million vectors of 1,024 dimensions:

| Format | Bytes per vector | Total |
|---|---|---|
| float32 | 4,096 | 41 GB |
| int8 | 1,024 | 10 GB |
| PQ, 64 pieces | 64 | 0.64 GB |
| binary | 128 | 1.3 GB |

With your 32 GB of RAM, float32 does not fit, int8 fits, and binary fits with plenty to spare. The index itself needs extra memory on top.

##### In code
```python
import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(20_000, 256)).astype("float32")
X /= np.linalg.norm(X, axis=1, keepdims=True)
q = X[0] + 0.3 * rng.normal(size=256) / 16
q /= np.linalg.norm(q)
true = set(np.argsort(-(X @ q))[:10])
ham = ((X > 0) != (q > 0)).sum(axis=1)
short = np.argsort(ham)[:200]
rescored = short[np.argsort(-(X[short] @ q))[:10]]
print(len(true & set(np.argsort(ham)[:10])) / 10, len(true & set(rescored)) / 10)
```
The first number is recall using bits only; the second, after rescoring 200 candidates, is much higher. Random data is a hard case; real embeddings usually do better.

##### When to use it
Do nothing special below a few hundred thousand vectors. Reach for int8 first when memory is tight, binary with rescoring at large scale, and product quantization when the set is huge and you can accept tuning.

##### Common mistakes
- Judging compression by memory alone without measuring recall.
- Training quantization codebooks on unrepresentative data.
- Forgetting that metadata, text and index links also take space.

##### Check yourself
1. 1 million vectors, 768 dimensions, float32. Size? → *About 3 GB.*
2. What does rescoring do? → *Re-ranks a shortlist with full-precision vectors.*
3. Which compression is 32 times smaller than float32? → *Binary.*

##### Read for this card
Written from general knowledge.

---

### E-04 ⭐ Vector search and indexes
**Covers:** ai-eng 02.06 Vector search; ai-eng 02.07 Indexing techniques that make vector search scale

**Big idea:** Exact search compares against everything; approximate indexes skip most of it and accept a small miss rate.

**Exact kNN** (k nearest neighbours) is simple and perfectly accurate but grows linearly with data. **ANN** (approximate nearest neighbour) trades a little **recall** (share of the true neighbours you actually found) for large speed gains.

Two index families dominate. **IVF** clusters the vectors with k-means, then searches only the few clusters nearest the query (the setting is called nprobe). **HNSW** builds a layered network of "who is near whom". Search starts on a sparse top layer, takes big hops towards the query, drops down a layer and refines. Think motorway, then streets. Its settings: M (links per node), efConstruction (build effort), efSearch (search effort). Turning efSearch up raises recall and latency.

**In practice:** For your first project, skip the tuning entirely. A flat (exact) index over a few thousand chunks answers in milliseconds and removes one source of doubt while you debug. Move to HNSW when search becomes measurably slow. When you do, keep the exact results as your answer key: recall of the approximate index is the share of that key it still finds.

**Check:** Results feel irrelevant. How do you find out whether the index or the embedding model is at fault? → *Run exact search on the same query. If exact is good, tune the index; if exact is also bad, fix the model or chunking.*

> **Build this:** "Hop through the graph". 2D points with an HNSW graph; animate the search path layer by layer. Slider for efSearch shows recall versus points visited.

**Free sources:** [HNSW paper](https://arxiv.org/abs/1603.09320); [Pinecone Learn](https://www.pinecone.io/learn/); [FAISS wiki](https://github.com/facebookresearch/faiss/wiki)

#### Deep dive

##### How it works
**IVF** (inverted file). At build time k-means makes, say, 1,000 centres and files each vector under its nearest one. At search time you compare the query with the 1,000 centres, open the closest nprobe lists and scan only those. A true neighbour that sits just across a boundary is missed unless nprobe is large enough.

**HNSW** (hierarchical navigable small world). Each vector is a node linked to about M near neighbours. A few nodes are also placed on higher, sparser layers. Search enters at the top, repeatedly moves to whichever neighbour is closer to the query, then drops a layer. At the bottom it keeps a candidate list of size efSearch. It is very fast and accurate, but stores the graph in memory, and deletions are awkward.

Choosing between them: HNSW for high recall and low latency when memory is available; IVF with product quantization when memory is the limit; a flat (exact) index when data is small, and always as the **ground truth** for measuring the others.

##### Worked example
1,000,000 vectors, IVF with 1,000 lists and nprobe = 10.

Comparisons per query = 1,000 centres + 10 lists × 1,000 vectors = 11,000, about 1.1% of exact search. If recall@10 comes out at 0.90, on average 9 of the true top 10 were found. Raising nprobe to 50 costs 51,000 comparisons and might give 0.98. Plot recall against latency and pick the point you need.

##### In code
```python
import numpy as np, faiss
rng = np.random.default_rng(0)
centres = rng.normal(size=(200, 64))
X = (centres[rng.integers(0, 200, 100_000)] + 0.4 * rng.normal(size=(100_000, 64))).astype("float32")
Q = X[:100] + 0.1 * rng.normal(size=(100, 64)).astype("float32")
exact = faiss.IndexFlatL2(64); exact.add(X)
_, truth = exact.search(Q, 10)
ivf = faiss.IndexIVFFlat(faiss.IndexFlatL2(64), 64, 316)
ivf.train(X); ivf.add(X)
for nprobe in (1, 4, 16):
    ivf.nprobe = nprobe
    _, got = ivf.search(Q, 10)
    print(nprobe, np.mean([len(set(a) & set(b)) / 10 for a, b in zip(got, truth)]))
```
Recall climbs towards 1 as nprobe rises.

##### When to use it
Start exact. Move to an index when latency actually hurts. Re-measure recall after the data grows or changes, since clusters learned on old data fit new data worse.

##### Common mistakes
- Tuning an index without exact results to compare with.
- Confusing index recall with answer quality. A perfect index over a weak embedding model is still weak.
- Testing with random vectors and drawing conclusions about real ones.

##### Check yourself
1. IVF misses neighbours. Which setting first? → *Increase nprobe.*
2. HNSW's main cost? → *Memory for the graph links.*
3. What is ground truth here? → *The results of exact search.*

##### Read for this card
Written from general knowledge.

---

### E-05 ⭐ From query to result, inside a vector database
**Covers:** ai-eng 02.08 Search execution from query to result; ai-eng 02.09 Inside a vector database

**Big idea:** Real search is a pipeline: embed, filter, find candidates, re-rank.

A vector database stores vectors, their **metadata** (source, date, permissions) and an index, and handles inserts, deletes and persistence. A query goes: embed the query, apply **metadata filters**, fetch perhaps 50 candidates with ANN, optionally combine with keyword search, then **re-rank** down to 5.

**Hybrid search** matters because embeddings are weak at exact strings such as product codes or names, where the keyword method **BM25** is strong. A common way to merge two ranked lists is **Reciprocal Rank Fusion**: each item gets 1/(60 + rank) from each list, then you add. A **cross-encoder reranker** reads query and passage together, so it is much more accurate and much slower, which is why it only sees the shortlist. Filtering after search can leave you with zero results; good databases filter during search.

**In practice:** Build the pipeline one stage at a time and measure after each: vector only, then add BM25, then add a reranker. Sometimes a stage helps a lot, sometimes not at all, and you only know by testing on your own questions. Store the source, title and date with every chunk. You will need them for filtering, for citations and for working out why a wrong passage appeared.

**Check:** Why not use the cross-encoder on all documents? → *It must run once per document per query, far too slow.*

> **Build this:** "Retrieval funnel". One query, documents flowing through filter, ANN, BM25, fusion and rerank stages, with each stage's ranking visible.

**Free sources:** [Qdrant documentation](https://qdrant.tech/documentation/); [pgvector](https://github.com/pgvector/pgvector); [Stanford IR book](https://nlp.stanford.edu/IR-book/)

#### Deep dive

##### How it works
Search is usually two stages because the accurate method is slow. **Retrieval** casts a wide, cheap net. **Reranking** reads each candidate carefully.

The embedding model (a **bi-encoder**) encodes query and passage separately, so passages can be encoded once in advance. A **cross-encoder** reads the pair together, so it can notice that "not covered" contradicts the question. It must run once per pair at query time, which is why it only sees 20 to 100 candidates.

**BM25** scores keyword overlap. Rare words count more, repeating a word helps less each time, and long documents are penalised. It is excellent for codes, names and exact phrases.

To merge the two, either rescale both scores and take a weighted sum (a weight α sets the balance), or use **Reciprocal Rank Fusion**, which uses only positions and so needs no rescaling.

**Metadata filtering** matters as much as similarity: the right product, language, date and, above all, what this user is allowed to see. Apply permissions inside the search, never after the model has read the text.

##### Worked example
Keyword ranking: A, B, C. Vector ranking: C, A, D. RRF with constant 60:

| Doc | Score |
|---|---|
| A | 1/61 + 1/62 = 0.0325 |
| C | 1/63 + 1/61 = 0.0323 |
| B | 1/62 = 0.0161 |
| D | 1/63 = 0.0159 |

A and C lead because both methods liked them.

##### In code
```python
def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for position, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0) + 1 / (k + position)
    return sorted(scores.items(), key=lambda kv: -kv[1])
print(rrf([["A", "B", "C"], ["C", "A", "D"]]))
```
Twelve lines of logic give you hybrid search on top of any two retrievers.

##### When to use it
Add hybrid search when queries contain exact identifiers. Add a reranker when the right passage is often in the top 50 but not in the top 5. Measure recall at both depths to know which problem you have.

##### Common mistakes
- Adding a reranker when the right passage is not retrieved at all.
- Filtering after retrieval and ending with two results or none.
- Forgetting deletions: an updated policy must remove the old chunks.

##### Check yourself
1. Why not cross-encode every document? → *Too slow: one model run per document per query.*
2. Which finds product code "XK-42" best? → *Keyword search such as BM25.*
3. Where must permission filters apply? → *Inside retrieval, before any text reaches the model.*

##### Read for this card
- [NirDiamant/RAG_Techniques: fusion_retrieval.ipynb](https://github.com/NirDiamant/RAG_Techniques/blob/HEAD/all_rag_techniques/fusion_retrieval.ipynb): combining BM25 with vector search
- [NirDiamant/RAG_Techniques: reranking.ipynb](https://github.com/NirDiamant/RAG_Techniques/blob/HEAD/all_rag_techniques/reranking.ipynb): second-stage reranking

---

### E-06 ⭐ What an LLM does and how it learns
**Covers:** ai-eng 03.01 What a large language model does; ai-eng 03.02 How LLMs learn and generate text

**Big idea:** An LLM predicts the next token; doing that extremely well requires picking up grammar, facts and patterns of reasoning.

**Pretraining:** show the model huge amounts of text and, at every position, ask it to guess the next token. The loss is **cross-entropy**: −log(probability it gave the correct token). Weights are nudged by gradient descent, billions of times. No human labels are needed because the text is its own answer key (**self-supervised**).

The result is a **base model** that continues text but does not reliably follow instructions. The weights hold compressed statistical knowledge, not a database. When it lacks a fact, it still produces the most plausible continuation. That is **hallucination**. It is a normal consequence of the objective, not a bug you can fully patch, so design for checking.

**In practice:** The closest thing from your world is a multiclass classifier with tens of thousands of classes, applied again and again, where the features are all the earlier tokens. The difference is scale: the training set is a large slice of written language. A useful consequence: the model is strongest on things written about often, and weakest on your private, recent or rare facts.

**Math in plain words:** probability 0.9 on the right token gives loss 0.105. Probability 0.01 gives 4.6. Confident and wrong is punished hard. **Perplexity** = e^loss: roughly "how many options the model is torn between".

**Check:** Loss is 0.69. Perplexity? → *About 2: like a coin flip each step.*

> **Build this:** "Guess the next word". The learner guesses, then sees the model's probability bars and their own loss.

**Free sources:** [Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html); [Stanford CS336](https://cs336.stanford.edu)

#### Deep dive

##### How it works
Take the text "The bank approved the loan". In one pass the model makes a prediction at every position: after "The" guess "bank", after "The bank" guess "approved", and so on. Each guess is scored with cross-entropy and the errors are averaged. Gradients then nudge all the weights (cards M-09, M-10).

**Perplexity** is e raised to the average loss. It reads as "how many equally likely choices the model is hesitating between".

Scale matters. **Scaling laws** describe how loss falls fairly predictably as parameters, data and compute grow together. Data quality matters as much as quantity, so teams filter and deduplicate heavily.

Training happens in stages. **Pretraining** is self-supervised and very costly. **Post-training** (card E-07) is far smaller and turns the base model into an assistant. You will only ever do the second, small kind.

Knowledge is frozen at the **training cutoff**. The model cannot know later events unless you supply them.

##### Worked example
The model assigns these probabilities to the correct next tokens: 0.5, 0.1, 0.8.

- Losses: −ln 0.5 = 0.69, −ln 0.1 = 2.30, −ln 0.8 = 0.22.
- Mean loss = 1.07.
- Perplexity = e^1.07 ≈ 2.9.

The 0.1 guess dominates the loss. Confident mistakes are punished hardest: probability 0.001 alone would cost 6.9.

##### In code
```python
import torch, torch.nn.functional as F
text = "the cat sat on the mat. " * 50
chars = sorted(set(text))
data = torch.tensor([chars.index(c) for c in text])
table = torch.zeros(len(chars), len(chars), requires_grad=True)
opt = torch.optim.Adam([table], lr=0.1)
for step in range(200):
    loss = F.cross_entropy(table[data[:-1]], data[1:])
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 50 == 0: print(step, round(loss.item(), 3))
```
This is the smallest possible language model: it predicts the next character from the current one. Loss starts near 2.4 and falls. A real LLM replaces the table with a transformer that looks at the whole context.

##### When to use it
This picture tells you what to expect. Strong at form, summarising and transforming text you supply. Weak at exact facts it rarely saw, fresh information and precise counting, unless you give it tools or sources.

##### Common mistakes
- Treating the model as a database that either knows or says it does not.
- Assuming fluent text is correct text.
- Thinking you can fix missing facts by asking more firmly.

##### Check yourself
1. What is the training signal? → *Predicting the actual next token in real text.*
2. Perplexity 1 means? → *The model is certain and always right.*
3. Why does hallucination happen? → *The model produces plausible continuations even without the fact.*

##### Read for this card
- [huggingface/course: 4.mdx](https://github.com/huggingface/course/blob/HEAD/chapters/en/chapter1/4.mdx): language models learned by self-supervision

---

### E-07 ⭐ Generating text and making a model useful
**Covers:** ai-eng 03.03 LLM text generation; ai-eng 03.04 Making a model useful

**Big idea:** The model gives probabilities; sampling settings and post-training decide what comes out.

**Greedy** decoding always takes the top token: repeatable, sometimes dull or looping. **Temperature** divides the scores before softmax: below 1 sharpens, above 1 flattens. **Top-k** keeps the k most likely; **top-p** keeps the smallest group whose probabilities add to p. For extraction or classification use temperature near 0; for brainstorming, higher. **Structured output** (constrained decoding) only allows tokens that keep the output valid against your schema.

A base model becomes an assistant through **post-training**: **supervised fine-tuning** on example conversations, then **preference tuning** (RLHF, DPO) where people or judges say which of two answers is better. At your level you have four levers, in order of cost: **prompt**, **retrieval**, **tools**, **fine-tuning**. Try them in that order.

**In practice:** When results look random, lower the temperature before rewriting the prompt. When you need machine-readable output, use the structured output feature of your serving tool instead of politely asking for JSON. A good prompt states the task, gives the needed context, shows one or two examples and says what to do when unsure. Change one of these at a time and rerun your test examples.

**Math in plain words:** scores [2, 1, 0] become probabilities [0.67, 0.24, 0.09]. At temperature 0.5 they become [0.87, 0.12, 0.02].

**Check:** Which lever for "it lacks last week's policy"? For "it never keeps our output format"? → *Retrieval. Prompt and structured output first, fine-tuning if that fails.*

> **Build this:** "Sampling playground". Sliders for temperature, top-k, top-p; bars reshape; a "sample 100 times" button shows the spread.

**Free sources:** [RLHF Book](https://rlhfbook.com/); [Hugging Face LLM course](https://huggingface.co/learn/llm-course)

#### Deep dive

##### How it works
The model returns logits z. Sampling divides them by temperature T and applies softmax: pᵢ = exp(zᵢ/T) ÷ Σ exp(zⱼ/T). Then top-k or top-p removes the unlikely tail, the remainder is renormalised, and one token is drawn.

Even temperature 0 may not repeat exactly across hardware or batch sizes, because floating-point additions can happen in a different order.

**Structured output** changes sampling itself: at each step, tokens that would break the grammar get probability zero. You are guaranteed valid JSON, not correct values.

**Post-training** has two common stages. In supervised fine-tuning the model imitates good answers. In preference tuning it learns which of two answers is better: RLHF trains a reward model and optimises against it; **DPO** skips the separate reward model and trains directly on preference pairs. Too much pressure to please produces long, agreeable, over-confident answers.

##### Worked example
Logits [2, 1, 0] for "yes", "maybe", "no".

| T | yes | maybe | no |
|---|---|---|---|
| 0.5 | 0.87 | 0.12 | 0.02 |
| 1.0 | 0.67 | 0.24 | 0.09 |
| 2.0 | 0.51 | 0.31 | 0.19 |

With top-p = 0.9 at T = 1: "yes" (0.67) plus "maybe" (0.91 total) passes 0.9, so "no" is removed.

##### In code
```python
import numpy as np
def probs(z, T=1.0, top_p=1.0):
    p = np.exp(np.array(z) / T)
    p /= p.sum()
    order = np.argsort(-p)
    keep = order[: np.searchsorted(np.cumsum(p[order]), top_p) + 1]
    out = np.zeros_like(p)
    out[keep] = p[keep]
    return out / out.sum()
for T in (0.5, 1.0, 2.0):
    print(T, probs([2, 1, 0], T).round(2))
print(probs([2, 1, 0], 1.0, 0.9).round(2))
```

##### When to use it
Low temperature for extraction, classification, code and anything you will parse. Higher for ideas and variety. Use a schema whenever a program reads the output, and still validate values in code: a date can be well formed and wrong.

##### Common mistakes
- Tuning temperature to fix a knowledge problem.
- Changing temperature and top-p together, so you cannot tell which mattered.
- Judging a setting from one sample. Run a test set several times.

##### Check yourself
1. What happens as T approaches 0? → *It becomes greedy: the top token almost always wins.*
2. Does structured output guarantee truth? → *No, only the format.*
3. What does DPO learn from? → *Pairs of preferred and rejected answers.*

##### Read for this card
Written from general knowledge.

---

### E-08 ⭐ Retrieval-augmented generation (RAG)
**Covers:** ai-eng 03.05 Retrieval-augmented generation

**Big idea:** Look things up first, then let the model answer from what you found.

**Offline:** split documents into **chunks**, embed them, store them. **Online:** embed the question, retrieve top chunks, put them into the prompt with an instruction to answer only from them and cite which chunk, then generate.

Most RAG failures are retrieval failures. Chunks that are too big dilute meaning; too small lose context. Start around 300 to 500 tokens with a little overlap, keep headings with their text, then measure. Evaluate two things separately: **retrieval** (was the right chunk in the top k?) and **generation** (is the answer supported by the chunks, which is called **faithfulness**, and does it answer the question?). Allow "I don't know". And remember that retrieved text is untrusted: a document can contain instructions aimed at your model (**prompt injection**).

**In practice:** Debug RAG from left to right. First print the retrieved chunks and ask: could a person answer from these alone? If not, work on chunking, search or the documents themselves. Only when the answer is clearly in the chunks should you touch the prompt. Also keep a list of questions that have no answer in your documents, and check that the system admits it instead of inventing one.

**Math in plain words:** **recall@5** = questions whose correct chunk appears in the top 5, divided by all questions. 41 of 50 = 0.82. No generation tweak can fix the other 9.

**Check:** Answer is wrong but the right chunk was retrieved. Which part do you fix? → *Generation: prompt, ordering, model or too much noise in context.*

> **Build this:** "RAG X-ray". Ask a question, see chunks light up with scores, the assembled prompt, the answer, and each sentence linked to its supporting chunk.

**Free sources:** [Hugging Face LLM course](https://huggingface.co/learn/llm-course); [Ragas documentation](https://docs.ragas.io); [Pinecone Learn](https://www.pinecone.io/learn/)

#### Deep dive

##### How it works
RAG splits the problem in two: a search system decides **what the model reads**, and the model decides **how to say it**.

**Chunking** choices, from simple to rich: fixed size with overlap; split at headings and paragraphs; add the document title and section path to each chunk so it makes sense alone; retrieve small chunks but send the model the surrounding section.

**Query side.** Real questions are short and vague, or depend on the chat so far. Rewrite "what about for credit cards?" into a standalone question before searching.

**Prompt side.** Put each chunk in a clearly marked block with an ID. Say: answer only from these, cite IDs, say "not found" if absent. Then check in code that cited IDs exist.

**Debug by stage.** For each bad answer ask in order: is the fact in the documents at all? Was it in a chunk? Was that chunk retrieved? Was it in the prompt? Did the model use it? Each "no" points to a different fix.

##### Worked example
50 test questions, each with a known source chunk.

- Retrieval: the right chunk is in the top 5 for 40 of them. Recall@5 = 80%.
- Generation: of those 40, 36 answers are correct and supported.
- End to end = 36 ÷ 50 = 72%.

Improving the model can win at most 4 questions. Improving retrieval can win up to 10. Work on retrieval first.

##### In code
```python
docs = {"c1": "Card limits can be changed in the mobile app under Cards.",
        "c2": "Transfers above the daily limit are rejected.",
        "c3": "Branches open Monday to Friday."}
def retrieve(question, k=2):
    words = set(question.lower().split())
    score = lambda t: len(words & set(t.lower().replace(".", "").split()))
    return sorted(docs, key=lambda i: -score(docs[i]))[:k]
q = "how do I change my card limits"
ids = retrieve(q)
context = "\n".join(f"[{i}] {docs[i]}" for i in ids)
print(ids)
print(f"Answer only from the sources and cite ids. If absent, say not found.\n{context}\nQuestion: {q}")
```
Word overlap stands in for embeddings so you can see the whole pipeline. Swap in a real retriever and send the prompt to a model.

##### When to use it
Use RAG for facts that are private, change often or must be cited. Do not use it to teach tone or format; that is prompting or fine-tuning. If all documents fit comfortably in the context window and cost is fine, just include them.

##### Common mistakes
- Judging only final answers, so you cannot locate the failure.
- Poor document parsing: broken tables and headers ruin chunks before any model is involved.
- Trusting citations without checking that the cited text supports the claim.

##### Check yourself
1. Right chunk retrieved, answer wrong. Which stage? → *Generation.*
2. Why rewrite follow-up questions? → *Retrieval needs a question that stands alone.*
3. Recall@5 is 60%. Ceiling for answers? → *About 60%.*

##### Read for this card
- [NirDiamant/RAG_Techniques: fusion_retrieval.ipynb](https://github.com/NirDiamant/RAG_Techniques/blob/HEAD/all_rag_techniques/fusion_retrieval.ipynb): retrieval design
- [NirDiamant/RAG_Techniques: reranking.ipynb](https://github.com/NirDiamant/RAG_Techniques/blob/HEAD/all_rag_techniques/reranking.ipynb): reranking retrieved passages

---

### E-09 ⭐ Attention: each token looks around
**Covers:** ai-eng 04.02 Attention; ai-eng 04.05 What attention changes; ai-eng 05.01 Masked attention; ai-eng 05.02 Multi-head attention

**Big idea:** Attention lets each token gather information from the tokens that matter to it.

Each token produces three vectors. **Query**: what am I looking for? **Key**: what do I offer? **Value**: what I pass on if chosen. Compare a token's query with every key (dot product), turn the scores into weights with **softmax**, and take the weighted average of the values. In "the animal did not cross because **it** was tired", the query of "it" can match the key of "animal".

**Masked (causal) attention** hides future tokens, so the model cannot peek at the answer it is learning to predict. **Multi-head attention** runs several smaller attentions side by side, so one head can track grammar while another tracks references. Before attention, older sequence models passed information step by step and forgot; attention connects any two positions directly and computes them in parallel. The price: work grows with the **square** of the length.

**In practice:** A helpful way to picture it: each word is a person in a meeting. The query is the question they are asking, the key is the name badge saying what each person knows, and the value is what that person actually says. Everyone listens most to the people whose badge matches their question. Then they update their own notes, and the next layer holds another round.

**Math in plain words:** Attention(Q,K,V) = softmax(QKᵀ/√d) V. Dividing by √d stops scores from getting so large that softmax puts everything on one token.

**Check:** Prompt length doubles. Attention score computations grow by? → *About 4×.*

> **Build this:** "Who looks at whom". Click a word; lines to other words thicken by weight. Toggle causal mask and switch heads.

**Free sources:** [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/); [Transformer Explainer](https://poloclub.github.io/transformer-explainer/); [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

#### Deep dive

##### How it works
Start with token vectors X, one row per token. Three learned matrices make Q = XW_q, K = XW_k and V = XW_v.

1. Scores S = QKᵀ / √d. Row i holds how much token i wants each token j.
2. Causal mask: set entries where j > i to minus infinity.
3. Softmax each row, so weights are positive and sum to 1.
4. Output = weights × V. Each token becomes a blend of the values it attended to.

**Multi-head** attention splits d into h smaller pieces, runs these steps for each, joins the results and mixes them with one more matrix. Each head can learn a different relation at about the same total cost as one big head.

**Self-attention** takes Q, K and V from the same text. **Cross-attention** takes queries from one sequence and keys and values from another, as in translation.

Attention weights are tempting to read as explanations. Treat them as hints: the information is mixed again by many later layers.

##### Worked example
Two tokens with d = 2. Token 2's query is [1, 1]. Keys: k₁ = [1, 0], k₂ = [0, 1]. Values: v₁ = [10, 0], v₂ = [0, 10].

Scores: 1 and 1. Divided by √2: 0.71 each. Softmax: 0.5 and 0.5. Output = [5, 5].

Change k₁ to [3, 0]: scores 2.12 and 0.71, weights 0.80 and 0.20, output [8, 2]. The query now takes mostly from token 1.

##### In code
```python
import torch, torch.nn.functional as F
torch.manual_seed(0)
x = torch.randn(1, 4, 8)
q, k, v = (torch.nn.Linear(8, 8, bias=False)(x) for _ in range(3))
scores = q @ k.transpose(-2, -1) / 8**0.5
mask = torch.triu(torch.ones(4, 4), diagonal=1).bool()
w = F.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
print(w[0])
print(torch.allclose(w @ v, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-6))
```
The printed matrix is lower triangular and each row sums to 1. The last line shows your version matches the built-in one.

##### When to use it
This is the card to know cold. It explains long-context cost, the KV cache, why order matters in prompts, and most of the efficiency research you will read.

##### Common mistakes
- Softmax over the wrong dimension (it must be over keys).
- Masking after softmax, so rows no longer sum to 1.
- Forgetting the √d and getting very peaked weights that train badly.

##### Check yourself
1. Why the mask in a language model? → *So a token cannot see tokens that come after it.*
2. Cost when length doubles? → *About four times for the score matrix.*
3. Where do Q, K, V come from in self-attention? → *All from the same sequence.*

##### Read for this card
- [d2l-ai/d2l-en: self-attention-and-positional-encoding.md](https://github.com/d2l-ai/d2l-en/blob/HEAD/chapter_attention-mechanisms-and-transformers/self-attention-and-positional-encoding.md): self-attention over a whole sequence

---

### E-10 ⭐ Position and the transformer block
**Covers:** ai-eng 04.01 Positional embeddings; ai-eng 04.03 Transformer architecture

**Big idea:** A transformer is one block repeated many times, plus a way to know word order.

Attention on its own treats a sentence as a bag of words. **Positional information** fixes that. Early models added a position vector to each token. Most current models use **RoPE** (rotary position embedding), which rotates queries and keys by an angle that depends on position, so scores depend on the distance between tokens.

A modern **block** is: normalise → attention → add the input back → normalise → **MLP** (feed-forward network) → add back again. The "add back" is a **residual connection**, a shortcut that lets information and gradients flow through deep stacks. Attention moves information **between** tokens; the MLP transforms each token **on its own**. After the last block, a final layer scores every word in the vocabulary.

**In practice:** When you read a model's printed structure, you will see the same block listed 20 to 80 times. Understand one and you understand them all. Depth lets the model build in stages: early layers tend to handle local word patterns, later ones combine them into meaning and task behaviour. That description is a useful tendency rather than a strict rule, so avoid assigning one job to one layer.

**Math in plain words:** "cat bites dog" and "dog bites cat" have the same tokens. Only position tells them apart.

**Check:** Which part mixes information across positions? → *Attention only.*

> **Build this:** "Block stack explorer". A vertical transformer; click any part to zoom in and see its input shape, output shape and one-line job.

**Free sources:** [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/); [RoPE paper](https://arxiv.org/abs/2104.09864); [LLM Visualization](https://bbycroft.net/llm)

#### Deep dive

##### How it works
Shuffle the input words and plain attention gives the same outputs, shuffled. So order must be injected.

**Added position vectors** (learned or built from sine waves) are summed with token vectors at the start. **RoPE** instead rotates each query and key, pair of numbers by pair, by an angle proportional to position. The dot product of two rotated vectors depends on the **difference** of the angles, so on the distance between tokens.

Inside a block, two sub-layers each follow the pattern x = x + sublayer(norm(x)).

- **Normalisation** (often RMSNorm) keeps values at a stable size.
- **Residual connections** give gradients a direct path through dozens of layers.
- **MLP**: widen (often about 4×), apply a non-linearity such as GELU or SwiGLU, narrow back. Most parameters live here.

The stream of vectors passed from block to block is often called the **residual stream**: every layer reads from it and adds to it.

##### Worked example
A small model with width 768, 12 layers, 12 heads.

- Attention per block: Q, K, V and output matrices = 4 × 768² ≈ 2.4 million.
- MLP per block: 768 × 3072 × 2 ≈ 4.7 million.
- One block ≈ 7.1 million; 12 blocks ≈ 85 million.
- Token embeddings: 50,000 × 768 ≈ 38 million.

Total about 124 million, which is the size of the smallest GPT-2. The MLP holds about two thirds of the block.

##### In code
```python
import torch, torch.nn as nn
class Block(nn.Module):
    def __init__(self, d=768, heads=12):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))
    def forward(self, x):
        mask = nn.Transformer.generate_square_subsequent_mask(x.size(1))
        h = self.n1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, is_causal=True)[0]
        return x + self.mlp(self.n2(x))
b = Block()
print(b(torch.randn(2, 5, 768)).shape, sum(p.numel() for p in b.parameters()))
```
The output shape equals the input shape, which is why blocks stack. The count is about 7.1 million.

##### When to use it
Use this to read model configuration files: layers, width, heads, and MLP size tell you memory and speed. Position handling explains why a model's quality can fall on inputs longer than it was trained for.

##### Common mistakes
- Thinking position is learned by attention itself.
- Removing residuals in a custom model and finding it no longer trains.
- Assuming a long context window means equal quality everywhere in it.

##### Check yourself
1. What breaks without positions? → *The model cannot tell word order.*
2. Where are most block parameters? → *In the MLP.*
3. What does a residual connection do? → *Adds the input back, giving information and gradients a shortcut.*

##### Read for this card
- [d2l-ai/d2l-en: self-attention-and-positional-encoding.md](https://github.com/d2l-ai/d2l-en/blob/HEAD/chapter_attention-mechanisms-and-transformers/self-attention-and-positional-encoding.md): why attention needs positions, and comparison with older sequence models
- [huggingface/course: 4.mdx](https://github.com/huggingface/course/blob/HEAD/chapters/en/chapter1/4.mdx): transformer architecture

---

### E-11 ⭐ Trace the shapes
**Covers:** ai-eng 05.03 Trace the shapes through a transformer

**Big idea:** If you can follow tensor shapes, you can read any model code.

Take batch B = 2, sequence T = 5, width d = 768, heads h = 12, vocabulary V = 50,000.

| Step | Shape |
|---|---|
| Token IDs | (2, 5) |
| Embeddings | (2, 5, 768) |
| Q, K, V split into heads | (2, 12, 5, 64) |
| Attention scores | (2, 12, 5, 5) |
| After attention, heads rejoined | (2, 5, 768) |
| MLP inside (4× wider) | (2, 5, 3072) → (2, 5, 768) |
| Final scores (logits) | (2, 5, 50000) |

Only the last position's scores are used to pick the next token when generating. During training all positions are used at once, giving five predictions per sentence for free.

**In practice:** Do this exercise on paper once, then in code by printing shapes after each line. When an error says shapes cannot be multiplied, it is naming the two numbers that should have matched. Read the message slowly, find those numbers in your table and you usually find the bug. A comment such as # (B, T, d) after each line is a habit that experienced model programmers use constantly.

**Check:** Why 64 in the head shape? → *768 divided by 12 heads.*

> **Build this:** "Shape tracer". Editable B, T, d, h, V; the table and 3D boxes update, with a red warning when d is not divisible by h.

**Free sources:** [LLM Visualization](https://bbycroft.net/llm); [nanoGPT](https://github.com/karpathy/nanoGPT)

#### Deep dive

##### How it works
Four habits make shapes readable.

1. **Name the axes**: batch, time, width, heads, head width, vocabulary.
2. **Matrix multiplication** acts on the last two axes; earlier axes come along for the ride.
3. **Splitting into heads** is a reshape then a swap: (B, T, d) → (B, T, h, d/h) → (B, h, T, d/h).
4. **Broadcasting** stretches axes of size 1. The (T, T) mask applies to every batch and head this way.

`view` and `reshape` change how numbers are grouped; `transpose` changes which axis is which. After a transpose the memory is no longer in order, so call `reshape` or `.contiguous().view`.

The loss expects (N, classes) scores and (N,) targets, so training code flattens batch and time together and shifts targets by one position: the input is tokens 0 to T−2 and the answer is tokens 1 to T−1.

##### Worked example
Memory for one forward pass with B = 8, T = 4,096, h = 12 in 16-bit floats.

Attention scores are (8, 12, 4096, 4096): about 1.6 billion numbers, 3.2 GB **per layer** if written out. The logits (8, 4096, 50000) are 1.6 billion numbers, another 3.3 GB. This is why efficient attention avoids storing scores (card E-13) and why generation computes logits only for the last position.

##### In code
```python
import torch
B, T, d, h, V = 2, 5, 768, 12, 50_000
x = torch.randn(B, T, d)
q = x.view(B, T, h, d // h).transpose(1, 2)
print(q.shape)
scores = q @ q.transpose(-2, -1)
print(scores.shape)
out = (scores.softmax(-1) @ q).transpose(1, 2).reshape(B, T, d)
print(out.shape)
logits = out @ torch.randn(d, V)
targets = torch.randint(V, (B, T))
loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, V), targets[:, 1:].reshape(-1))
print(logits.shape, round(loss.item(), 1))
```

##### When to use it
Any time you hit "size mismatch" or write a custom layer. Print shapes, or add `assert x.shape == (B, T, d)` at boundaries. Assertions are cheap documentation.

##### Common mistakes
- Using `view` to swap axes. The shape looks right and the data is scrambled.
- Forgetting the shift between inputs and targets, which lets the model copy its input and gives suspiciously low loss.
- Losing the batch axis with an accidental `squeeze`.

##### Check yourself
1. d = 1024, h = 16. Head width? → *64.*
2. Shape of attention scores? → *(B, h, T, T).*
3. Why only the last position when generating? → *Only it predicts the next new token.*

##### Read for this card
Written from general knowledge.

---

### E-12 The KV cache
**Covers:** ai-eng 04.04 KV Cache; ai-eng 06.04 Work through a KV-cache allocation

**Big idea:** Save the keys and values of past tokens so you do not recompute them, and pay in memory.

To produce token 101, attention needs keys and values for tokens 1 to 100. They never change, so keep them. Each new step then computes Q, K, V for one token only. Without a cache, generating gets slower and slower; with it, each step is cheap. The cache grows with every token and every simultaneous user, and often limits how many requests you can serve.

**Math in plain words:** bytes = 2 (K and V) × layers × KV heads × head size × bytes per number × tokens × requests. Example: 32 layers, 8 KV heads, head size 128, 16-bit (2 bytes): 2×32×8×128×2 = 131,072 bytes = **128 KB per token**. 8,000 tokens ≈ **1 GB**. On an 8 GB card that is a large bite.

**GQA** (grouped-query attention) lets several query heads share one key/value head, which shrinks the cache several times with little quality loss.

**Check:** Same model, 4,000 tokens, 4 users. Cache size? → *About 2 GB.*

> **Build this:** "Cache meter". Sliders for layers, heads, tokens, users, precision; a GPU memory bar fills with weights, cache and overhead, turning red past 8 GB.

**Free sources:** [LLM Inference Handbook](https://handbook.modular.com/); [BentoML LLM handbook](https://bentoml.com/llm)

#### Deep dive

##### How it works
Because of the causal mask, a past token never sees new ones, so its key and value never change. The cache stores them per layer and per head. Each step:

1. Compute query, key and value for the **newest token only**.
2. Append its key and value to the cache.
3. Attend from the new query over all cached keys.

Two phases follow. **Prefill** processes the whole prompt at once and fills the cache; it is compute-heavy and can use parallelism. **Decode** adds one token at a time; each step must read all the weights and the cache from memory, so memory speed limits it.

The cache must be cleared between unrelated requests. It is for inference only, not training.

Size = 2 (keys and values) × layers × KV heads × head width × tokens × bytes × sequences. **GQA** lowers the number of KV heads; multi-query attention takes it to one, which saves most but can cost quality.

##### Worked example
32 layers, 32 query heads, head width 128, 16-bit values, 8,000 tokens, one user.

- Standard (32 KV heads): 2 × 32 × 32 × 128 × 8,000 × 2 bytes ≈ 4.2 GB.
- GQA with 8 KV heads: about 1.05 GB.
- 10 users at once with GQA: about 10.5 GB, more than your 8 GB card before the weights.

##### In code
```python
def kv_gb(layers, kv_heads, head_dim, tokens, users=1, bytes_each=2):
    return 2 * layers * kv_heads * head_dim * tokens * users * bytes_each / 1e9
for kv_heads in (32, 8, 1):
    print(kv_heads, round(kv_gb(32, kv_heads, 128, 8000), 2))
free_gb = 2.5
per_user = kv_gb(32, 8, 128, 4000)
print(int(free_gb // per_user), "users at 4,000 tokens")
```

##### When to use it
The cache is on by default in every serving tool. You use this formula to pick context length and concurrency, and to explain an out-of-memory error that appears only with long chats or many users.

##### Common mistakes
- Budgeting memory for weights only.
- Allowing a huge maximum context that no request needs.
- Reusing a cache after editing earlier text; everything from the edit onwards is stale.

##### Check yourself
1. Which tokens' Q, K, V are computed at each decode step? → *Only the newest.*
2. Double the context: cache size? → *Doubles.*
3. What does GQA reduce? → *The number of key and value heads.*

##### Read for this card
- [rasbt/LLMs-from-scratch: README.md](https://github.com/rasbt/LLMs-from-scratch/blob/HEAD/ch04/03_kv-cache/README.md): how the cache is built and reset
- [rasbt/LLMs-from-scratch: README.md](https://github.com/rasbt/LLMs-from-scratch/blob/HEAD/ch04/04_gqa/README.md): grouped-query attention and the memory formula

---

### E-13 Paged attention and FlashAttention
**Covers:** ai-eng 06.01 Paged attention; ai-eng 06.03 FlashAttention

**Big idea:** One fixes wasted cache memory, the other fixes wasted data movement.

Reserving one long continuous block of cache per request wastes memory, because you do not know how long the answer will be. **PagedAttention** (from vLLM) stores the cache in small fixed-size blocks tracked by a table, like virtual memory in an operating system. Less waste means more requests at once, and identical beginnings can share blocks.

**FlashAttention** observes that GPUs compute faster than they can fetch data. Standard attention writes the huge T × T score table to slow memory. FlashAttention processes it in small **tiles** that stay in fast on-chip memory and never writes the full table. The result is the same maths (apart from floating-point rounding), just much faster and leaner. In PyTorch you usually get it by calling `scaled_dot_product_attention`.

**Check:** Does FlashAttention approximate attention? → *No. It reorders the computation.*

> **Build this:** "Tetris memory". Requests arrive with unknown lengths; compare contiguous reservation (gaps) with paged blocks (tight packing).

**Free sources:** [PagedAttention paper](https://arxiv.org/abs/2309.06180); [FlashAttention paper](https://arxiv.org/abs/2205.14135); [vLLM documentation](https://docs.vllm.ai/en/latest/)

#### Deep dive

##### How it works
**The waste.** A naive server reserves cache for the maximum length of each request. A request that stops after 100 tokens of a 4,000 limit wastes most of it.

**Paging.** The cache is cut into blocks of a fixed number of tokens. Each request has a table listing its blocks, which can sit anywhere in memory. A new block is given only when the last one fills.

**Sharing.** Blocks with identical content can be used by many requests. vLLM identifies a block by hashing its tokens together with everything before them, so two requests share it only if their whole beginning matches. A change at the start of the prompt breaks every later match.

**FlashAttention** reorganises the computation. It takes a tile of queries and keys into fast on-chip memory, computes scores there, keeps a running maximum and sum so softmax can be completed correctly across tiles, and updates the output without writing scores to GPU main memory. Memory needed grows with the length, not its square. The arithmetic count is unchanged.

##### Worked example
Block size 16 tokens. A request of 100 tokens uses 7 blocks = 112 slots, wasting 12. Reserving 4,000 slots would waste 3,900.

Prefix caching: 20 users share a 2,000-token system prompt. Without sharing: 40,000 cached tokens. With sharing: 2,000 plus each user's own text, and 19 of them skip reading the system prompt.

##### In code
```python
import hashlib
def blocks(tokens, size=4):
    parent, out = "", []
    for i in range(0, len(tokens) - len(tokens) % size, size):
        parent = hashlib.sha256((parent + "|" + " ".join(tokens[i:i+size])).encode()).hexdigest()[:8]
        out.append(parent)
    return out
system = "you are a helpful bank assistant answer briefly".split()
a = blocks(system + "how do i block my card".split())
b = blocks(system + "what is the daily limit".split())
print(len(set(a) & set(b)), "shared blocks")
print(len(set(blocks(["today"] + system)) & set(a)), "shared after adding one word in front")
```
Two blocks are shared; adding one word at the start leaves none.

##### When to use it
Put stable content (instructions, tool definitions, documents) **first** and changing content (date, user name, question) **last**. That one habit makes prefix caching work and costs nothing.

##### Common mistakes
- A timestamp at the top of the system prompt, which destroys reuse.
- Sharing caches across tenants without isolation; vLLM supports salts for this.
- Thinking FlashAttention reduces arithmetic. It reduces memory traffic.

##### Check yourself
1. What problem does paging solve? → *Memory reserved but never used.*
2. When can two requests share a block? → *When the block and everything before it are identical.*
3. FlashAttention avoids writing what? → *The full T × T score table.*

##### Read for this card
- [vllm-project/vllm: paged_attention.md](https://github.com/vllm-project/vllm/blob/HEAD/docs/design/paged_attention.md): block-based cache (noted there as a historical design document)
- [vllm-project/vllm: prefix_caching.md](https://github.com/vllm-project/vllm/blob/HEAD/docs/design/prefix_caching.md): hashing blocks so shared prefixes are reused

---

### E-14 Mixture of experts
**Covers:** ai-eng 06.02 Mixture of experts

**Big idea:** Keep many specialist sub-networks but run only a few for each token.

In a **MoE** layer, the single MLP is replaced by many **experts**. A small **router** picks the top few per token. The model has a large total parameter count (capacity) but a much smaller active count (compute per token). The catch: **all experts still have to be in memory**, or be fetched when needed. So a MoE can be fast per token yet too large for your GPU. Training must also stop the router from sending everything to the same experts (**load balancing**). Do not assume experts map to human topics; their specialisation is usually not that tidy.

**Math in plain words:** 8 experts, 2 active: you do a quarter of the expert compute but still store all 8.

**Check:** A model has 30B total and 3B active parameters. Which number decides whether it fits in memory? → *The total, 30B.*

> **Build this:** "Router". Tokens drop into a switchboard and light up 2 of 8 experts; counters show compute used versus memory held.

**Free sources:** [Switch Transformers paper](https://arxiv.org/abs/2101.03961); [Stanford CS336](https://cs336.stanford.edu)

#### Deep dive

##### How it works
For each token at each MoE layer, the router (a small linear layer) scores the experts, keeps the top k, runs only those, and adds their outputs weighted by the router's scores.

So two numbers describe a MoE: **total** parameters (memory and capacity) and **active** parameters (compute per token). The source's example is DeepSeek-V3: 671 billion in total, about 37 billion used per token, with 8 routed experts chosen from 256 plus one **shared expert** that every token uses. The shared expert holds common patterns so the others need not repeat them.

Training needs help to stay balanced. Without it, a few experts receive most tokens, learn more, and then receive even more. Penalties or capacity limits spread the load.

Serving is harder than for dense models: a batch of tokens scatters across experts, so work is uneven across GPUs.

##### Worked example
A model with 8 experts of 100 million parameters each per layer, top-2 routing, 24 layers.

- Expert parameters stored: 8 × 100 M × 24 = 19.2 billion.
- Used per token: 2 × 100 M × 24 = 4.8 billion.
- At 4 bits (0.5 byte): about 9.6 GB to store. Too big for an 8 GB card, even though it computes like a 5-billion model.

##### In code
```python
import torch
torch.manual_seed(0)
tokens = torch.randn(1000, 16)
router = torch.nn.Linear(16, 8)
w, idx = router(tokens).softmax(-1).topk(2)
print(torch.bincount(idx.flatten(), minlength=8))
print(w[0] / w[0].sum(), idx[0])
```
The first line shows how unevenly an untrained router spreads 2,000 assignments over 8 experts.

##### When to use it
When choosing a model for local use, check the total size, not the active size. MoE is attractive when you have enough memory and want speed, or in large serving fleets.

##### Common mistakes
- Comparing a MoE's total parameters with a dense model's and expecting the same quality or speed.
- Assuming unused experts need not be loaded.
- Describing an expert as "the maths expert" without evidence.

##### Check yourself
1. Which number decides memory? → *Total parameters.*
2. Why load balancing? → *Otherwise a few experts take most tokens.*
3. What is a shared expert? → *One that is active for every token.*

##### Read for this card
- [rasbt/LLMs-from-scratch: README.md](https://github.com/rasbt/LLMs-from-scratch/blob/HEAD/ch04/07_moe/README.md): routing, total versus active parameters, shared expert

---

### E-15 Smaller and sparser: quantization, distillation, sparse attention
**Covers:** ai-eng 07.01 Quantization; ai-eng 07.02 Sparse attention; ai-eng 07.03 Teaching a smaller model

**Big idea:** Three ways to make a model cheaper: fewer bits, fewer connections, or a smaller student.

**Quantization** stores weights with fewer bits. 4-bit cuts memory to roughly a quarter of 16-bit, usually with a modest quality drop that you must measure on your task. (Details: card I-13.)

**Sparse attention** lets each token attend to only some tokens, such as a sliding window of neighbours plus a few global ones. Cost then grows roughly in a straight line instead of squared, at the risk of missing a distant link.

**Distillation** trains a small **student** to imitate a large **teacher**. The teacher's full probabilities carry more information than a single right answer: they show which wrong answers were nearly right. Check the licence before training on another model's outputs.

**Check:** Which of the three creates a new, smaller model? → *Distillation.*

> **Build this:** "Three diets". One model shown three ways, with before/after bars for memory, speed and quality for each technique.

**Free sources:** [Distillation paper](https://arxiv.org/abs/1503.02531); [Longformer (sparse attention)](https://arxiv.org/abs/2004.05150); [BentoML LLM handbook](https://bentoml.com/llm)

#### Deep dive

##### How it works
**Quantization** maps weights to a small set of levels with a scale per group of values. **Post-training** quantization is applied to a finished model. **Quantization-aware** training lets the model adapt during training, keeping more quality.

**Sparse attention** fixes which pairs may interact: a sliding window, a few global tokens, or dilated gaps. With window w, cost is about T × w instead of T². Stacking layers lets information travel far in several hops. Some models mix window layers with occasional full layers.

**Distillation** minimises the difference between student and teacher probability distributions, often with a raised temperature so small probabilities are visible, combined with the ordinary loss on true answers. For LLMs, a common practical form is simpler: let the teacher write answers, filter them, and fine-tune the student on them.

The three combine: distil, then quantize.

##### Worked example
**Size.** A 7-billion model: 16-bit = 14 GB; 8-bit = 7 GB; 4-bit = 3.5 GB plus some overhead. Only the last fits comfortably in 8 GB with a cache.

**Attention.** T = 32,000, window 1,000: full attention has about 1.0 billion score pairs; windowed about 32 million, 31 times fewer.

**Soft targets.** Teacher logits [4, 3, −2] at temperature 2 give about [0.61, 0.37, 0.03]. The student learns that class two is nearly right and class three is not.

##### In code
```python
import numpy as np
rng = np.random.default_rng(0)
w = rng.normal(0, 0.02, 10_000).astype("float32")
for bits in (8, 4, 2):
    levels = 2 ** (bits - 1) - 1
    scale = np.abs(w).max() / levels
    back = np.round(w / scale).clip(-levels, levels) * scale
    print(bits, "bits, relative error", round(float(np.linalg.norm(w - back) / np.linalg.norm(w)), 3))
teacher = np.array([4.0, 3.0, -2.0])
p = np.exp(teacher / 2)
print((p / p.sum()).round(2))
```
Error grows quickly below 4 bits. Real schemes use per-block scales and better level placement to do far better than this.

##### When to use it
Quantize first: it is the cheapest win for local use. Distil when you have a narrow, high-volume task and a strong teacher. Sparse attention is a model design choice you meet when picking long-context models.

##### Common mistakes
- Judging a quantized model by a short chat. Run your evaluation set.
- Distilling on the teacher's mistakes without filtering.
- Ignoring licence terms on using outputs for training.

##### Check yourself
1. 13 B parameters at 4-bit: roughly? → *About 6.5 GB plus overhead.*
2. Risk of windowed attention? → *Missing links between distant tokens.*
3. What do soft targets add? → *How wrong each wrong answer is.*

##### Read for this card
Written from general knowledge.

---

### E-16 Speculative decoding and picking the right optimisation
**Covers:** ai-eng 07.04 Speculative decoding; ai-eng 07.05 Match the optimization to the bottleneck

**Big idea:** Let a small model guess ahead and the big one verify; and never optimise before you know what is slow.

The **draft** model proposes several tokens. The **target** model checks them all in one pass and accepts them up to the first one it rejects, then corrects it. With the proper acceptance rule, the output follows the same distribution as the target alone. It helps when the draft is often right and costs little; otherwise it can slow you down.

| Symptom | Likely bottleneck | Try |
|---|---|---|
| Long wait before first token | reading the prompt, or queueing | shorter prompt, prefix caching |
| Slow word-by-word output | memory bandwidth | quantize, smaller model, speculation |
| Out of memory | weights or KV cache | quantize, shorter context, fewer parallel requests |
| Few users served at once | scheduling | continuous batching, paged cache |

**Check:** The first token takes 8 s, then text flies. Will speculative decoding help? → *No. The problem is before decoding.*

> **Build this:** "Bottleneck doctor". Pick a symptom; an animated timeline shows where time goes and which fix shortens which segment.

**Free sources:** [Speculative decoding paper](https://arxiv.org/abs/2211.17192); [LLM Inference Handbook](https://handbook.modular.com/)

#### Deep dive

##### How it works
Generation is memory-bound: each new token means reading all weights once. Checking several proposed tokens in one pass reads the weights once for several positions. That is the whole gain of speculative decoding.

Acceptance keeps the output honest. For each drafted token x, accept with probability min(1, p_target(x) ÷ p_draft(x)). On rejection, sample from the target's leftover probability and discard the later drafts. With greedy decoding it is simply: accept while the draft matches the target's top choice.

Drafts can come from a small model, from extra heads on the main model, or from the prompt itself: when editing a document, the next tokens are often a copy of earlier text.

For optimisation in general, measure first: time to first token, time per token, memory, and utilisation. Change one thing and measure again.

##### Worked example
Each draft token is accepted with probability a = 0.7, and you draft k = 4.

Expected accepted tokens = (1 − a^k) ÷ (1 − a) × a ≈ 1.77, plus 1 token the target supplies itself ≈ 2.8 tokens per target pass.

If a target pass costs 1 unit and drafting 4 tokens costs 0.3, you get 2.8 tokens for 1.3 units: about 2.1 times faster. With a = 0.2 you get about 1.25 tokens for 1.3 units: slower than not speculating.

##### In code
```python
def speedup(a, k, draft_cost_per_token=0.075):
    accepted = sum(a ** i for i in range(1, k + 1))
    return (accepted + 1) / (1 + k * draft_cost_per_token)
for a in (0.2, 0.5, 0.7, 0.9):
    print(a, [round(speedup(a, k), 2) for k in (2, 4, 8)])
```
Longer drafts pay off only when acceptance is high.

##### When to use it
Try it when a single user waits on long, predictable output (code edits, document rewrites) and you have spare compute. It helps less when the server is already busy with many batched requests.

##### Common mistakes
- Optimising before finding the slow stage.
- Using a draft model with a different tokenizer.
- Judging on one friendly prompt. Acceptance varies a lot by task.

##### Check yourself
1. Why does speculation help at all? → *Verifying several tokens costs about one pass of weight reading.*
2. Does it change output quality? → *Not with the correct acceptance rule.*
3. Long wait before the first token: try what? → *Shorter prompts and prefix caching.*

##### Read for this card
Written from general knowledge.

---

### E-17 ⭐ Reasoning models and chain of thought
**Covers:** ai-eng 08.01 Reasoning models with human feedback; ai-eng 08.02 Chain of thought; ai-eng 08.04 Tree of thought

**Big idea:** Giving a model room to write intermediate steps often improves hard answers.

A token is one fixed unit of computation. Forcing an answer immediately gives a multi-step problem very little computation. **Chain of thought** lets the model work step by step first. **Reasoning models** are post-trained to do this, using human preferences and, increasingly, **verifiable rewards**: the answer is checked automatically (a unit test passes, a number matches). **Self-consistency** samples several chains and takes the majority answer. **Tree of thought** goes further: branch into options, score them, explore the promising ones, back up from dead ends. It costs many more calls, so save it for search-like problems.

A written chain of thought is not guaranteed to be the true reason for the answer. Verify results, not the story.

**In practice:** Treat thinking time as a budget. Run your test set once with a fast mode and once with reasoning, then compare accuracy, latency and tokens side by side. Often only a slice of hard cases benefits, and you can route just those to the slower mode. For anything with a checkable answer, such as arithmetic, code or a schema, add the check: it is worth more than a longer explanation.

**Check:** When is chain of thought wasted money? → *Simple lookups or classifications the model already gets right directly.*

> **Build this:** "Branching solver". A puzzle expands as a tree; nodes get scores; pruned branches fade; a counter shows model calls used.

**Free sources:** [Chain-of-thought paper](https://arxiv.org/abs/2201.11903); [Tree of Thoughts paper](https://arxiv.org/abs/2305.10601); [RLHF Book](https://rlhfbook.com/)

#### Deep dive

##### How it works
Each generated token adds computation and writes something the next steps can read. A scratchpad lets the model hold intermediate results in its context instead of doing everything inside one forward pass.

Ways to get it, from cheap to costly:
1. **Ask** for steps before the answer (ordinary models).
2. Use a **reasoning model**, which does this on its own and often lets you set an effort level.
3. **Self-consistency**: sample n times, vote.
4. **Verify and retry**: check the answer in code and try again on failure.
5. **Search**: tree-structured exploration with scoring.

**Verifiable rewards** drive much of the training: generate many attempts at problems with checkable answers and reinforce the ones that pass.

With reasoning models, state the goal, constraints and what a good answer looks like. Long instructions on how to think often help less.

##### Worked example
A model solves a problem type correctly 60% of the time per sample, errors independent.

Majority of 5 samples: probability that at least 3 are right = 10×0.6³×0.4² + 5×0.6⁴×0.4 + 0.6⁵ ≈ 0.68. Five times the cost for 8 points.

With a checker that recognises a correct answer: probability of at least one success in 5 = 1 − 0.4⁵ ≈ 0.99. A good verifier is worth far more than voting.

##### In code
```python
from math import comb
import random
def majority(p, n):
    return sum(comb(n, k) * p**k * (1-p)**(n-k) for k in range(n//2 + 1, n+1))
def with_checker(p, n):
    return 1 - (1 - p) ** n
for n in (1, 5, 11):
    print(n, round(majority(0.6, n), 2), round(with_checker(0.6, n), 3))
print(majority(0.4, 11))
```
The last line shows voting makes things worse when a single sample is right less than half the time (in a two-answer setting).

##### When to use it
Use reasoning for multi-step planning, maths, debugging and analysis with several constraints. Skip it for lookup, extraction and formatting, where it adds delay and cost.

##### Common mistakes
- Trusting the written reasoning as a faithful record.
- Paying for heavy reasoning on easy requests; route by difficulty.
- Forgetting that reasoning tokens are billed and count against limits.

##### Check yourself
1. What beats voting? → *A reliable automatic check.*
2. When does voting hurt? → *When single attempts are usually wrong.*
3. Why can step-by-step help? → *More computation, and intermediate results are written where later steps read them.*

##### Read for this card
Written from general knowledge.

---

### E-18 ⭐ Tool use and diagnosing failures
**Covers:** ai-eng 08.03 Tool usage in LLMs; ai-eng 08.05 Diagnose four reasoning failures

**Big idea:** A model cannot run code or query a database; it can only ask your program to.

**Tool calling:** you describe functions (name, purpose, parameters). The model replies with a structured request. **Your code** validates it, runs it, and sends the result back. The model then answers. Because your code executes, your code is the security boundary: validate arguments, limit permissions, require confirmation for actions that change things.

When a reasoning task fails, name the failure before fixing it:

| Failure | Sign | Fix |
|---|---|---|
| Missing knowledge | confident wrong fact | retrieval |
| Wrong calculation | right method, wrong number | give it a calculator or code tool |
| Lost the constraint | ignores a requirement | shorter context, restate constraints, check output in code |
| Bad plan | wrong steps | decompose the task, use a reasoning model, add verification |

**In practice:** Start with one tool and write its description as if for a new teammate: what it does, when to use it, what each argument means and what it returns. Vague descriptions cause most wrong tool calls. Return short, clear results and helpful error messages, because the model reads them and can correct itself. Log every call with its arguments so you can replay a failure later.

**Check:** The model multiplies two large numbers wrongly. Best fix? → *A tool that computes it.*

> **Build this:** "Tool call replay". A message sequence animates: model request → your code checks → function runs → result returns → final answer. A toggle injects a bad argument to show validation.

**Free sources:** [Hugging Face agents course](https://huggingface.co/learn/agents-course); [ReAct paper](https://arxiv.org/abs/2210.03629)

#### Deep dive

##### How it works
A tool is described by a name, a plain description and a parameter schema. The description is effectively a prompt: it tells the model **when** to use the tool and what each argument means.

The round trip:
1. You send the conversation plus tool descriptions.
2. The model returns either text or a tool request with arguments.
3. Your code checks the arguments, checks permission, runs the function.
4. You send back the result or a clear error.
5. The model continues, perhaps with another call.

Good tools are few, clearly different, and return compact results. A helpful error ("date must be YYYY-MM-DD") lets the model correct itself.

To diagnose failures, keep **traces** of every step. Read twenty bad cases, label each with a failure type, count them, and fix the biggest group. This beats guessing.

##### Worked example
60 test tasks, 18 fail. Labels: wrong tool 2, bad arguments 3, missing knowledge 9, calculation 3, other 1.

Retrieval could fix up to 9 (15 points of success). A better tool description fixes up to 5. A bigger model might fix a few of everything, at higher cost on every call. Start with retrieval.

##### In code
```python
import json
def get_balance(account_id: str) -> float:
    return {"A1": 250000.0}[account_id]
TOOLS = {"get_balance": (get_balance, {"account_id": str})}
def run(call_json):
    call = json.loads(call_json)
    if call.get("name") not in TOOLS:
        return {"error": "unknown tool"}
    fn, schema = TOOLS[call["name"]]
    args = call.get("arguments", {})
    if set(args) != set(schema) or any(not isinstance(args[k], t) for k, t in schema.items()):
        return {"error": f"expected arguments {list(schema)}"}
    try:
        return {"result": fn(**args)}
    except KeyError:
        return {"error": "account not found"}
for request in ('{"name":"get_balance","arguments":{"account_id":"A1"}}',
                '{"name":"delete_all","arguments":{}}',
                '{"name":"get_balance","arguments":{"account_id":7}}'):
    print(run(request))
```
The model only ever produces the request string. Everything that matters for safety is in your code.

##### When to use it
Give tools for anything that must be exact or current: calculation, search, database reads. Keep actions that change data behind confirmation.

##### Common mistakes
- One giant tool with many modes.
- Passing model text straight into SQL or a shell.
- Returning thousands of rows into the context.

##### Check yourself
1. Who executes a tool? → *Your program.*
2. Why return readable errors? → *So the model can fix its next call.*
3. First step when debugging failures? → *Read and label real traces.*

##### Read for this card
- [anthropics/claude-cookbooks: README.md](https://github.com/anthropics/claude-cookbooks/blob/HEAD/patterns/agents/README.md): common building blocks around model calls

---

### E-19 ⭐ Agents, context engineering and MCP
**Covers:** ai-eng 09.01 Context engineering; ai-eng 09.02 The agent loop; ai-eng 09.03 Model Context Protocol; ai-eng 09.04 Build an agent plan you can check

**Big idea:** An agent is a model in a loop with tools, and its quality depends on what you put in front of it.

**The loop:** look at the goal and history → pick an action → run it → observe the result → repeat until done or a limit is reached. Always set limits on steps, time and money. Use a fixed workflow when you know the steps; use an agent only when you cannot know them in advance.

**Context engineering** is choosing what goes into the window: instructions, relevant documents, tool descriptions, notes, history. More is not better; irrelevant text distracts. Summarise old turns and fetch details only when needed. **MCP** (Model Context Protocol) is an open standard plug: a **server** exposes tools, resources and prompts, and any compatible app can connect, so you write an integration once. A **checkable plan** gives every step a verifiable finish line ("test passes", "file exists"), not "improve the code".

**In practice:** Your first agent should be boring: one goal, two or three tools, at most five steps and a full log. Read ten complete runs line by line. You will see it repeat itself, pick the wrong tool or forget the goal, and each of those points to a fix in tool descriptions or context. Add memory, planning or extra agents only after a specific failure calls for them.

**Math in plain words:** if each step succeeds 95% of the time, 10 steps in a row succeed 0.95¹⁰ ≈ 60%. Fewer steps and verification matter a lot.

**Check:** Why add a check after each step? → *Errors are caught before they compound.*

> **Build this:** "Agent control room". Watch the loop run; panels show the context window filling up, each tool call, the step budget and a kill switch.

**Free sources:** [Anthropic: building effective agents](https://www.anthropic.com/research/building-effective-agents); [Hugging Face MCP course](https://huggingface.co/learn/mcp-course); [Model Context Protocol](https://modelcontextprotocol.io); [Hugging Face context course](https://huggingface.co/learn/context-course/unit0/introduction)

#### Deep dive

##### How it works
**Workflows** have a path you wrote: **chaining** (step after step), **routing** (classify, then send to a specialist), **parallelisation**, **orchestrator and workers**, and **evaluator and optimiser** (one drafts, one critiques). An **agent** chooses its own path inside a loop.

Start at the simplest level that works: one call, then a workflow, then an agent.

**Context** is a budget. Techniques: summarise or drop old turns; keep a notes file outside the window; fetch documents only when needed; give a sub-task to a separate call with a clean context and return only its result.

**MCP** has three roles. The **host** is your AI application. It creates one **client** per **server**. A server offers **tools** (actions), **resources** (data to read) and **prompts** (templates). Messages use JSON-RPC. Local servers talk over standard input and output; remote ones over HTTP.

##### Worked example
An agent succeeds at each step with probability 0.95 and needs 12 steps with no recovery: 0.95¹² ≈ 0.54. Almost half of runs fail somewhere.

Add a check after each step that catches and fixes 80% of errors: per-step success 0.99, overall 0.99¹² ≈ 0.89. Verification matters more than a slightly better model.

##### In code
```python
def agent(goal, model, tools, max_steps=8):
    history = [f"goal: {goal}"]
    for step in range(max_steps):
        action, arg = model(history)
        if action == "finish":
            return arg
        result = tools[action](arg) if action in tools else "error: unknown tool"
        history.append(f"{action}({arg}) -> {result}")
    return "stopped: step limit"
def scripted(history):
    if len(history) == 1:
        return "add", (2, 3)
    return "finish", history[-1]
print(agent("add 2 and 3", scripted, {"add": lambda a: a[0] + a[1]}))
```
A scripted stand-in replaces the model so the loop is easy to see. A real agent is this loop with a model call inside.

##### When to use it
Use agents for open tasks where the next step depends on what you find, such as investigating a bug or a case. Use workflows when the steps are known, since they are cheaper and testable.

##### Common mistakes
- No step, time or money limits.
- Stuffing every tool and document into the context.
- Connecting a third-party server without reviewing what it can access.

##### Check yourself
1. Agent or workflow for a fixed five-step report? → *Workflow.*
2. What are MCP's three server primitives? → *Tools, resources and prompts.*
3. 0.9 per step over 10 steps? → *About 0.35.*

##### Read for this card
- [modelcontextprotocol/modelcontextprotocol: architecture.mdx](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/HEAD/docs/docs/2026-07-28/learn/architecture.mdx): host, client, server, layers and primitives
- [anthropics/claude-cookbooks: README.md](https://github.com/anthropics/claude-cookbooks/blob/HEAD/patterns/agents/README.md): workflow patterns

---

# Part 3: AI Research

From first principles to running your own experiments.

### R-01 Functions, derivatives and the chain rule
**Covers:** ai-research 01.01 Functions; ai-research 01.02 Derivatives; ai-research 01.04 Gradients; ai-research 01.06 Derivation Rules & Examples; ai-research 01.07 The Chain Rule

**Big idea:** A network is functions inside functions, and the chain rule tells you how blame flows back through them.

A **function** maps input to output. Its derivative says how sensitive the output is. A few rules cover most needs: the slope of x² is 2x; of eˣ is eˣ; of ln x is 1/x; of a sum is the sum of slopes. The **chain rule** handles nesting: if y = f(g(x)) then dy/dx = f′(g(x)) · g′(x). In words, multiply the sensitivities along the path. See M-09 for gradients.

**Math in plain words:** gears. If gear B turns 3 times per turn of A, and C turns 2 times per turn of B, then C turns 6 times per turn of A.

**Check:** Slope of (2x + 1)² at x = 1? → *2 × (3) × 2 = 12.*

> **Build this:** "Gear train". Connected gears, each labelled with a local slope; turning the first shows the product at the end.

**Free sources:** [3Blue1Brown calculus](https://www.3blue1brown.com/?topic=calculus); [d2l.ai](https://d2l.ai)

#### Deep dive

##### How it works
Think of each function as a gear. Turn the first a little, and the movement passes through each gear, multiplied by that gear's ratio. The chain rule is that multiplication.

Rules worth knowing by heart:

| Function | Derivative |
|---|---|
| xⁿ | n·xⁿ⁻¹ |
| eˣ | eˣ |
| ln x | 1/x |
| sigmoid σ(x) | σ(x)·(1 − σ(x)) |
| ReLU max(0, x) | 1 if x > 0, else 0 |

The activation slopes explain a lot of history. The sigmoid's slope is never above 0.25. Multiply ten of them and at most 0.25¹⁰, about one millionth, of the signal survives: the **vanishing gradient**. ReLU passes a slope of 1 when active, which is one reason deep networks became trainable. Its own risk is a unit stuck below zero that never learns again.

With several paths from an input to the output, take the product along each path and **add** the paths.

##### Worked example
y = ln(1 + e^(2x)) at x = 0.

- Inner: u = 2x = 0, slope 2.
- Middle: v = 1 + e^u = 2, slope e^u = 1.
- Outer: y = ln v, slope 1/v = 0.5.
- dy/dx = 0.5 × 1 × 2 = 1.

Check numerically: at x = 0.001, y ≈ 0.69415; at x = 0, y ≈ 0.69315. The change is 0.001 per 0.001.

##### In code
```python
import math
f = lambda x: math.log(1 + math.exp(2 * x))
h = 1e-6
print((f(h) - f(-h)) / (2 * h))
sig = lambda x: 1 / (1 + math.exp(-x))
slope = 1.0
for _ in range(10):
    slope *= sig(0) * (1 - sig(0))
print(slope)
```
The first line prints 1. The second shows ten sigmoid slopes at their best: about 0.000001.

##### When to use it
This underlies every training problem that mentions vanishing or exploding gradients. When a deep custom model will not train, check gradient sizes layer by layer.

##### Common mistakes
- Forgetting the inner derivative (the 2 in e^(2x)).
- Adding slopes along one path instead of multiplying.
- Using a numerical step that is far too small, where rounding error dominates.

##### Check yourself
1. d/dx of (3x + 1)²? → *6(3x + 1).*
2. Largest slope of the sigmoid? → *0.25.*
3. Two paths carry an input to the output. Combine how? → *Multiply along each, then add.*

##### Read for this card
Written from general knowledge.

---

### R-02 ⭐ Backpropagation
**Covers:** ai-research 01.08 Backprop in Python; ai-research 01.09 The Jacobian Matrix; ai-research 01.10 Hadamard Product (Element-wise Op)

**Big idea:** Backpropagation computes every weight's gradient in one backward sweep.

**Forward pass:** compute outputs and remember intermediate values. **Backward pass:** start with "loss changes 1 per unit of loss", then walk the **computation graph** backwards, multiplying by each operation's local slope and **adding** contributions when a value was used twice. PyTorch's **autograd** records the graph and does this when you call `loss.backward()`. Gradients accumulate, so you call `optimizer.zero_grad()` each step.

The **Hadamard product** ⊙ multiplies matching elements (not matrix multiplication). It appears when an activation is applied element by element, because its Jacobian is diagonal and simplifies to ⊙. See M-10.

**In practice:** You will almost never write backward passes at work, but doing it once explains many later mysteries: why memory use during training is far higher than during inference (intermediate values are kept), why a stray non-differentiable step silently stops learning, and why torch.no_grad() makes evaluation cheaper. A useful test is to compare your hand-made gradient with PyTorch's for the same tiny input.

**Math in plain words:** L = (w·x − y)² with w = 2, x = 3, y = 5. Prediction 6, error 1. dL/dw = 2 × 1 × 3 = 6.

**Check:** Forget `zero_grad()`. What happens? → *Gradients from earlier batches pile up and updates become wrong.*

> **Build this:** "Graph rewind". A small computation graph; forward values flow in blue, then gradients flow back in red, one node per click.

**Free sources:** [micrograd](https://github.com/karpathy/micrograd); [Karpathy, Zero to Hero](https://karpathy.ai/zero-to-hero.html); [3Blue1Brown neural networks](https://www.3blue1brown.com/?topic=neural-networks)

#### Deep dive

##### How it works
A **computational graph** has a node per operation. Each node needs only two abilities: compute its output, and, given how much the loss changes with its output, say how much it changes with each input.

The forward pass runs inputs to loss and stores intermediate values, because local slopes need them. For a multiply node z = a·b, the gradient sent to a is (incoming gradient) × b. For an add node, the gradient passes unchanged to both inputs. For a value used in two places, the two incoming gradients are summed.

The backward pass visits nodes in reverse order, so each node's incoming gradient is complete before it is used. Total cost is a small multiple of the forward pass, however many weights there are.

Training therefore holds parameters, their gradients, optimiser state and stored activations. That is why the batch size you can train is far smaller than the one you can run inference on.

##### Worked example
L = (w·x − y)² with w = 2, x = 3, y = 5.

Forward: p = w·x = 6; e = p − y = 1; L = e² = 1.

Backward: dL/de = 2e = 2; dL/dp = 2 × 1 = 2; dL/dw = 2 × x = 6; dL/dx = 2 × w = 4.

Step with η = 0.05: w = 2 − 0.3 = 1.7. New prediction 5.1, loss 0.01.

##### In code
```python
import torch
w = torch.tensor(2.0, requires_grad=True)
x, y = torch.tensor(3.0), torch.tensor(5.0)
loss = (w * x - y) ** 2
loss.backward()
print(w.grad)
loss = (w * x - y) ** 2
loss.backward()
print(w.grad)
w.grad = None
with torch.no_grad():
    w -= 0.05 * 6
print(((w * x - y) ** 2).item())
```
The first print is 6, the second 12: gradients **accumulate** until cleared.

##### When to use it
Autograd does this for you. Understanding it explains `zero_grad`, `no_grad`, `detach`, out-of-memory errors in training, and gradient accumulation (summing several small batches to imitate a large one).

##### Common mistakes
- Not clearing gradients between steps.
- Keeping `loss` tensors in a list for logging, which keeps whole graphs alive; store `loss.item()`.
- Evaluating without `torch.no_grad()`, wasting memory.

##### Check yourself
1. At an add node, what happens to the gradient? → *It passes to both inputs unchanged.*
2. Why store forward values? → *Backward slopes depend on them.*
3. Backward accumulates. What must you do each step? → *Zero the gradients.*

##### Read for this card
- [d2l-ai/d2l-en: backprop.md](https://github.com/d2l-ai/d2l-en/blob/HEAD/chapter_multilayer-perceptrons/backprop.md): forward and backward passes on a computational graph

---

### R-03 Entropy, cross-entropy and KL divergence
**Covers:** ai-research 01.11 Entropy & Information Theory; ai-research 01.12 KL Divergence

**Big idea:** These measure surprise, and they are the loss functions of modern AI.

The **surprise** of an event is −log p: rare means surprising. **Entropy** is average surprise, high when outcomes are evenly spread. **Cross-entropy** is the average surprise when reality follows p but you predicted with q. **KL divergence** is the extra surprise caused by using q instead of p: cross-entropy minus entropy. It is zero only when they match, and it is **not symmetric**, so KL(p‖q) ≠ KL(q‖p).

Where you will meet them: cross-entropy trains language models; KL keeps a fine-tuned policy close to the original in RLHF and matches student to teacher in distillation.

**Math in plain words:** fair coin entropy = 1 bit. Coin with 99% heads ≈ 0.08 bits: you are rarely surprised.

**Check:** Model puts probability 1 on the true class. Cross-entropy? → *0.*

> **Build this:** "Surprise sliders". Two bar charts p and q you can drag; entropy, cross-entropy and both KL directions update live.

**Free sources:** [d2l.ai](https://d2l.ai); [Mathematics for Machine Learning](https://mml-book.github.io/)

#### Deep dive

##### How it works
Start with surprise, −log p. It is 0 for a certain event and grows as events get rarer. Surprises of independent events add, which is why the logarithm is used.

- **Entropy** H(p) = −Σ p log p: average surprise when your model is exactly right. With base-2 logs it is the average number of bits needed.
- **Cross-entropy** H(p, q) = −Σ p log q: average surprise when you believe q but the world is p.
- **KL** = H(p, q) − H(p): the avoidable part.

Because H(p) does not depend on your model, minimising cross-entropy is the same as minimising KL to the data. With one-hot labels the sum keeps one term: −log q(correct). That is also the negative log-likelihood (card M-15).

Asymmetry matters in practice. KL(p‖q) punishes q heavily for giving near-zero probability where p has mass, so q spreads to cover everything. The reverse direction KL(q‖p) lets q ignore some of p and settle on one region.

##### Worked example
p = [0.5, 0.5], q = [0.9, 0.1] (natural log).

- H(p) = 0.693.
- H(p, q) = −0.5 ln 0.9 − 0.5 ln 0.1 = 1.204.
- KL(p‖q) = 0.511.
- KL(q‖p) = 0.9 ln 1.8 + 0.1 ln 0.2 = 0.368.

Two different numbers for the same pair.

##### In code
```python
import numpy as np
H = lambda p, q: -(p * np.log(q)).sum()
p, q = np.array([0.5, 0.5]), np.array([0.9, 0.1])
print(H(p, p), H(p, q), H(p, q) - H(p, p), H(q, p) - H(q, q))
for prob in (0.99, 0.5, 0.01):
    print(prob, round(float(-np.log(prob)), 2))
```
The loop shows how sharply a confident wrong answer costs: 4.61 against 0.01.

##### When to use it
Read "cross-entropy loss" as "surprise at the right answers". Read a KL term as "stay close to this other distribution", in distillation, preference tuning and drift measures (PSI is a symmetric relative).

##### Common mistakes
- Applying softmax and then passing the result to PyTorch's `cross_entropy`, which expects raw logits.
- Taking log of exactly 0.
- Calling KL a distance.

##### Check yourself
1. Entropy of a certain outcome? → *0.*
2. Why does minimising cross-entropy minimise KL? → *The data's entropy is a constant.*
3. Model gives the truth probability 0.01. Loss? → *About 4.6.*

##### Read for this card
- [d2l-ai/d2l-en: information-theory.md](https://github.com/d2l-ai/d2l-en/blob/HEAD/chapter_appendix-mathematics-for-deep-learning/information-theory.md): entropy, cross-entropy and their link to maximum likelihood

---

### R-04 Vectors, matrices, SVD and moving averages
**Covers:** ai-research 01.03 Vectors; ai-research 01.05 Matrices; ai-research 01.13 Singular Value Decomposition (SVD); ai-research 01.14 Moving Averages (EMA); ai-research 01.15 More Math Lessons

**Big idea:** Linear algebra is the data format; moving averages are how training stays smooth.

For vectors, matrices and SVD, read M-04 and M-07. The new tool here is the **exponential moving average**: m ← β·m + (1 − β)·x. Recent values count most and old ones fade. β = 0.9 remembers about the last 10 steps; 0.99 about 100. You see EMA inside the Adam optimizer, in smoothed loss curves, and in "EMA weights" that average a model over training for steadier results.

**Math in plain words:** start m = 0, β = 0.9, new values 10, 10: m = 1.0, then 1.9. It starts too low, which is why Adam applies a **bias correction**: divide by (1 − βᵗ). 1.9 / 0.19 = 10.

**Check:** Which β reacts faster to change, 0.9 or 0.99? → *0.9.*

> **Build this:** "Noise smoother". A jagged line with a β slider and a bias-correction toggle.

**Free sources:** [Mathematics for Machine Learning](https://mml-book.github.io/); [d2l.ai](https://d2l.ai)

#### Deep dive

##### How it works
Unrolling m ← β·m + (1 − β)·x shows the weights: the newest value gets (1 − β), the one before (1 − β)β, then (1 − β)β². They shrink geometrically. The effective memory is about 1/(1 − β) steps.

One flaw: starting at m = 0 makes early averages too small. After the first step with β = 0.9, m is only 10% of x. **Bias correction** divides by 1 − βᵗ, which fixes the start and fades to nothing later.

Adam runs two of these. One averages gradients (β₁ = 0.9), giving a smoothed direction. One averages squared gradients (β₂ = 0.999), giving each parameter's typical gradient size. The step is direction divided by the square root of size, so rarely updated or small-gradient parameters still move.

##### Worked example
β = 0.9, readings 10, 10, 10.

| step | raw m | corrected m / (1 − 0.9ᵗ) |
|---|---|---|
| 1 | 1.00 | 10.0 |
| 2 | 1.90 | 10.0 |
| 3 | 2.71 | 10.0 |

Without correction you would think the value was 2.71.

##### In code
```python
import numpy as np
rng = np.random.default_rng(0)
x = 10 + rng.normal(0, 3, 200)
for beta in (0.5, 0.9, 0.99):
    m = 0
    out = []
    for t, v in enumerate(x, 1):
        m = beta * m + (1 - beta) * v
        out.append(m / (1 - beta ** t))
    print(beta, round(float(np.std(out[100:])), 2), round(float(out[-1]), 2))
```
Larger β gives a smoother line, at the price of reacting more slowly to real changes.

##### When to use it
Smoothing noisy loss curves, keeping an averaged copy of weights for evaluation, and monitoring rates in production: an EMA of the alert rate is a simple, memory-free baseline.

##### Common mistakes
- Comparing two smoothed curves that used different β.
- Over-smoothing, which hides a sudden divergence.
- Forgetting bias correction on short series.

##### Check yourself
1. β = 0.99 remembers about how many steps? → *About 100.*
2. What does Adam's second average measure? → *Typical squared gradient size per parameter.*
3. Why bias correction? → *Starting from zero makes early averages too small.*

##### Read for this card
- [d2l-ai/d2l-en: adam.md](https://github.com/d2l-ai/d2l-en/blob/HEAD/chapter_optimization/adam.md): exponential moving averages, momentum and second moment, bias correction

---

### R-05 ⭐ The four operations behind everything
**Covers:** ai-research 02.01 Similarity With Dot Product; ai-research 02.02 Softmax Probabilities; ai-research 02.03 Tensor Broadcasting; ai-research 02.04 L1 vs L2 Norms

**Big idea:** Dot product, softmax, broadcasting and norms explain most lines of model code.

**Dot product:** similarity (M-06). **Softmax:** turns any scores into probabilities that sum to 1: pᵢ = e^{zᵢ} / Σ e^{zⱼ}. It exaggerates leaders. Adding the same number to all scores changes nothing, so code subtracts the maximum first to avoid overflow. **Broadcasting:** shapes are compared from the right; each pair must be equal or one of them must be 1, and the 1 is stretched without copying. **L1 penalty** pushes weights to exactly zero; **L2** shrinks them smoothly. You know both as lasso and ridge.

**In practice:** Open any attention function and you can now name every line: a matrix of dot products, a division, a mask, a softmax and another matrix multiplication, with broadcasting spreading the mask across the batch. Practise by predicting the output shape before running a line. When your prediction is wrong, you have found the exact thing to learn next.

**Math in plain words:** shape (4, 1) plus shape (3,) gives (4, 3). Useful, and a famous silent bug when you expected (4,).

**Check:** (32, 10) + (10,) works? (32, 10) + (32,)? → *Yes. No: 10 and 32 differ and neither is 1.*

> **Build this:** "Broadcast stretcher". Two editable shapes; blocks stretch visually or flash red with the reason.

**Free sources:** [Learn PyTorch](https://www.learnpytorch.io); [d2l.ai](https://d2l.ai)

#### Deep dive

##### How it works
**Softmax** in detail: exponentiate, then divide by the total. Differences between scores matter, not their values. A gap of 2.3 between two scores means one gets about ten times the probability of the other. Multiplying all scores by a large number pushes towards winner takes all.

**Numerical safety.** e^1000 overflows. Subtracting the largest score first changes nothing mathematically and keeps every exponent at or below 0. The same trick computes log-softmax directly, which is why libraries take logits.

**Broadcasting**, step by step: line the shapes up from the right; pad the shorter one with 1s on the left; each pair must match or contain a 1. (32, 1, 768) + (5, 768) gives (32, 5, 768).

**Norms as penalties.** L2's pull is proportional to the weight, so it fades near zero. L1's pull has constant size, so small weights are pushed all the way to zero.

##### Worked example
Scores [1000, 1001, 1002]. Naive exponentials overflow. Subtract 1002: [−2, −1, 0] → [0.135, 0.368, 1] → divide by 1.503 → [0.09, 0.24, 0.67].

One L1 step with lr 0.1, strength 1, weight 0.05: moves by 0.1, so it is clipped to 0. An L2 step on the same weight: 0.05 − 0.1 × 2 × 0.05 = 0.04.

##### In code
```python
import numpy as np
def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)
print(softmax(np.array([1000.0, 1001.0, 1002.0])).round(2))
a = np.ones((32, 1, 768))
b = np.ones((5, 768))
print((a + b).shape)
pred, target = np.zeros((4, 1)), np.zeros(4)
print((pred - target).shape)
```
The last line is a famous silent bug: it gives (4, 4), not (4,). A mean squared error computed on it is wrong and raises no error.

##### When to use it
Daily. Softmax in classifiers and attention, broadcasting in every vectorised line, L2 as weight decay.

##### Common mistakes
- Softmax along the wrong axis.
- Relying on broadcasting without checking shapes.
- Applying weight decay to normalisation and bias terms without thought; training recipes usually exclude them.

##### Check yourself
1. Add 5 to all scores: softmax changes? → *No.*
2. Shapes (3, 1) and (1, 4) broadcast to? → *(3, 4).*
3. Which penalty gives exact zeros? → *L1.*

##### Read for this card
Written from general knowledge.

---

### R-06 PyTorch: creating and combining tensors
**Covers:** ai-research 03.01 Creating Tensors; ai-research 03.02 Matrix Multiplication; ai-research 03.03 Transposing Tensors; ai-research 03.07 Special Tensors (eye, rand, arange, linspace)

**Big idea:** A tensor is a NumPy array that can live on a GPU and remember how it was made.

Create with `torch.tensor`, `zeros`, `rand`, `randn`, `arange(0, 10)` (step-based), `linspace(0, 1, 5)` (count-based) and `eye` (identity matrix). Every tensor has a **shape**, a **dtype** (float32, bfloat16...) and a **device** (cpu or cuda). Mismatched devices are the most common first error. Use `@` for matrix multiplication and `*` for element-wise. `x.T` swaps a matrix's two axes; `x.transpose(1, 2)` swaps chosen axes in bigger tensors, which attention code does constantly.

**In practice:** Coming from pandas and NumPy, most of this will feel familiar. The new habits are checking device and dtype. Get into the routine of printing x.shape, x.dtype and x.device together when something fails. Use a manual seed while learning so that runs repeat, and keep tensors small enough to print and verify by hand before moving to real data.

**Math in plain words:** (2, 3) @ (3, 4) → (2, 4).

**Check:** `arange(0,1,0.25)` versus `linspace(0,1,5)`? → *The first stops before 1 (4 values); the second includes 1 (5 values).*

> **Build this:** "Tensor sandbox". Type a creation call; see the grid, shape, dtype and memory in bytes.

**Free sources:** [Learn PyTorch: fundamentals](https://www.learnpytorch.io); [d2l.ai](https://d2l.ai)

#### Deep dive

##### How it works
A tensor holds a block of numbers plus instructions on how to read it: shape, **strides** (how far to jump in memory along each axis), dtype and device. Many operations only change the instructions, which is why they are instant and share memory with the original.

Dtypes trade range and accuracy for memory. float32 uses 4 bytes. float16 uses 2 but has a narrow range, so small gradients can become 0 and large values infinity. **bfloat16** keeps float32's range with less precision, so it is the usual training choice on recent GPUs. Integers (int64) are for indices and labels.

Operations on two tensors need the same device, and data moves between CPU and GPU through a comparatively slow link. Create tensors directly on the device when you can.

Methods ending in `_` (such as `add_`) change a tensor in place.

##### Worked example
A batch of 64 images, 3 × 224 × 224, float32: 64 × 150,528 × 4 bytes ≈ 38.5 MB. As uint8 before conversion: 9.6 MB. So move uint8 to the GPU and convert there.

A 7-billion-parameter model: float32 = 28 GB; bfloat16 = 14 GB.

##### In code
```python
import torch
a = torch.arange(6).reshape(2, 3)
b = a.T
b[0, 1] = 99
print(a)
print(a.shape, a.dtype, a.device, a.stride(), b.stride())
x = torch.tensor([1e-8, 70000.0])
print(x.half(), x.bfloat16())
dev = "cuda" if torch.cuda.is_available() else "cpu"
print((torch.randn(3, 3, device=dev) @ torch.eye(3, device=dev)).device)
```
Changing `b` changed `a`: they share memory. The half-precision print shows 0 and infinity where bfloat16 keeps both values approximately.

##### When to use it
Every PyTorch script starts here. Write the device once and use it everywhere, so the same code runs on your laptop and your GPU.

##### Common mistakes
- Changing a view and being surprised the original changed; use `.clone()`.
- Mixing float32 inputs with bfloat16 weights without autocast.
- Calling `.item()` or `.cpu()` inside a tight loop, which forces the GPU to wait.

##### Check yourself
1. Why bfloat16 over float16 for training? → *Much wider range.*
2. Does transpose copy data? → *No, it changes strides.*
3. Index tensors need which dtype? → *Integer (usually int64).*

##### Read for this card
Written from general knowledge.

---

### R-07 PyTorch: reshaping, slicing, joining
**Covers:** ai-research 03.04 flatten, reshape, view, squeeze, unsqueeze; ai-research 03.05 Indexing and Slicing; ai-research 03.06 cat, stack; ai-research 03.08 A complete tensor workflow; ai-research 03.09 7 PyTorch Tasks (Advanced)

**Big idea:** Most debugging in deep learning is getting shapes right.

`reshape` and `view` re-arrange the same numbers into a new shape; `view` never copies and fails if memory is not contiguous. `squeeze` removes size-1 axes; `unsqueeze` adds one. `flatten` collapses axes. Slicing works like NumPy: `x[:, -1, :]` is "last token of every sequence". `cat` joins along an existing axis; `stack` creates a new one. A **training workflow** is always: load batch → forward → loss → backward → optimizer step → zero gradients → log.

**Practice tasks:** (1) split a (2, 8, 64) tensor into 4 heads; (2) build a causal mask with `torch.triu`; (3) pick each row's target probability with `gather`; (4) write softmax by hand; (5) rewrite a loop with broadcasting.

**Check:** `cat` versus `stack` of two (3,) tensors? → *(6,) versus (2, 3).*

> **Build this:** "Shape puzzle game". Given a start and target shape, pick operations in order; instant feedback and streak counter.

**Free sources:** [Learn PyTorch](https://www.learnpytorch.io); [PyTorch tutorials](https://docs.pytorch.org/tutorials/)

#### Deep dive

##### How it works
Memory is one long row of numbers. A shape says how to fold it. `reshape` folds differently without reordering. `transpose` and `permute` change the reading order. Confusing the two is the classic bug.

Indexing keeps or drops axes: `x[:, -1, :]` drops the time axis, `x[:, -1:, :]` keeps it with size 1. `gather` picks one entry per row using an index tensor. `masked_fill` writes a value wherever a mask is true.

The standard loop, once more, with its reasons: `model.train()` switches dropout on; `optimizer.zero_grad()` clears old gradients; forward; loss; `backward()`; optionally clip gradients; `optimizer.step()`; scheduler step. For evaluation use `model.eval()` and `torch.no_grad()`: the first changes layer behaviour, the second stops graph building.

##### Worked example
Tensor of shape (2, 8, 64), split into 4 heads.

1. `view(2, 8, 4, 16)`: each token's 64 numbers become 4 groups of 16.
2. `transpose(1, 2)`: (2, 4, 8, 16), one sequence per head.
3. To merge: `transpose(1, 2)` back, then `reshape(2, 8, 64)`.

Skipping the transposes and calling `view(2, 4, 8, 16)` directly gives the same shape with mixed-up tokens.

##### In code
```python
import torch
x = torch.arange(2*8*64).reshape(2, 8, 64)
good = x.view(2, 8, 4, 16).transpose(1, 2)
bad = x.view(2, 4, 8, 16)
print(good.shape == bad.shape, torch.equal(good, bad))
probs = torch.tensor([[0.1, 0.9], [0.7, 0.3]])
target = torch.tensor([1, 0])
print(probs.gather(1, target[:, None]).squeeze(1))
mask = torch.triu(torch.ones(3, 3), diagonal=1).bool()
print(torch.zeros(3, 3).masked_fill(mask, float("-inf")).softmax(-1))
print(torch.cat([x, x], 0).shape, torch.stack([x, x], 0).shape)
```
The first line prints True False: same shape, different content.

##### When to use it
Whenever you prepare batches, split heads or pick the last token. Learn `einops` later if axis juggling becomes hard to read.

##### Common mistakes
- `squeeze()` with no argument, which removes the batch axis when batch size is 1.
- Forgetting `model.eval()`, giving noisy evaluation.
- Padding sequences but not masking the padding.

##### Check yourself
1. `cat` versus `stack`? → *cat extends an existing axis; stack adds a new one.*
2. Shape of x[:, -1, :] for (4, 10, 32)? → *(4, 32).*
3. What does `no_grad` save? → *The memory and time of building the graph.*

##### Read for this card
Written from general knowledge.

---

### R-08 TensorFlow 1: basics and convolutional networks
**Covers:** ai-research 04.01 Simple Linear Model; ai-research 04.02 Convolutional Neural Network; ai-research 04.03 Pretty Tensor; ai-research 04.04 Layers API; ai-research 04.05 Keras API; ai-research 04.06 Save & Restore; ai-research 04.07 Ensemble Learning; ai-research 04.08 CIFAR-10

**Big idea:** Learn the ideas here, but write your new code in PyTorch.

The lesson titles closely match an older tutorial series (Hvass Labs); parts of it (Pretty Tensor, old session-style code, the Estimator API) are retired. The concepts remain good. A **linear model** is one affine layer plus softmax. A **convolutional network** slides small filters over an image, so the same detector is reused everywhere; early filters find edges, later ones find shapes. **Keras** is today's high-level TensorFlow API. **Saving** a checkpoint lets you resume or deploy. **Ensembles** average several models, the same idea as bagging.

**Math in plain words:** a 3×3 filter has 9 weights no matter how big the image is. That sharing is why CNNs are efficient.

**Check:** Why fewer parameters than a fully connected layer? → *Filters are small and reused at every position.*

> **Build this:** "Filter slider". A 3×3 filter moves over a tiny image, showing each multiplication and the output map.

**Free sources:** [TensorFlow tutorials](https://www.tensorflow.org/tutorials); [d2l.ai](https://d2l.ai); [Hvass Labs tutorials (older code)](https://github.com/Hvass-Labs/TensorFlow-Tutorials)

#### Deep dive

##### How it works
A **convolution** slides a small filter, say 3×3, over the image. At each position it takes a dot product, producing a **feature map** that shows where the pattern occurs. A layer has many filters. Two ideas make it efficient: **local connections** and **weight sharing**, so a detector learned in one corner works everywhere.

**Pooling** or strided convolution shrinks the maps, so later filters see a wider area (the **receptive field**). A final dense layer turns features into class scores.

Output size = (input − kernel + 2 × padding) ÷ stride + 1.

TensorFlow 1 made you build a graph first and run it in a session. TensorFlow 2 runs line by line by default, like NumPy and PyTorch, with Keras as the standard way to define models.

##### Worked example
A 28×28 grey image, 16 filters of 5×5, no padding, stride 1.

- Output side: (28 − 5) + 1 = 24, so 24×24×16.
- Parameters: (5 × 5 × 1 + 1) × 16 = 416.
- A dense layer from 784 inputs to the same 9,216 outputs would need about 7.2 million.

Then 2×2 pooling gives 12×12×16.

##### In code
```python
import torch.nn as nn, torch
net = nn.Sequential(
    nn.Conv2d(1, 16, 5), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 5), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(32 * 4 * 4, 10))
x = torch.randn(8, 1, 28, 28)
for layer in net:
    x = layer(x)
    print(type(layer).__name__, tuple(x.shape))
print(sum(p.numel() for p in net.parameters()))
```
This is the PyTorch version of the classic digit classifier. Following the printed shapes is the whole lesson.

##### When to use it
Convolutions remain strong for images when data or compute is limited. Vision transformers lead at large scale. For your tabular work, gradient boosting usually still wins.

##### Common mistakes
- Following old TensorFlow 1 code line by line; much of it no longer runs.
- Getting the flatten size wrong before the dense layer.
- Forgetting to scale pixel values.

##### Check yourself
1. Why share weights? → *One detector works at every position with far fewer parameters.*
2. 32 input, 3×3 kernel, padding 1, stride 1: output? → *32.*
3. What do early filters usually find? → *Edges and simple textures.*

##### Read for this card
Written from general knowledge.

---

### R-09 TensorFlow 2: transfer learning
**Covers:** ai-research 04.09 Inception Model; ai-research 04.10 Transfer Learning; ai-research 04.11 Video Data; ai-research 04.12 Fine-Tuning

**Big idea:** Reuse a model trained on a big dataset and adapt it to your small one.

**Inception** looks at the image with several filter sizes in parallel. In **transfer learning** you freeze the pretrained body, keep its outputs as features and train only a new small head. In **fine-tuning** you also unfreeze some upper layers and train with a small learning rate. Video can be handled simply by treating frames as images, then averaging or modelling the sequence. This exact logic, freeze most and adapt a little, returns in LoRA (R-20).

**Check:** 500 labelled images. Train from scratch or transfer? → *Transfer. Far too little data for scratch.*

> **Build this:** "Freeze-o-meter". A layer stack with lock toggles; shows trainable parameter count and the overfitting risk.

**Free sources:** [TensorFlow transfer learning](https://www.tensorflow.org/tutorials); [fast.ai course](https://course.fast.ai/)

#### Deep dive

##### How it works
Early layers learn general things (edges, textures), later layers task-specific ones. A new task can reuse the general part.

The recipe: take a pretrained model; replace the output layer with one for your classes; train the new head with a normal learning rate and the reused layers with a small one, or keep them frozen. A large learning rate on pretrained weights destroys what you came for.

Two levels: **feature extraction** (frozen body, train the head only; fast, little data needed, you can even cache the features once) and **fine-tuning** (update some or all layers; better with more data or a different domain).

The same choice returns with LLMs: use as is, train a small addition (LoRA), or update everything.

##### Worked example
A backbone with 25 million parameters and a new head from 2,048 features to 3 classes.

- Head only: 2,048 × 3 + 3 = 6,147 trainable numbers.
- With 500 images, 6 thousand parameters are learnable; 25 million would mostly memorise.
- Frozen features computed once make each later epoch take seconds.

##### In code
```python
import torch, torch.nn as nn
body = nn.Sequential(nn.Linear(100, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
head = nn.Linear(32, 3)
for p in body.parameters():
    p.requires_grad = False
opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
x, y = torch.randn(64, 100), torch.randint(0, 3, (64,))
before = body[0].weight.clone()
for _ in range(50):
    loss = nn.functional.cross_entropy(head(body(x)), y)
    opt.zero_grad(); loss.backward(); opt.step()
print(round(loss.item(), 2), torch.equal(before, body[0].weight))
```
The body stays exactly the same (True) while the loss falls. A real project would load pretrained weights into `body`.

##### When to use it
Almost always for images and text with limited labels. Start frozen; unfreeze only if the validation score asks for it.

##### Common mistakes
- Preprocessing differently from how the backbone was trained.
- Leaving normalisation or dropout layers in training mode inside a frozen body.
- Evaluating on images that the pretraining or your augmentation already saw.

##### Check yourself
1. Smaller learning rate for which part? → *The pretrained layers.*
2. When is head-only training best? → *Little data, task close to the original.*
3. LLM equivalent of adapting a little? → *LoRA.*

##### Read for this card
- [d2l-ai/d2l-en: fine-tuning.md](https://github.com/d2l-ai/d2l-en/blob/HEAD/chapter_computer-vision/fine-tuning.md): why transfer learning helps with small datasets and the steps of fine-tuning

---

### R-10 TensorFlow 3: looking inside and fooling models
**Covers:** ai-research 04.13 Adversarial Examples; ai-research 04.14 Adversarial Noise for MNIST; ai-research 04.15 Visual Analysis; ai-research 04.16 Visual Analysis for MNIST; ai-research 04.17 Deep Dream; ai-research 04.18 Style Transfer

**Big idea:** You can use gradients on the **input**, not just the weights.

Keep weights fixed and change pixels. Push them to **increase the loss** and you get an **adversarial example**: an image that looks unchanged to you but is misclassified. Push them to excite a chosen neuron and you **visualise** what it detects; amplify that and you get **Deep Dream**. **Style transfer** optimises a picture to keep one image's content features and another's texture statistics. The safety lesson applies to LLMs too: models can be steered by inputs crafted against them.

**Math in plain words:** normal training: w ← w − η·∂L/∂w. Attack: x ← x + ε·sign(∂L/∂x).

**Check:** What is being updated in an adversarial attack? → *The input, not the model.*

> **Build this:** "Fool the classifier". A digit, an ε slider; watch prediction confidence flip while the image barely changes.

**Free sources:** [TensorFlow: adversarial example](https://www.tensorflow.org/tutorials); [Hvass Labs tutorials](https://github.com/Hvass-Labs/TensorFlow-Tutorials)

#### Deep dive

##### How it works
Training asks: how should the **weights** change to lower the loss? Change the question and keep the same machinery.

- **Adversarial example:** how should the **input** change to raise the loss? One step of size ε in the direction of the sign of the input gradient is the Fast Gradient Sign Method.
- **Feature visualisation:** which input makes this unit most active? Start from noise and climb.
- **Style transfer:** which image matches the content features of one picture and the feature correlations (**Gram matrix**) of another?

Why are tiny changes enough? In high dimensions, many small nudges that each push the same way add up to a large change in the output.

Defences include **adversarial training** (include attacked examples in training), input checks and limiting what a model's output can do. None is complete.

##### Worked example
A linear score w·x with 10,000 inputs, each |w| = 0.1. Change every input by 0.007 in the direction of its weight's sign. The score moves by 10,000 × 0.1 × 0.007 = 7: easily enough to flip a decision, with a change no eye would notice.

##### In code
```python
import torch
torch.manual_seed(0)
w = torch.randn(10_000) * 0.1
x = torch.randn(10_000)
x -= w * (w @ x + 2) / (w @ w)
x.requires_grad_(True)
score = w @ x
score.backward()
adv = x + 0.007 * x.grad.sign()
print(round(score.item(), 2), round((w @ adv).item(), 2), round((adv - x).abs().max().item(), 3))
```
The score starts at −2 and ends clearly positive, while no input moved by more than 0.007.

##### When to use it
Use it to test robustness of a model you own, and as a reminder that any model facing an adversary (fraud, spam, content moderation) will be probed.

##### Common mistakes
- Assuming high test accuracy implies robustness.
- Testing robustness only against random noise, which is far weaker than a targeted change.
- Believing a visualisation is a full explanation of a neuron.

##### Check yourself
1. What is held fixed when making an adversarial image? → *The weights.*
2. Why do small changes add up? → *There are very many input dimensions.*
3. One defence? → *Adversarial training.*

##### Read for this card
Written from general knowledge.

---

### R-11 TensorFlow 4: hardware, data pipelines, search and sequences
**Covers:** ai-research 04.19 TensorFlow GPU vs CPU; ai-research 04.20 Reinforcement Learning; ai-research 04.21 Estimator API; ai-research 04.22 TFRecords & Dataset API; ai-research 04.23 Hyper-Parameter Optimization; ai-research 04.24 Natural Language Processing; ai-research 04.25 Machine Translation; ai-research 04.26 Image Captioning; ai-research 04.27 Time-Series Prediction

**Big idea:** The supporting skills matter as much as the model.

GPUs win on large parallel arithmetic, not on small or branchy work. A slow **data pipeline** leaves an expensive GPU idle, so load and prefetch in parallel. **Hyperparameter optimisation** is better with random or Bayesian search than a grid, and always against a validation set, never the test set. The sequence lessons show the history that led to transformers: **recurrent networks** read one step at a time; **encoder-decoder** models translate or caption by encoding the input then generating output; adding **attention** to them was the breakthrough. For **time series**, split by time to avoid leakage. Reinforcement learning is in R-15.

**Check:** GPU usage sits at 20% during training. First suspect? → *The data loader.*

> **Build this:** "Pipeline race". Loader and GPU as two workers; toggle parallel loading and prefetch to remove idle gaps.

**Free sources:** [TensorFlow tutorials](https://www.tensorflow.org/tutorials); [d2l.ai](https://d2l.ai)

#### Deep dive

##### How it works
**Hardware.** A GPU does thousands of similar operations at once. It waits if data arrives slowly, so watch utilisation. Load with several workers, prefetch, and do cheap transforms on the device.

**Tuning as experiments.** Sort settings into three groups: the one you are **studying**, **nuisance** settings that must be re-optimised for a fair comparison (often the learning rate), and **fixed** ones. Change the model or method in steps, keep a log, and adopt a change only if the gain is larger than run-to-run noise.

**Search.** Random search beats grid search when only a few settings matter, because it tries more distinct values of each. Bayesian search uses earlier results to choose the next trial.

**Sequences.** A recurrent network passes a hidden state along, so it is slow to parallelise and forgets long ago. Attention removed both limits.

##### Worked example
9 trials over two settings where only the learning rate matters. A 3×3 grid tests **3** distinct learning rates. Random search tests **9**. Same budget, three times the coverage of what counts.

Data bottleneck: the GPU step takes 40 ms, loading a batch takes 100 ms in one process. The GPU idles 60% of the time. Four workers bring loading to about 25 ms, and the GPU becomes the limit.

##### In code
```python
import numpy as np
rng = np.random.default_rng(0)
score = lambda lr, other: -(np.log10(lr) + 2.7) ** 2
grid = [score(lr, o) for lr in (1e-4, 1e-3, 1e-2) for o in (0, 1, 2)]
def random_search():
    return max(score(10 ** rng.uniform(-4, -2), rng.uniform()) for _ in range(9))
print(round(max(grid), 3), round(float(np.median([random_search() for _ in range(1000)])), 3))
```
Random search typically lands far closer to the best value (0).

##### When to use it
Before large sweeps: first make sure the pipeline overfits a tiny batch and utilisation is high. Search learning rates on a log scale.

##### Common mistakes
- Tuning on the test set.
- Comparing a tuned new method with an untuned baseline.
- Reporting the best of many seeds as typical.

##### Check yourself
1. Why does random search help? → *It tries more distinct values of the settings that matter.*
2. GPU at 30% utilisation: first suspect? → *The data pipeline.*
3. What must be re-tuned for a fair comparison? → *Nuisance settings such as learning rate.*

##### Read for this card
- [google-research/tuning_playbook: README.md](https://github.com/google-research/tuning_playbook/blob/HEAD/README.md): scope of the tuning process (batch size, experiments, training length, input pipeline)

---

### R-12 Build a neural network from scratch
**Covers:** ai-research 05.01 Single Neuron From Scratch; ai-research 05.02 Building a Layer; ai-research 05.03 Implementing a Network; ai-research 05.07 Neural Network From Scratch

**Big idea:** A neuron is logistic regression; a network is many of them stacked with non-linearities.

**Neuron:** weighted sum plus bias, then an **activation** (ReLU keeps positives, zeroes negatives). With a sigmoid it is exactly logistic regression. **Layer:** many neurons at once, which is one matrix multiplication. **Network:** layers in sequence, ending in a loss. Write it once in NumPy with your own backward pass, then check against PyTorch. To debug any network, first try to **overfit one small batch**. If it cannot reach near-zero loss, you have a bug.

**Math in plain words:** inputs [1, 2], weights [0.5, −1], bias 2. Sum = 0.5 − 2 + 2 = 0.5. ReLU gives 0.5.

**Check:** Remove all activations from a 10-layer network. What can it model? → *Only straight-line (affine) relationships.*

> **Build this:** "Network playground". Draw 2D points of two colours, add layers and neurons, watch the decision boundary bend during training.

**Free sources:** [micrograd](https://github.com/karpathy/micrograd); [3Blue1Brown neural networks](https://www.3blue1brown.com/?topic=neural-networks); [d2l.ai](https://d2l.ai)

#### Deep dive

##### How it works
A two-layer network: h = ReLU(XW₁ + b₁), then scores = hW₂ + b₂, then softmax and cross-entropy. The backward pass in four lines of logic:

1. Gradient at the scores = probabilities − one-hot targets, divided by the batch size.
2. For W₂: hᵀ × that gradient.
3. Pass back to h (multiply by W₂ᵀ) and zero it where ReLU was off.
4. For W₁: Xᵀ × that.

Shapes are your proof: each gradient must have the same shape as its weight.

Without the non-linearity, two layers collapse into one, so XOR could not be learned. Weights must start **random**: identical starting weights would give every neuron the same gradient for ever.

##### Worked example
Input 2, hidden 16, output 2: parameters = 2×16 + 16 + 16×2 + 2 = 82. XOR has four points; a linear model gets at most 3 of 4 right. This network gets 4.

##### In code
```python
import numpy as np
rng = np.random.default_rng(0)
X = np.array([[0,0],[0,1],[1,0],[1,1]], float); y = np.array([0,1,1,0])
W1, b1 = rng.normal(0, 1, (2, 16)), np.zeros(16)
W2, b2 = rng.normal(0, 1, (16, 2)), np.zeros(2)
for step in range(2000):
    h = np.maximum(0, X @ W1 + b1)
    z = h @ W2 + b2
    p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    g = p.copy(); g[np.arange(4), y] -= 1; g /= 4
    gh = (g @ W2.T) * (h > 0)
    W2 -= 0.1 * h.T @ g; b2 -= 0.1 * g.sum(0)
    W1 -= 0.1 * X.T @ gh; b1 -= 0.1 * gh.sum(0)
print(p.argmax(1), round(float(-np.log(p[np.arange(4), y]).mean()), 4))
```
It prints [0 1 1 0] and a tiny loss.

##### When to use it
Do it once. It makes error messages and training curves readable for good. Then use PyTorch.

##### Common mistakes
- Initialising all weights to zero.
- Updating W₂ before computing the gradient that needs its old value (note the order above).
- Skipping the overfit-one-batch test.

##### Check yourself
1. Why a non-linearity? → *Otherwise the layers collapse into one linear map.*
2. Gradient shape for a 2×16 weight? → *2×16.*
3. Loss will not fall on 8 examples. Meaning? → *Very likely a bug.*

##### Read for this card
- [d2l-ai/d2l-en: backprop.md](https://github.com/d2l-ai/d2l-en/blob/HEAD/chapter_multilayer-perceptrons/backprop.md): gradients through a one-hidden-layer network

---

### R-13 Training stability: RMSNorm, learning-rate schedules, Adam
**Covers:** ai-research 05.04 RMSNorm; ai-research 05.05 Learning Rate, Decay; ai-research 05.06 Adam Optimizer

**Big idea:** Keep numbers in a healthy range and take well-sized steps.

**RMSNorm** divides each token's vector by its typical size (root mean square), then applies a learned scale. It is a cheaper relative of LayerNorm used in many LLMs. **Learning rate** is the most sensitive setting: start small and **warm up**, then **decay**, often along a cosine curve. **Adam** keeps a moving average of gradients (momentum, direction) and of squared gradients (size), so each weight gets its own step size. **AdamW** applies weight decay separately and is the usual default.

**Math in plain words:** RMSNorm of [3, 4]: RMS = √((9+16)/2) ≈ 3.54, result [0.85, 1.13].

**Check:** Loss jumps to NaN early in training. First thing to try? → *Lower the learning rate (and check for bad data; clip gradients).*

> **Build this:** "Optimizer race". SGD, momentum and Adam dots descend the same narrow valley; learning-rate schedule editor on the side.

**Free sources:** [RMSNorm paper](https://arxiv.org/abs/1910.07467); [Adam paper](https://arxiv.org/abs/1412.6980); [d2l.ai](https://d2l.ai)

#### Deep dive

##### How it works
**Why normalise.** As weights change, the size of values flowing between layers drifts. Normalisation resets it, so each layer learns on a stable scale. RMSNorm is x ÷ √(mean of x²) × a learned gain. Unlike batch norm it works on one token at a time, so it does not depend on the batch.

**Learning-rate schedule.** Early on, gradients and Adam's statistics are unreliable, so warm up over some hundreds of steps. Later, smaller steps let the model settle. Cosine decay is a common shape.

**Gradient clipping** caps the total gradient length, so one odd batch cannot throw the weights far away.

**Mixed precision** runs most operations in 16-bit for speed and memory while keeping sensitive sums in 32-bit.

Adam is robust but not guaranteed to converge; keep watching the curves.

##### Worked example
x = [3, 4, 0, 0]. Mean of squares = 25/4 = 6.25, root = 2.5. Normalised = [1.2, 1.6, 0, 0]. Scale x by 100 and the result is identical.

Schedule: peak 3×10⁻⁴, warm-up 100 of 1,000 steps. Step 50: 1.5×10⁻⁴. Step 100: 3×10⁻⁴. Step 550 (halfway through decay): 1.5×10⁻⁴. Step 1,000: about 0.

##### In code
```python
import math, torch
def rmsnorm(x, eps=1e-6):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps)
x = torch.tensor([3.0, 4.0, 0.0, 0.0])
print(rmsnorm(x), rmsnorm(100 * x))
def lr(step, peak=3e-4, warm=100, total=1000):
    if step < warm:
        return peak * step / warm
    return 0.5 * peak * (1 + math.cos(math.pi * (step - warm) / (total - warm)))
print([f"{lr(s):.1e}" for s in (0, 50, 100, 550, 1000)])
```

##### When to use it
These are the default safety rails of any training run. When loss spikes or turns NaN: lower the peak learning rate, lengthen warm-up, clip gradients, check the data, and check the precision settings.

##### Common mistakes
- Forgetting to step the scheduler, or stepping it per epoch when it expects per step.
- Using Adam with L2 added to the loss and assuming it equals AdamW.
- Changing batch size without revisiting the learning rate.

##### Check yourself
1. Does RMSNorm depend on other examples in the batch? → *No.*
2. Purpose of warm-up? → *Avoid large steps while estimates are unreliable.*
3. First three moves for NaN loss? → *Lower learning rate, clip gradients, check data and precision.*

##### Read for this card
- [d2l-ai/d2l-en: adam.md](https://github.com/d2l-ai/d2l-en/blob/HEAD/chapter_optimization/adam.md): Adam algorithm and its known weaknesses
- [google-research/tuning_playbook: README.md](https://github.com/google-research/tuning_playbook/blob/HEAD/README.md): batch size, training length and checkpoints

---

### R-14 Attention and GPT from scratch
**Covers:** ai-research 06.01 Attention Mechanism Explained; ai-research 06.02 Self Attention from Scratch; ai-research 06.03 GPT From Scratch

**Big idea:** A GPT is a few hundred lines of code, and writing it removes the mystery.

Read E-09 to E-11 first. Self-attention from scratch is: three linear layers for Q, K, V; scores = Q @ Kᵀ / √d; fill future positions with −∞; softmax; multiply by V. A GPT is: token embedding + position information → N blocks → final norm → linear head. Train it on a small text file with characters as tokens. A model of about 10 million parameters trains comfortably on your 3070 Ti and produces text that imitates the style, not the meaning. Then swap characters for a **byte-pair encoding** (BPE) tokenizer, which merges frequent character pairs into single tokens.

**Check:** Why fill masked scores with −∞ and not 0? → *Softmax of −∞ is 0; a score of 0 would still get weight.*

> **Build this:** "Watch it learn". Generated samples at iteration 0, 500, 2000, 5000 side by side with the loss curve.

**Free sources:** [nanoGPT](https://github.com/karpathy/nanoGPT); [minbpe](https://github.com/karpathy/minbpe); [Karpathy, Zero to Hero](https://karpathy.ai/zero-to-hero.html)

#### Deep dive

##### How it works
Build in this order and test each piece:

1. **Data:** turn text into integer IDs; a batch is random windows of length T, with targets shifted by one.
2. **One attention head**, then several in one tensor.
3. **Block:** attention and MLP with norms and residuals.
4. **Model:** embeddings, N blocks, final norm, linear head.
5. **Loop:** AdamW, watch train and validation loss.
6. **Generate:** take the last position's logits, sample, append, repeat.

The nanoGPT starter configuration is a useful target: context 256 characters, 6 layers, 6 heads, width 384. Its README reports about 3 minutes on a high-end data-centre GPU for a validation loss near 1.47. Expect longer on your card.

##### Worked example
Sanity numbers for 65 distinct characters.

- Untrained loss should be about ln 65 = 4.17. Much higher means a bug or bad initialisation.
- Near 2.5: the model has learned letter frequencies and pairs.
- Near 1.5: words and line structure appear.
- Training loss far below validation loss: it is memorising.

Parameters for 6 layers of width 384: each block is about 12 × 384² ≈ 1.8 million, so about 10.7 million.

##### In code
```python
import torch
text = "to be or not to be, that is the question. " * 200
chars = sorted(set(text))
data = torch.tensor([chars.index(c) for c in text])
def batch(T=16, B=4):
    i = torch.randint(len(data) - T - 1, (B,))
    x = torch.stack([data[j:j+T] for j in i])
    y = torch.stack([data[j+1:j+T+1] for j in i])
    return x, y
x, y = batch()
print(x.shape, torch.equal(x[:, 1:], y[:, :-1]), len(chars))
```
Getting this shift right is step one. The check prints True.

##### When to use it
This is the best single exercise for understanding LLMs. Afterwards, model code in libraries reads like something you wrote.

##### Common mistakes
- No causal mask: loss drops suspiciously fast and generation is nonsense.
- Never testing on one batch first.
- Sampling in training mode with dropout still on.

##### Check yourself
1. Expected starting loss with 100 tokens? → *About 4.6.*
2. Targets are the inputs shifted by? → *One position.*
3. Very low loss but gibberish output: suspect? → *Missing causal mask.*

##### Read for this card
- [karpathy/nanoGPT: README.md](https://github.com/karpathy/nanoGPT/blob/HEAD/README.md): training a character-level GPT and its configuration
- [rasbt/LLMs-from-scratch: README.md](https://github.com/rasbt/LLMs-from-scratch/blob/HEAD/ch04/03_kv-cache/README.md): generation with a cache

---

### R-15 Reinforcement learning basics and policy gradients
**Covers:** ai-research 07.01 Agents & Environments; ai-research 07.02 Policy Gradients (REINFORCE)

**Big idea:** No labelled answers; the agent tries things and reinforces what earned reward.

An **agent** sees a **state**, takes an **action** in an **environment**, gets a **reward** and a new state. Its strategy is the **policy**. The aim is the largest total (**discounted**) reward. **REINFORCE:** play an episode, then raise the probability of actions that led to high return. It is noisy, so subtract a **baseline** (expected return) and learn from the **advantage**: how much better than usual.

**Math in plain words:** discount γ = 0.9, rewards 0, 0, 10. Value at the start = 0.81 × 10 = 8.1.

**Check:** Why subtract a baseline? → *It reduces noise without changing the average direction of learning.*

> **Build this:** "Grid world". An agent explores a maze; arrows showing policy probabilities sharpen over episodes.

**Free sources:** [Hugging Face deep RL course](https://huggingface.co/learn/deep-rl-course); [OpenAI Spinning Up](https://spinningup.openai.com)

#### Deep dive

##### How it works
The setup is a loop: state, action, reward, next state. Two features make it unlike supervised learning. The reward says **how good** an action was, not what the right one was. And the agent's own choices decide which data it sees.

The **return** adds future rewards with a discount γ between 0 and 1, so sooner counts more.

A **value function** estimates the expected return from a state. The **policy gradient** idea: push up the probability of actions in proportion to (return − baseline). Above average gets more likely, below average less.

**Exploration versus exploitation:** always picking the best-known action means never finding a better one.

For LLMs: state = the text so far, action = next token, reward = a score for the finished answer.

##### Worked example
Rewards over three steps: 0, 0, 10, with γ = 0.9. Return at step 1 = 0 + 0.9×0 + 0.81×10 = 8.1; step 2 = 9; step 3 = 10.

Two actions with average returns 8 (A) and 2 (B). With a baseline of 5, A's advantage is +3 (reinforce) and B's −3 (discourage). Without a baseline both are positive and both get pushed up, which learns far more noisily.

##### In code
```python
import numpy as np
rng = np.random.default_rng(0)
true_reward = np.array([0.2, 0.5, 0.8])
logits, baseline = np.zeros(3), 0.0
for step in range(3000):
    p = np.exp(logits) / np.exp(logits).sum()
    a = rng.choice(3, p=p)
    r = float(rng.random() < true_reward[a])
    grad = -p
    grad[a] += 1
    logits += 0.1 * (r - baseline) * grad
    baseline += 0.01 * (r - baseline)
print(p.round(2))
```
This is REINFORCE on a three-armed bandit. The probability ends up mostly on the third arm, which pays best.

##### When to use it
RL suits sequential decisions with a measurable outcome and a safe place to experiment. For most business problems with historical labels, supervised learning is simpler and safer.

##### Common mistakes
- A reward that can be gamed: the agent will find the gap.
- Testing a policy on logged data as if actions had no effect on what was observed.
- Skipping the baseline and blaming the algorithm for noise.

##### Check yourself
1. What is the advantage? → *Return minus the expected return.*
2. Why discount? → *Sooner rewards count more and the sum stays finite.*
3. Why explore? → *Otherwise better actions are never tried.*

##### Read for this card
Written from general knowledge.

---

### R-16 DQN, PPO, GRPO and GSPO
**Covers:** ai-research 07.03 Deep Q-Learning (DQN); ai-research 07.04 PPO, LLM Reasoning, Importance Ratio, Advantage; ai-research 07.05 Qwen 3 GSPO & DeepSeek GRPO — LLM Reasoning

**Big idea:** Modern LLM reasoning is trained with careful policy updates that avoid changing too much at once.

**DQN** learns the value of each action (Q), then picks the best. It uses a **replay buffer** and a slow-moving target network for stability. **PPO** updates the policy directly but **clips** the **importance ratio** (new probability ÷ old probability) so one batch cannot yank the model too far. **GRPO** drops PPO's separate value model: sample a group of answers to one question and score each against the group's average. **GSPO** computes the ratio for a whole sequence instead of token by token.

**Math in plain words:** group rewards [1, 0, 0, 1]: average 0.5. The correct answers get positive advantage, the wrong ones negative.

**Check:** What does GRPO use as the baseline? → *The average reward of the group.*

> **Build this:** "Clip window". A ratio slider showing the update size flattening outside 0.8 to 1.2; next to it, a group of answers gaining or losing weight.

**Free sources:** [PPO paper](https://arxiv.org/abs/1707.06347); [GRPO (DeepSeekMath)](https://arxiv.org/abs/2402.03300); [GSPO paper](https://arxiv.org/abs/2507.18071); [RLHF Book](https://rlhfbook.com/)

#### Deep dive

##### How it works
**PPO** collects data with the current policy, then takes several update steps on it. The ratio r = new ÷ old probability tells how far the policy has moved for each action. Clipping the objective when r leaves [1 − ε, 1 + ε] removes the incentive to move further on that batch. A **critic** network estimates values to compute advantages.

**GRPO** as implemented in TRL: (1) for each prompt, sample G answers; (2) score each with a reward model or function; (3) advantage = (reward − group mean) ÷ group standard deviation; (4) add a penalty on drifting from a reference model, measured with KL. No critic, so less memory.

One consequence: if every answer in a group gets the same reward, all advantages are zero and nothing is learned from that prompt. Prompts must be neither trivial nor impossible.

**GSPO** uses one ratio for the whole answer, so the weighting matches the fact that the reward is for the whole answer.

##### Worked example
Four answers, rewards 1, 0, 0, 1. Mean 0.5, standard deviation 0.5. Advantages +1, −1, −1, +1.

Rewards 1, 1, 1, 1: advantages 0. No signal.

PPO clipping with ε = 0.2: ratio 1.5 with positive advantage 2 gives min(1.5×2, 1.2×2) = 2.4, and no further gradient from that sample.

##### In code
```python
import numpy as np
def group_adv(r):
    r = np.array(r, float)
    return (r - r.mean()) / (r.std() + 1e-8)
print(group_adv([1, 0, 0, 1]).round(2), group_adv([1, 1, 1, 1]).round(2))
def ppo_objective(ratio, adv, eps=0.2):
    return min(ratio * adv, np.clip(ratio, 1 - eps, 1 + eps) * adv)
for ratio in (0.5, 1.0, 1.5):
    print(ratio, ppo_objective(ratio, 2.0), ppo_objective(ratio, -2.0))
```

##### When to use it
These matter if you train models with rewards, especially reasoning on checkable tasks. For shaping style from examples, SFT or DPO is much simpler.

##### Common mistakes
- A reward that only checks format, so the model learns format without correctness.
- Groups too small to give a useful mean.
- Reading the reward curve only and not the actual outputs.

##### Check yourself
1. What does GRPO remove from PPO? → *The separate value (critic) model.*
2. All rewards in a group equal: update? → *None from that group.*
3. Why clip? → *To stop one batch from moving the policy too far.*

##### Read for this card
- [huggingface/trl: grpo_trainer.md](https://github.com/huggingface/trl/blob/HEAD/docs/source/grpo_trainer.md): the four GRPO steps: sample, group advantage, KL estimate, loss

---

### R-17 Modern LLM architectures from scratch
**Covers:** ai-research 08.01 Llama 4 From Scratch; ai-research 08.02 DeepSeek V3 From Scratch; ai-research 08.03 Qwen 3 From Scratch; ai-research 08.04 Self-Study LLM

**Big idea:** Today's models are the GPT skeleton with swapped parts.

Learn to spot the parts: **RoPE** for position, **RMSNorm** for normalisation, **SwiGLU** in the MLP, **grouped-query attention** to shrink the KV cache, and often **mixture of experts**. DeepSeek V3 adds **Multi-head Latent Attention**, which compresses keys and values to make the cache smaller. To study a new model: open its `config.json` (layers, heads, widths), read the model class in the Transformers library, then compare with your nanoGPT line by line. Build them at toy size; training them at full size is not possible on one GPU.

**Check:** What tells you how big the KV cache will be? → *Layers, number of KV heads and head size in the config.*

> **Build this:** "Spot the difference". Two architectures side by side; changed components glow with a one-line reason.

**Free sources:** [Stanford CS336](https://cs336.stanford.edu); [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437); [Hugging Face LLM course](https://huggingface.co/learn/llm-course)

#### Deep dive

##### How it works
Each change answers one pressure.

| Part | Problem it addresses |
|---|---|
| RoPE | position that works across lengths |
| RMSNorm | cheaper, stable normalisation |
| SwiGLU | better quality per parameter in the MLP |
| Grouped-query attention | KV cache memory |
| Mixture of experts | more capacity without more compute per token |
| Multi-head latent attention | even smaller KV cache |

Reading a `config.json`: `num_hidden_layers`, `hidden_size`, `num_attention_heads`, `num_key_value_heads` (lower than heads means GQA), `intermediate_size` (MLP), `vocab_size`, `max_position_embeddings`, and expert settings if present.

From these you can estimate parameters and cache memory before downloading anything.

##### Worked example
Config: layers 32, hidden 4,096, heads 32, KV heads 8, intermediate 14,336, vocab 128,000, SwiGLU (three MLP matrices), no biases.

- Attention per layer: q 4096×4096 + k and v 2×(4096×1024) + o 4096×4096 ≈ 41.9 M.
- MLP: 3 × 4096 × 14336 ≈ 176.2 M.
- 32 layers ≈ 6.98 billion; embeddings and output head 2 × 0.52 billion.
- Total ≈ 8.0 billion.

##### In code
```python
def params(layers, d, heads, kv_heads, inter, vocab):
    hd = d // heads
    attn = d*d + 2*d*kv_heads*hd + d*d
    mlp = 3 * d * inter
    return layers * (attn + mlp + 2*d) + 2 * vocab * d + d
n = params(32, 4096, 32, 8, 14336, 128000)
print(round(n / 1e9, 2), "billion;", round(n * 0.5 / 1e9, 1), "GB at 4-bit")
```

##### When to use it
Before choosing a model for your machine, and when reading a new model announcement: ask which part changed and which pressure it answers.

##### Common mistakes
- Assuming two models with the same parameter count cost the same to serve.
- Loading a model with custom code without reading it.
- Treating architecture as the main source of quality; data and training matter at least as much.

##### Check yourself
1. KV heads 8, heads 32: what is this? → *Grouped-query attention.*
2. Which config value drives MLP size? → *intermediate_size.*
3. What does latent attention shrink? → *The key and value cache.*

##### Read for this card
- [rasbt/LLMs-from-scratch: README.md](https://github.com/rasbt/LLMs-from-scratch/blob/HEAD/ch04/04_gqa/README.md): grouped-query attention
- [rasbt/LLMs-from-scratch: README.md](https://github.com/rasbt/LLMs-from-scratch/blob/HEAD/ch04/07_moe/README.md): mixture of experts and DeepSeek-V3 numbers

---

### R-18 Bonus: batch shape, SwiGLU and tiny recursive models
**Covers:** ai-research 12.01 Train LLM — Sequence Length vs Batch Size; ai-research 12.02 SwiGLU: two projections and a gate; ai-research 12.03 Tiny Recursive Model: repeated updates

**Big idea:** Small design choices change memory and quality, and small models can surprise you.

At a fixed number of tokens per step, **long sequences** let the model learn long-range links but cost more attention work and give fewer independent examples; **large batches** of short ones give smoother gradients. **SwiGLU** projects the input twice; one branch passes through a smooth gate and multiplies the other: (x·W₁ passed through Swish) ⊙ (x·W₂), then projects back. The **Tiny Recursive Model** reuses one small network many times to refine an answer. It did well on certain puzzle benchmarks; do not read that as "small models replace LLMs".

**Check:** Batch 8 × length 512 versus batch 2 × length 2048: same tokens. Which costs more attention work? → *The longer one, about 4× more.*

> **Build this:** "Budget splitter". Fixed token budget; drag between batch and length; see memory, attention cost and number of examples.

**Free sources:** [GLU variants paper](https://arxiv.org/abs/2002.05202); [Tiny Recursive Model paper](https://arxiv.org/abs/2510.04871)

#### Deep dive

##### How it works
**Batch shape.** Tokens per step = batch × length, and memory use grows with both. Longer sequences give each token more history but make attention work grow faster and put fewer separate documents in a step, so gradients are more correlated.

**SwiGLU.** Swish is x · sigmoid(x). One projection passes through it and acts as a soft gate on the other projection. Because this uses three weight matrices instead of two, the hidden width is usually reduced to about two thirds so the parameter count stays equal.

**Tiny recursive models** run a small network repeatedly, refining a latent state and an answer. The lesson is that **compute spent through repetition** can replace some size on narrow, structured puzzles.

##### Worked example
32,768 tokens per step:

| batch × length | attention score pairs |
|---|---|
| 32 × 1,024 | about 34 million |
| 8 × 4,096 | about 134 million |

Four times the length at the same token count: four times the attention work.

Equal parameters: a plain MLP with hidden 4d uses 8d² weights. SwiGLU with hidden h uses 3·d·h, so h = 8d/3 ≈ 2.67d.

##### In code
```python
import torch, torch.nn as nn, torch.nn.functional as F
class SwiGLU(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.w1, self.w2, self.w3 = (nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False), nn.Linear(h, d, bias=False))
    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))
d = 768
count = lambda m: sum(p.numel() for p in m.parameters())
plain = nn.Sequential(nn.Linear(d, 4*d, bias=False), nn.GELU(), nn.Linear(4*d, d, bias=False))
print(count(plain), count(SwiGLU(d, 8*d//3)))
```
The two counts come out equal, so a comparison between them is fair.

##### When to use it
When planning a small training run, pick a length that matches the dependencies in your data, then fill memory with batch size.

##### Common mistakes
- Comparing activations with unequal parameter counts.
- Generalising a puzzle benchmark result to language tasks.
- Changing batch shape and learning rate at once.

##### Check yourself
1. Same tokens, longer sequences: attention cost? → *Higher.*
2. What gates the signal in SwiGLU? → *The Swish-passed projection.*
3. Why shrink the hidden width? → *Three matrices instead of two.*

##### Read for this card
Written from general knowledge.

---

### R-19 ⭐ Fine-tuning: why and when
**Covers:** ai-research 10.01 Why Fine-Tune?

**Big idea:** Fine-tune to change **behaviour**, retrieve to supply **knowledge**.

Good reasons: a consistent format or tone, a narrow task where a small fine-tuned model can replace a big expensive one, shorter prompts, or domain language. Weak reasons: facts that change, or skipping evaluation. Before training, write 50 to 200 test examples and record the score of a good prompt. That is your **baseline**. If fine-tuning cannot beat it by a clear margin (M-15), you do not need it.

**In practice:** A realistic story: a team fine-tunes for two weeks, then finds that a clearer prompt with three examples reaches the same score. Writing the test set and baseline first takes an afternoon and prevents that. Fine-tuning also adds a thing you must maintain: when the base model is updated or your format changes, you retrain and re-test.

**Check:** Product prices change weekly. Fine-tune? → *No. Retrieve them at request time.*

> **Build this:** "Which lever?" A short decision quiz that ends in prompt, retrieval, tool or fine-tune, with the reason.

**Free sources:** [Unsloth fine-tuning guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide); [Hugging Face LLM course](https://huggingface.co/learn/llm-course)

#### Deep dive

##### How it works
Supervised fine-tuning shows input and output pairs and minimises the token-level cross-entropy of the desired output (the same loss as pretraining, on your data). It shifts which behaviour the model produces.

The course source is blunt about knowledge: new facts can be instilled only superficially, and data quality matters more than training settings.

A decision ladder, cheapest first:
1. Better instructions and examples in the prompt.
2. Structured output and code checks.
3. Retrieval for facts.
4. A different or larger model.
5. Fine-tuning.

Fine-tuning also adds ongoing work: a dataset to maintain, retraining when the base model changes, and re-testing each time.

##### Worked example
A classifier for complaint categories with 12 labels, 20,000 requests a day.

- Big hosted model with a long prompt: 1,500 input tokens each, 30 million tokens a day.
- Small fine-tuned local model: the instructions shrink to 200 tokens and it runs on your GPU.

Fine-tuning pays off if accuracy on your 200 held-out examples is at least as good. With 200 examples, scores within about ±5 points are not clearly different (card M-15).

##### In code
```python
import json
pairs = [("My card was swallowed by the ATM", "card_retained"),
         ("Kartu ATM saya tertelan", "card_retained")]
rows = [{"messages": [
            {"role": "system", "content": "Return one complaint category code."},
            {"role": "user", "content": text},
            {"role": "assistant", "content": label}]} for text, label in pairs]
print(json.dumps(rows[1], ensure_ascii=False))
```
This conversational format is what most trainers accept; they apply the model's chat template for you.

##### When to use it
Narrow, stable, high-volume tasks where you can write down what good looks like.

##### Common mistakes
- Fine-tuning before writing an evaluation set.
- Expecting it to stop hallucination.
- Training on data you are not allowed to use.

##### Check yourself
1. Loss used in SFT? → *Token-level cross-entropy on the target.*
2. Weakest reason to fine-tune? → *Adding changing facts.*
3. First thing to build? → *A held-out evaluation set and a baseline.*

##### Read for this card
- [mlabonne/llm-course: README.md](https://github.com/mlabonne/llm-course/blob/HEAD/README.md): what supervised fine-tuning does well and poorly
- [huggingface/trl: sft_trainer.md](https://github.com/huggingface/trl/blob/HEAD/docs/source/sft_trainer.md): SFT loss and data formats

---

### R-20 ⭐ LoRA and QLoRA
**Covers:** ai-research 10.02 LoRA & QLoRA

**Big idea:** Freeze the big model and train two thin matrices beside it.

Instead of changing weight matrix W, learn a correction B·A of low **rank** r (M-04) and use W + (α/r)·BA. Only A and B train. The saved **adapter** is small, and you can swap adapters on one base model. **QLoRA** also loads the frozen base in 4-bit, which is what makes fine-tuning possible on 8 GB. Start with r = 16, then adjust.

**In practice:** Think of the base model as a long textbook you may not edit, and the adapter as your sticky notes in the margins. The notes are small, quick to write and easy to swap, and the book stays as it was. LoRA can shift style, format and task behaviour well. It is a weak way to add large amounts of new factual knowledge, which is what retrieval is for.

**Math in plain words:** a 4096×4096 matrix has 16.8 million weights. With r = 16: 4096×16×2 = 131 thousand, under 1%.

**On your card:** 3 to 4B models are comfortable. 7 to 8B needs batch size 1 to 2, short sequences and gradient checkpointing.

**Check:** What stays frozen in LoRA? → *The original weights.*

> **Build this:** "Adapter builder". Rank slider; see a big grey matrix plus two thin coloured ones, trainable parameter count and VRAM estimate.

**Free sources:** [LoRA paper](https://arxiv.org/abs/2106.09685); [QLoRA paper](https://arxiv.org/abs/2305.14314); [Hugging Face PEFT](https://huggingface.co/docs/peft)

#### Deep dive

##### How it works
The frozen layer computes Wx. LoRA adds (α/r)·B(Ax), where A projects down to r numbers and B projects back up. B starts at zero, so training begins exactly at the original model.

**QLoRA** keeps W in 4-bit and does the arithmetic in 16-bit, while A and B train in higher precision. Its authors introduced the NF4 number format (levels placed to suit bell-shaped weights), **double quantization** of the scales, and paged optimiser memory, and reported fine-tuning a 65-billion model on one 48 GB card.

Current advice from the TRL guide: apply LoRA to **all linear layers**, not only attention, and give the rank enough capacity for your dataset. Under those conditions LoRA can match full fine-tuning.

After training you can **merge**: W + (α/r)BA becomes a normal weight matrix.

##### Worked example
A 4,096 × 4,096 layer has 16.8 million weights. With r = 16: A is 16 × 4,096 and B is 4,096 × 16, together 131,072 numbers, **0.8%** of the layer.

Memory for a 7-billion model in QLoRA: base about 4 GB at 4-bit, plus activations, gradients and optimiser state for the adapters. That leaves little headroom on 8 GB.

##### In code
```python
import torch, torch.nn as nn
class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r
    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)
base = nn.Linear(512, 512)
layer = LoRALinear(base)
x = torch.randn(4, 512)
print(torch.equal(layer(x), base(x)))
train = sum(p.numel() for p in layer.parameters() if p.requires_grad)
print(train, round(100 * train / (512*512), 1), "%")
```
The first print is True: before training, the adapter changes nothing.

##### When to use it
The default way to fine-tune on your hardware. Raise rank if training loss stays high; lower it or add data if validation loss rises.

##### Common mistakes
- Wrong target module names, so nothing or very little is adapted. Print the trainable parameter count.
- Merging into a 4-bit base and expecting identical behaviour.
- Loading an adapter on a different base model than it was trained on.

##### Check yourself
1. Why does B start at zero? → *So training starts from the original model.*
2. What does the Q add? → *The frozen base is stored in 4-bit.*
3. Rank 8 on a 1,000 × 1,000 layer: trainable numbers? → *16,000.*

##### Read for this card
- [huggingface/peft: lora.md](https://github.com/huggingface/peft/blob/HEAD/docs/source/package_reference/lora.md): decomposing a weight update into low-rank matrices
- [artidoro/qlora: README.md](https://github.com/artidoro/qlora/blob/HEAD/README.md): 4-bit NF4, double quantization, paged optimizers
- [huggingface/trl: lora_without_regret.md](https://github.com/huggingface/trl/blob/HEAD/docs/source/lora_without_regret.md): apply to all linear layers and give enough rank

---

### R-21 ⭐ Data preparation and training settings
**Covers:** ai-research 10.03 Data Preparation; ai-research 10.04 Training & Hyperparameters

**Big idea:** Data quality decides the result more than any setting.

Each example is a conversation in the **same chat template** the model expects. Make a few hundred clean, varied examples before thousands of messy ones. Read at least 50 by hand. Remove duplicates, split train and test **before** augmenting, and never let near-copies cross the split. Keep personal or company data out of a personal project.

Settings to start with: learning rate about 2e-4 for LoRA, 1 to 3 **epochs**, small batch with **gradient accumulation** (add gradients over several small batches before stepping). Watch validation loss; if it rises while training loss falls, you are overfitting.

**In practice:** Spend most of your time here. Write a small script that shows ten random formatted examples exactly as the model will receive them, special markers included, and read them before every training run. Include hard and negative cases, such as messages with missing fields, so the model learns what to do then. If all examples look alike, the model learns that narrow shape and little else.

**Math in plain words:** batch 2 with accumulation 8 behaves like batch 16, using the memory of batch 2.

**Check:** Outputs are garbled after training. First suspect? → *A wrong or mismatched chat template or end-of-sequence token.*

> **Build this:** "Dataset inspector". Upload JSONL; shows length histogram, duplicates, leakage warnings and a rendered template preview.

**Free sources:** [Unsloth fine-tuning guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide); [Hugging Face TRL](https://huggingface.co/docs/trl)

#### Deep dive

##### How it works
A **chat template** turns a list of messages into one string with special tokens marking who speaks. Train and serve must use the same template; a mismatch is a common reason a fine-tune seems broken.

Usually the loss counts only the **assistant's** tokens. The prompt is context, not a target.

Settings and what they do:

| Setting | Effect |
|---|---|
| learning rate | too high destroys, too low does nothing |
| epochs | more passes, more memorising |
| batch × accumulation | effective batch per update |
| max length | longer examples are cut off |
| gradient checkpointing | less memory, slower |
| rank and alpha | adapter capacity and strength |

Variety beats volume: cover the lengths, phrasings, languages and hard cases you will meet, including cases where the right answer is "I don't know" or a refusal.

##### Worked example
800 examples, batch 2, accumulation 8, 3 epochs.

- Effective batch 16.
- Updates per epoch = 800 / 16 = 50; total 150.
- With warm-up of 10%: 15 steps.

If each example is 600 tokens and the maximum is 512, **every** long example silently loses its end, often the answer itself.

##### In code
```python
import hashlib, random
data = [("Block my card", "card_block"), ("block my card!", "card_block"),
        ("What is my limit?", "limit_query"), ("Raise my limit", "limit_change")] 
def key(text):
    return hashlib.md5("".join(c for c in text.lower() if c.isalnum()).encode()).hexdigest()
unique = list({key(t): (t, y) for t, y in data}.values())
random.Random(0).shuffle(unique)
cut = int(0.67 * len(unique))
train, test = unique[:cut], unique[cut:]
print(len(data), len(unique), len(train), len(test))
assert not {key(t) for t, _ in train} & {key(t) for t, _ in test}
```
Deduplicate on a normalised form **before** splitting.

##### When to use it
Spend most of your project time here. Look at tokenised samples as the model sees them, including special tokens.

##### Common mistakes
- Generating training data with another model and not reading it.
- Test examples written the same way as training ones, hiding poor generalisation.
- Answers cut off by the length limit.

##### Check yourself
1. Batch 1 with accumulation 16 behaves like? → *Batch 16.*
2. Which tokens usually count in the loss? → *The assistant's.*
3. Why dedupe before splitting? → *Otherwise copies leak into the test set.*

##### Read for this card
- [mlabonne/llm-course: README.md](https://github.com/mlabonne/llm-course/blob/HEAD/README.md): SFT training parameters and LoRA settings
- [huggingface/trl: sft_trainer.md](https://github.com/huggingface/trl/blob/HEAD/docs/source/sft_trainer.md): dataset formats and chat templates

---

### R-22 ⭐ Evaluation and deployment of a fine-tuned model
**Covers:** ai-research 10.05 Evaluation & Deployment

**Big idea:** Read your model's failures, then turn the important ones into automated tests.

Compare base, prompted and fine-tuned on the **same held-out set**. Use code checks where you can (valid JSON, exact match) and a **model as judge** where you cannot, after confirming the judge agrees with your own labels. Error analysis first: read outputs, note what went wrong, group the notes, count them. Deploy by merging the adapter, converting to **GGUF** for llama.cpp or Ollama, or serving the adapter in vLLM. Re-run the tests after converting, because quantization can change behaviour.

**In practice:** Make the evaluation a single command that prints a small table: model version, pass rate per category, average latency. Run it after every change. When a user reports a bad answer, add it to the test set before fixing it, so it cannot quietly return. Over a few weeks this set becomes the most valuable file in the project, more than the adapter itself.

**Check:** Validation loss improved but users complain. Why possible? → *Loss measures next-token fit, not whether the task succeeds.*

> **Build this:** "Error board". Outputs as cards you tag with failure labels; a bar chart ranks failure types.

**Free sources:** [Hamel Husain and Shreya Shankar: evals FAQ](https://hamel.dev/blog/posts/evals-faq/); [llama.cpp](https://github.com/ggml-org/llama.cpp)

#### Deep dive

##### How it works
Three kinds of check, cheapest first:

1. **Code checks:** exact match, valid JSON, required fields, forbidden words.
2. **Judge model:** for tone, faithfulness, helpfulness.
3. **Human review:** the reference for the other two.

A judge is itself a model and needs testing. The guidebook suggests comparing it with a trusted baseline on around 50 representative examples, including edge cases. **Binary** questions ("is every claim supported: yes or no") are much easier to validate than 1 to 10 scales, because you can compute precision and recall.

Report results by **slice** (language, length, category), not only one average. A fine-tune can raise the average and break one group.

##### Worked example
You label 50 outputs: 20 bad. The judge flags 18 as bad, 15 of them truly bad.

- Precision 15/18 = 83%.
- Recall 15/20 = 75%: it misses a quarter of bad answers.

Comparison of two models on 200 cases: prompted 156 right, fine-tuned 168. Count disagreements: fine-tuned wins 22, loses 10. That lopsidedness is better evidence than the two percentages alone.

##### In code
```python
from math import comb
def sign_test(wins, losses):
    n = wins + losses
    tail = sum(comb(n, k) for k in range(max(wins, losses), n + 1)) / 2 ** n
    return min(1, 2 * tail)
print(round(sign_test(22, 10), 3), round(sign_test(12, 10), 3))
human = [1]*20 + [0]*30
judge = [1]*15 + [0]*5 + [1]*3 + [0]*27
tp = sum(h and j for h, j in zip(human, judge))
print(tp / sum(judge), tp / sum(human))
```
22 against 10 gives a p-value near 0.05; 12 against 10 is nothing.

##### When to use it
Before and after every change to model, prompt or data. Keep the set in version control and add each real failure you find.

##### Common mistakes
- Letting a model judge outputs from itself and trusting it blindly.
- Reading only the average.
- Editing the test set after seeing results.

##### Check yourself
1. Why prefer yes/no judge questions? → *Easy to measure the judge's precision and recall.*
2. What should new production failures become? → *Test cases.*
3. Deploy format for llama.cpp? → *GGUF.*

##### Read for this card
- [huggingface/evaluation-guidebook: evaluating-your-evaluator.md](https://github.com/huggingface/evaluation-guidebook/blob/HEAD/contents/model-as-a-judge/evaluating-your-evaluator.md): check a judge against a baseline before trusting it
- [huggingface/evaluation-guidebook: basics.md](https://github.com/huggingface/evaluation-guidebook/blob/HEAD/contents/model-as-a-judge/basics.md): scoring and pairwise judging

---

### R-23 MLOps: foundations, Git and clean Python
**Covers:** ai-research 11.01 Introduction to MLOps; ai-research 11.02 Git & GitHub; ai-research 11.03 Python OOP for MLOps; ai-research 11.09 Project: Vehicle Insurance Domain; ai-research 11.10 MongoDB Setup & Notebook Experiment

**Big idea:** MLOps makes a model reproducible, shippable and watchable.

A notebook that worked once is not a system. You need versioned **code** (Git), **data**, **environment** and **model**, so any result can be rebuilt. Work on a branch, commit small changes, review through pull requests, never commit secrets. Turn notebook cells into modules with clear classes or functions: configuration separate from logic. The course project (insurance domain, with MongoDB as the data source) looks like a tabular problem, so it is a comfortable place to learn the plumbing with a model you already understand.

**Check:** Name four things to version. → *Code, data, environment, model.*

> **Build this:** "Reproduce me". A timeline of commits, data versions and models; click a model to see exactly what built it.

**Free sources:** [Made With ML](https://madewithml.com); [Pro Git book](https://git-scm.com/book); [MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp)

#### Deep dive

##### How it works
MLOps answers: what exactly produced this model, and can we produce it again?

**Git** records code. A **commit** is a snapshot with an ID; a **branch** is a movable pointer; a **pull request** is where changes are reviewed. Large data and model files do not belong in Git; store them elsewhere and commit a pointer or a hash.

**CI** runs checks on a clean machine on every proposed change, the same commands you run locally. It catches "works on my laptop".

**CD** takes a passing version to an environment, often with a manual approval for production.

Maturity is a ladder: manual notebooks → scripted pipeline → tracked and tested → automated retraining and deployment with monitoring. Climb only as far as the problem needs.

##### Worked example
A personal project layout: `src/`, `tests/`, `configs/`, `data/` (ignored by Git), `requirements.txt`, `Makefile`. Commands: `make test`, `make train`, `make eval`.

CI then runs `make test` and a tiny `make eval` in a few minutes on each push. Training stays manual.

##### In code
```python
import hashlib, json, platform, random
def run_record(config, data_bytes):
    return {"config": config,
            "data_sha": hashlib.sha256(data_bytes).hexdigest()[:12],
            "python": platform.python_version()}
config = {"seed": 42, "lr": 2e-4}
random.seed(config["seed"])
print(json.dumps(run_record(config, b"id,label\n1,0\n")))
print(run_record(config, b"id,label\n1,1\n")["data_sha"])
```
One changed label gives a different data hash. Save this record beside every model, with the Git commit ID.

##### When to use it
From the first day of your project. It costs little early and is painful to add later.

##### Common mistakes
- Committing keys or data. Removing them later does not erase history; rotate the key.
- Unpinned package versions.
- CI that needs a GPU or paid service to run at all.

##### Check yourself
1. Where do large files go? → *Outside Git, referenced by pointer or hash.*
2. What does CI add beyond local tests? → *A clean machine, every time.*
3. Three things to record per model? → *Code version, data version, settings.*

##### Read for this card
- [DataTalksClub/mlops-zoomcamp: 12-continuous-integration.md](https://github.com/DataTalksClub/mlops-zoomcamp/blob/HEAD/06-best-practices/12-continuous-integration.md): running project checks on every change

---

### R-24 ⭐ MLOps: data versioning, pipelines and experiment tracking
**Covers:** ai-research 11.04 Data Versioning with DVC; ai-research 11.05 ML Pipeline with DVC & AWS S3; ai-research 11.06 MLflow | Experiment Tracking; ai-research 11.21 Experiment Tracking with MLflow & DagsHub; ai-research 11.22 App Building & Automation with DVC

**Big idea:** Git tracks code, DVC tracks data, MLflow tracks what happened in each run.

**DVC** stores a small pointer file in Git while the large data lives in storage such as S3 or a local folder. A **pipeline** lists stages (prepare → train → evaluate) with their inputs and outputs, so only changed stages re-run. **MLflow** logs parameters, metrics, files and models for every run and offers a **model registry** to mark which version is in use. DagsHub is a hosted place to see Git, DVC and MLflow together. Log the dataset version and seed with every run, or your comparisons mean little.

**In practice:** You may already know this pain: a good result from three weeks ago that nobody can rebuild. Start tracking from the first run, even if it is only a few lines of MLflow logging. Name runs by what you changed, not final_v2. Add DVC when your data files start changing or grow too big for Git; before that, a saved file hash in the run log is enough.

**Check:** You changed only evaluation code. What re-runs in a DVC pipeline? → *Only the evaluation stage.*

> **Build this:** "Pipeline dominoes". Change one input and watch which stages light up to re-run.

**Free sources:** [DVC documentation](https://doc.dvc.org/); [MLflow documentation](https://mlflow.org/docs/latest/); [MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp)

#### Deep dive

##### How it works
A **pipeline** is a graph of stages with declared inputs and outputs. A tool such as **DVC** reruns only stages whose inputs changed, and versions data alongside Git.

**Experiment tracking** (MLflow) records per run: parameters, metrics, artifacts and environment. Compare runs in a table instead of from memory.

The **registry** is the shared list of model versions. It does not deploy anything. It records which versions are candidates, which run produced each, and which is chosen for staging or production. Keeping the old version makes rollback quick.

**Orchestrators** run pipelines on a schedule with retries. **YAML** holds configuration so that settings are not buried in code.

##### Worked example
Stages: prepare → train → evaluate.

You change only the learning rate. `prepare` is unchanged and skipped (20 minutes saved); `train` and `evaluate` rerun.

Promotion rule written down in advance: new PR-AUC must beat production by at least 0.01 on the same test window, and no slice may drop by more than 0.02.

##### In code
```python
def promote(new, old, min_gain=0.01, max_drop=0.02):
    if new["pr_auc"] - old["pr_auc"] < min_gain:
        return False, "gain too small"
    worst = min(new["slices"][k] - old["slices"][k] for k in old["slices"])
    if worst < -max_drop:
        return False, f"a slice dropped {worst:.2f}"
    return True, "promote"
old = {"pr_auc": 0.41, "slices": {"mobile": 0.40, "web": 0.43}}
new = {"pr_auc": 0.45, "slices": {"mobile": 0.48, "web": 0.38}}
print(promote(new, old))
```
The better average is rejected because web got clearly worse.

##### When to use it
Tracking: always. Registry: once more than one person or one environment is involved. Orchestrator: once a pipeline must run unattended.

##### Common mistakes
- Logging metrics without the data version.
- Overwriting model files by name.
- Adopting a heavy platform before there is a pipeline worth running.

##### Check yourself
1. Does a registry deploy models? → *No. It records versions and their status.*
2. Why stages with declared inputs? → *Only changed parts rerun.*
3. Why keep the previous version? → *Rollback.*

##### Read for this card
- [DataTalksClub/mlops-zoomcamp: 05-model-registry.md](https://github.com/DataTalksClub/mlops-zoomcamp/blob/HEAD/02-experiment-tracking/05-model-registry.md): what a model registry records and what it does not do

---

### R-25 ⭐ MLOps: CI/CD, Docker and serving an API
**Covers:** ai-research 11.07 Continuous Integration; ai-research 11.08 Docker; ai-research 11.14 Building ML App with FastAPI; ai-research 11.15 Complete CI/CD on AWS; ai-research 11.23 CI/CD Implementation (Capstone)

**Big idea:** Package once, test automatically, deploy the same way every time.

**Continuous integration** runs tests on every change. **Continuous delivery** ships what passed. A **Docker image** is a frozen recipe of your app and its dependencies; a **container** is one running copy. An **API** (FastAPI or Flask) exposes your model: validate input, call the model, return output, log it, and provide a health check. For AI apps, CI should also run a small **eval set** and fail if quality drops.

**In practice:** Do this in small steps and confirm each one: the script runs, then the API answers locally, then it runs inside Docker, then the tests run on every push, and only then deploy automatically. Keep secrets in environment variables, never in the image or the repository. For LLM apps, let CI use a small fixed test set and a cheap or recorded model response, so checks stay fast.

**Check:** Image versus container? → *Recipe versus running instance.*

> **Build this:** "Deploy conveyor". A commit moves through test → build → eval gate → deploy; a failing check stops the belt.

**Free sources:** [Docker get started](https://docs.docker.com/learn/); [GitHub Actions](https://docs.github.com/en/actions); [FastAPI tutorial](https://fastapi.tiangolo.com/tutorial/)

#### Deep dive

##### How it works
Choose the serving mode from how fast the answer is needed.

| Mode | When | Note |
|---|---|---|
| Batch | results can wait hours | simplest to run |
| Online | a caller is waiting | needs availability and latency care |
| Streaming | react to each event | most moving parts |

A **Dockerfile** is a recipe of layers. Order it so that rarely changing steps (installing packages) come before often changing ones (copying code), and rebuilds stay quick.

A good service validates input, returns clear errors, logs a request ID with the model version, sets a timeout, and offers a **health check**. Load the model once at start, not per request.

##### Worked example
One request takes 80 ms of model time. One worker handling requests one at a time serves at most 12.5 per second. At 30 per second you need at least 3 such workers, or batching. Plan for about 60% to 70% busy, so 4 or 5.

##### In code
```python
from flask import Flask, request, jsonify
app = Flask(__name__)
MODEL_VERSION = "1.0.0"
def predict(amount):
    return min(1.0, amount / 10_000_000)
@app.get("/health")
def health():
    return jsonify(status="ok", model=MODEL_VERSION)
@app.post("/score")
def score():
    body = request.get_json(silent=True) or {}
    amount = body.get("amount")
    if not isinstance(amount, (int, float)) or amount < 0:
        return jsonify(error="amount must be a non-negative number"), 400
    return jsonify(score=predict(amount), model=MODEL_VERSION)
client = app.test_client()
print(client.get("/health").json)
print(client.post("/score", json={"amount": 2_500_000}).json)
print(client.post("/score", json={"amount": "lots"}).status_code)
```
The test client exercises the API without starting a server.

##### When to use it
Start with batch if it meets the need. Move online only when someone is waiting for the answer.

##### Common mistakes
- Different preprocessing in training and serving.
- Secrets baked into an image.
- Using Flask's development server in production; put a proper server in front.

##### Check yourself
1. Daily scores for a marketing list: mode? → *Batch.*
2. Why load the model at start-up? → *Loading per request is very slow.*
3. What goes first in a Dockerfile? → *Steps that change rarely.*

##### Read for this card
- [DataTalksClub/mlops-zoomcamp: 01-deployment-modes.md](https://github.com/DataTalksClub/mlops-zoomcamp/blob/HEAD/04-deployment/01-deployment-modes.md): batch, online and streaming serving

---

### R-26 MLOps: the training pipeline components
**Covers:** ai-research 11.11 Data Ingestion Component; ai-research 11.12 Data Validation & Transformation; ai-research 11.13 Model Evaluation & AWS S3

**Big idea:** Split the pipeline into steps that each check their own inputs and outputs.

**Ingestion** pulls raw data and saves an untouched copy. **Validation** checks the schema (columns, types, ranges, missing values) and stops early on surprises. **Transformation** fits encoders and scalers on training data only, then applies them everywhere, and the fitted objects are saved with the model. **Evaluation** compares the new model with the one in production on the same data and only promotes it if it is better by your chosen margin. Store artifacts in object storage with version names.

**Check:** Scaler fitted on all data before splitting. Problem? → *Leakage: test information influenced training.*

> **Build this:** "Data gate". Rows stream through validation; bad rows bounce with the reason.

**Free sources:** [MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp); [Made With ML](https://madewithml.com)

#### Deep dive

##### How it works
Each component takes a named input and produces a named artifact, so it can be tested and rerun alone.

1. **Ingestion:** copy raw data, never edit it.
2. **Validation:** check types, ranges, missing rates, category values; fail loudly.
3. **Transformation:** fit on training data only; save the fitted object.
4. **Training:** read a config, write a model.
5. **Evaluation:** same data for new and current model, by slice.
6. **Push:** promote only if the rule passes.

For monitoring later, save a **reference** sample and its statistics now. The source's point is that a large change from the reference is a reason to investigate, not proof the model is wrong.

##### Worked example
Validation rules for a transaction table: `amount ≥ 0`, `channel` in {mobile, web, atm}, missing `device_id` under 5%.

Today's file: channel contains "MOBILE" in upper case for 30% of rows. Without validation, the encoder treats it as unknown and scores silently drift. With validation, the run stops with a clear message.

##### In code
```python
import pandas as pd
def validate(df):
    errors = []
    if (df["amount"] < 0).any():
        errors.append("negative amount")
    bad = set(df["channel"]) - {"mobile", "web", "atm"}
    if bad:
        errors.append(f"unknown channel {sorted(bad)}")
    if df["device_id"].isna().mean() > 0.05:
        errors.append("too many missing device_id")
    return errors
df = pd.DataFrame({"amount": [10, -5], "channel": ["mobile", "MOBILE"], "device_id": ["a", None]})
print(validate(df))
train = pd.Series([10.0, 20.0, 30.0])
mean, std = train.mean(), train.std()
print(((pd.Series([40.0]) - mean) / std).round(2).tolist())
```
The last lines use statistics fitted on training data only.

##### When to use it
Any model you will retrain more than once.

##### Common mistakes
- Fitting scalers or encoders on all data, which leaks test information.
- Validation that only warns and carries on.
- Saving the model without its preprocessing.

##### Check yourself
1. Fit transformations on which data? → *Training only.*
2. Why keep raw data unchanged? → *So any step can be rerun and audited.*
3. What does a drift alert mean? → *Investigate; it is not proof of failure.*

##### Read for this card
- [DataTalksClub/mlops-zoomcamp: 01-ml-monitoring.md](https://github.com/DataTalksClub/mlops-zoomcamp/blob/HEAD/05-monitoring/01-ml-monitoring.md): monitoring groups and reference comparisons

---

### R-27 ⭐ MLOps: Kubernetes, monitoring and the capstone
**Covers:** ai-research 11.16 Kubernetes Part 1; ai-research 11.17 Project: First Kubernetes Deployment; ai-research 11.18 Prometheus & Grafana; ai-research 11.19 Project: Prometheus-Grafana on Kubernetes; ai-research 11.20 Capstone Project: End-to-End MLOps; ai-research 11.24 EKS Cluster Deployment; ai-research 11.25 Prometheus-Grafana on EKS

**Big idea:** Kubernetes keeps containers running; monitoring tells you whether they are doing their job.

In **Kubernetes**, a **pod** runs containers, a **deployment** keeps N copies alive and rolls out updates, a **service** gives them a stable address. **EKS** is AWS's managed version. **Prometheus** collects numbers over time; **Grafana** draws them and alerts. Watch three layers: system (errors, latency, GPU memory), data (drift in inputs) and quality (eval scores, user feedback). Learn locally with `kind` or `minikube`; cloud clusters cost money every hour, so delete them after practice. A single-person project rarely needs Kubernetes at all.

**In practice:** For your own project, Docker Compose on one machine is plenty. Learn Kubernetes because many employers run it, but treat it as a separate skill from building AI. When you add monitoring, start with four numbers on one page: request count, error rate, P95 latency and a daily quality score from sampled answers. A dashboard nobody reads is not monitoring, so set one alert that matters.

**Check:** Latency is fine and errors are zero, but answers got worse. What is missing? → *Quality monitoring.*

> **Build this:** "Ops dashboard". Simulated traffic; kill a pod and watch it come back; inject drift and see an alert fire.

**Free sources:** [Kubernetes tutorials](https://kubernetes.io/docs/tutorials/); [Prometheus overview](https://prometheus.io/docs/introduction/overview/); [Grafana tutorials](https://grafana.com/tutorials/)

#### Deep dive

##### How it works
Kubernetes works by **desired state**: you declare "three copies of this image", and it keeps correcting reality until that is true. A crashed pod is replaced; an update replaces pods gradually.

Declare **requests and limits** (CPU, memory, GPU) so pods are placed sensibly. **Readiness** checks keep traffic away from a pod until its model has loaded, which matters for large models.

Monitoring in four groups, as the source lists them: service health, model performance (when labels arrive), data quality, and drift.

An alert should say what to do. Alert on symptoms users feel, and keep the rest on dashboards.

##### Worked example
Targets: error rate under 1%, p95 latency under 500 ms.

100 request times: 94 at 200 ms and 6 at 2,000 ms. The average is 308 ms and looks fine. The **p95** is 2,000 ms: one user in twenty waits 2 seconds.

Fraud labels often arrive weeks late, so data quality and score distribution are your early warnings.

##### In code
```python
import numpy as np
lat = np.array([200] * 94 + [2000] * 6)
print(lat.mean(), np.percentile(lat, 50), np.percentile(lat, 95))
def alerts(error_rate, p95_ms, missing_rate):
    out = []
    if error_rate > 0.01: out.append("errors: roll back last release")
    if p95_ms > 500: out.append("latency: check load and replicas")
    if missing_rate > 0.05: out.append("data: check upstream feed")
    return out
print(alerts(0.002, np.percentile(lat, 95), 0.01))
```

##### When to use it
Kubernetes when several services must scale and stay up. For one small project, a container on one machine plus simple logs is enough.

##### Common mistakes
- Only watching system metrics while quality rots.
- Averages instead of percentiles.
- Leaving a cloud cluster running.

##### Check yourself
1. What does a deployment keep true? → *A set number of healthy copies.*
2. Why p95? → *Averages hide slow requests.*
3. Early warning when labels are late? → *Data quality and score or input drift.*

##### Read for this card
- [DataTalksClub/mlops-zoomcamp: 01-ml-monitoring.md](https://github.com/DataTalksClub/mlops-zoomcamp/blob/HEAD/05-monitoring/01-ml-monitoring.md): four groups of monitoring metrics

---

### R-28 ⭐ Do research: code, write and publish
**Covers:** ai-research 09.01 Code, Write & Publish AI Research Paper

**Big idea:** Research is one clear question, a fair test and an honest report.

**Loop:** read → form a question small enough to answer ("does 4-bit hurt accuracy more on long inputs than short?") → write down the metric and expected result **before** running → build the baseline → change **one thing** → repeat with several seeds → report uncertainty → say what did not work.

**Read a paper in three passes:** (1) title, abstract, figures, conclusion; (2) method and main tables, asking what the baseline was; (3) reproduce one number. An **ablation** removes one component to show it matters. Structure your write-up: problem, contribution, method, experiments, limitations. Share it as a repository and blog post first; arXiv submission may require an endorsement.

**In practice:** Small, honest studies are valuable and achievable on one GPU: comparing chunking methods, quantization levels or prompt styles on a task you understand. Keep a lab notebook with date, change, result and next step. Negative results belong in it. Before writing the introduction, make the main table or figure; if you cannot, the question is still too vague.

**Check:** Why write the expected result first? → *It stops you fitting the story to whatever came out.*

> **Build this:** "Experiment planner". A form for question, metric, baseline, variable and seeds that produces a one-page plan and later a results table with intervals.

**Free sources:** [How to write a great research paper (Simon Peyton Jones)](https://www.microsoft.com/en-us/research/academic-program/write-great-research-paper/); [Stanford CS336](https://cs336.stanford.edu); [arXiv](https://arxiv.org)

#### Deep dive

##### How it works
A research question is good when you can say in advance which result would answer it, either way.

Write a half page **before** running: question, why it matters, baseline, data split, metric, what result would change your mind, and the compute budget.

Then keep a log: date, change, result, what you now think. Negative results belong there.

Protect yourself from self-deception:
- Give the baseline the same tuning effort.
- Run several seeds.
- Look at individual outputs, not only scores.
- Keep a test set you touch once at the end.
- When a result looks too good, assume a bug until shown otherwise.

##### Worked example
Question: does 4-bit quantization lose more accuracy on long inputs?

Plan: 200 short and 200 long questions; same model at 16-bit and 4-bit; metric exact match.

Result: short 82 → 80 (−2), long 74 → 66 (−8). The gap between drops is 6 points. If you treat the four scores as unrelated samples, the uncertainty on such a gap is around ±12 points, so you could claim nothing. Comparing question by question (**paired**) narrows it to roughly ±4 points.

##### In code
```python
import numpy as np
rng = np.random.default_rng(0)
def paired(n, p_full, p_drop):
    full = rng.random(n) < p_full
    q = full & (rng.random(n) > p_drop / p_full)
    return full.astype(float) - q.astype(float)
short, long_ = paired(200, 0.82, 0.02), paired(200, 0.74, 0.08)
gaps = [rng.choice(long_, 200).mean() - rng.choice(short, 200).mean() for _ in range(5000)]
print(round(long_.mean() - short.mean(), 3), np.percentile(gaps, [2.5, 97.5]).round(3))
```
This bootstrap resamples your own results to show how uncertain a difference is. Paired comparisons on the same questions narrow it.

##### When to use it
For your own project, a small clear study is worth more than a big vague one, and it is what an interviewer can discuss with you.

##### Common mistakes
- Trying many things and reporting the one that worked as if planned.
- No baseline.
- Claims broader than the data tested.

##### Check yourself
1. What must be written before running? → *Question, metric, baseline and what would count as success.*
2. What does an ablation show? → *That a component actually matters.*
3. Result suspiciously good: first step? → *Look for a bug or leakage.*

##### Read for this card
Written from general knowledge.

---

# Part 4: Inference Engineering

Running models fast, cheaply and reliably.

### I-01 ⭐ Inference, the stack and the levels of the craft
**Covers:** inference IN-01 What Is Inference & Inference Engineering?; inference IN-03 The Inference Stack — Model to GPU to Production; inference IN-04 Levels of Inference Engineering

**Big idea:** Inference is using a trained model; inference engineering is making that use fast, cheap and dependable.

The path of a request: API → queue and scheduler → serving **runtime** (vLLM and others) → optimised GPU **kernels** → **GPU**. Problems can hide at any layer. Levels of skill: (1) call a hosted model; (2) run an open model yourself; (3) measure and tune a serving engine; (4) optimise kernels and quantization; (5) run many GPUs. For your goals, levels 2 and 3 give the most value.

**In practice:** As an example, one slow answer could be caused by a queue at the API, a long prompt in the runtime, or weights spilling out of GPU memory. The layers tell you where to look. Start your investigation from the outside (what did the user wait for?) and move inwards with measurements, instead of starting from the kernel because it is the most interesting part.

**Check:** Which layer decides which requests run together? → *The scheduler in the runtime.*

> **Build this:** "Layer cake". Click each layer to see what it does, typical tools and a typical failure.

**Free sources:** [LLM Inference Handbook](https://handbook.modular.com/); [BentoML LLM handbook](https://bentoml.com/llm)

#### Deep dive

##### How it works
Follow one request. It reaches an **API**, which checks it. A **scheduler** decides when it runs and with which other requests. The **engine** turns it into model steps: one **prefill** over the whole prompt, then many **decode** steps of one token each. **Kernels** do the arithmetic on the **GPU**, limited by compute (operations per second) and memory bandwidth (bytes per second).

Where time goes differs by workload:
- Long prompt, short answer: prefill dominates.
- Short prompt, long answer: decode dominates.
- Many users: queueing dominates.

So "make it faster" means nothing until you say which time, for which workload.

##### Worked example
A 1,200-token prompt, 300-token answer. Prefill runs at 3,000 tokens per second: 0.4 s. Decode at 60 tokens per second: 5 s.

Doubling prefill speed saves 0.2 s of 5.4 s (4%). Doubling decode speed saves 2.5 s (46%). But the **first token** appears after 0.4 s, so a user who reads while it streams cares about prefill too.

##### In code
```python
def request_time(prompt, output, prefill_tps, decode_tps, queue=0.0):
    ttft = queue + prompt / prefill_tps
    return round(ttft, 2), round(ttft + (output - 1) / decode_tps, 2)
for name, p, o in [("chat", 1200, 300), ("classify", 4000, 5), ("write", 100, 1500)]:
    print(name, request_time(p, o, 3000, 60))
```
Three workloads, three different bottlenecks, with identical hardware.

##### When to use it
Start every optimisation by writing down prompt length, answer length, users at once, and the latency that matters.

##### Common mistakes
- Tuning kernels when the queue is the problem.
- Comparing engines on a workload unlike yours.
- Treating a hosted API and a self-hosted model as equal in operating effort.

##### Check yourself
1. Which phase processes tokens in parallel? → *Prefill.*
2. 1,500-token answers from 100-token prompts: optimise? → *Decode.*
3. What decides batching and order? → *The scheduler.*

##### Read for this card
- [stas00/ml-engineering: README.md](https://github.com/stas00/ml-engineering/blob/HEAD/inference/README.md): prefill and decode phases and latency concepts

---

### I-02 ⭐ The math of memory, throughput and speed-up
**Covers:** inference 00-01 Math for Memory, Throughput & Speedups; inference 00-02 Vectors, Matrices & Tensor Shapes; inference 00-03 Dot Products, Softmax & Attention Math; inference 00-06 Transformer Architecture Refresher

**Big idea:** Four small formulas let you predict what will fit and how fast it can go.

Shapes and attention are covered in M-04, R-05 and E-09 to E-11. Add these:

1. **Weight memory** = parameters × bytes each.
2. **KV cache** = formula in E-12.
3. **Decode speed ceiling** ≈ memory bandwidth ÷ bytes read per token. For one request, each new token reads roughly all the weights.
4. **Amdahl's law:** speed-up = 1 / ((1 − p) + p/s), where p is the share you accelerate and s how much faster.

**In practice:** Do this arithmetic before downloading anything. It takes one minute and saves an evening. Write three lines: weights, cache for the context you want, and about 1 GB of overhead. If the total exceeds roughly 7.5 GB on your card (the desktop also uses some), choose a smaller model, fewer bits or a shorter context. Then measure with nvidia-smi and compare with your estimate.

**Math in plain words:** a desktop 3070 Ti moves about 608 GB per second (the laptop version less). A 4B model in 4-bit is about 2.5 GB. Ceiling ≈ 608 / 2.5 ≈ **240 tokens/s**. Real results are lower. Amdahl: make 50% of the work 10× faster and you gain only 1.8×.

**Check:** Same card, 16-bit weights (8 GB) for that model: ceiling? → *About 76 tokens/s, and it would not fit anyway.*

> **Build this:** "Will it fit, how fast". Pick GPU, model size, bits and context; shows memory bar and speed ceiling.

**Free sources:** [How To Scale Your Model: rooflines](https://jax-ml.github.io/scaling-book/roofline); [LLM Inference Handbook](https://handbook.modular.com/)

#### Deep dive

##### How it works
**Why bandwidth limits decode.** To produce one token for one request, the GPU reads every weight once and does relatively little arithmetic per byte. So the ceiling is bandwidth ÷ model bytes.

**Batching** changes this: the same weight read serves many requests, so total throughput rises until compute or memory runs out.

**Amdahl** protects you from wasted effort: if a part is 20% of the time, even making it infinitely fast gives only 1.25×.

Treat these as upper bounds. Real systems reach a fraction of them.

##### Worked example
Your card's memory bandwidth is roughly 600 GB per second. A 7-billion model at 4-bit is about 4 GB.

- Ceiling for one request: 600 / 4 = 150 tokens per second.
- The same model at 16-bit (14 GB) would not fit; spilling to system RAM (roughly 50 GB per second) would cap near 4 tokens per second.

Amdahl: attention is 60% of time, you make it 3× faster: 1 / (0.4 + 0.2) = 1.67×.

##### In code
```python
def ceiling(bandwidth_gb_s, model_gb):
    return bandwidth_gb_s / model_gb
for name, gb in [("7B 16-bit", 14), ("7B 4-bit", 4), ("3B 4-bit", 2)]:
    print(name, round(ceiling(600, gb)), "tok/s at most")
amdahl = lambda p, s: 1 / ((1 - p) + p / s)
print(round(amdahl(0.6, 3), 2), round(amdahl(0.2, 1e9), 2))
```
Check your card's real bandwidth on its specification page and compare your measured speed with the ceiling.

##### When to use it
Before buying hardware or choosing a model: these estimates tell you what is possible in a minute.

##### Common mistakes
- Mixing bits and bytes.
- Forgetting the KV cache and activations.
- Expecting batched throughput formulas to describe one user's speed.

##### Check yourself
1. 300 GB/s and an 6 GB model: ceiling? → *50 tokens per second.*
2. Accelerate 50% of the work 2×: total? → *1.33×.*
3. Why does quantizing speed up decode? → *Fewer bytes to read per token.*

##### Read for this card
- [stas00/ml-engineering: README.md](https://github.com/stas00/ml-engineering/blob/HEAD/inference/README.md): decode is usually memory-bandwidth bound

---

### I-03 Probability, sampling and benchmark statistics
**Covers:** inference 00-04 Probability, Sampling & Benchmark Statistics; inference 04-05 P50, P95, P99 & Variance

**Big idea:** One timing is an anecdote; report the spread.

**P50** (median) is the typical request. **P95** means 95% were at least this fast. **P99** is the bad-day experience. Latency has a long right tail, so the mean misleads. To benchmark fairly: **warm up** first (the first runs compile and load), fix prompt and output lengths, repeat many times, change one thing at a time, and record versions. You cannot estimate P99 from 20 requests. Sampling settings (E-07) change output length, so fix them too.

**Math in plain words:** 100 requests sorted by time: P95 is roughly the 95th value.

**Check:** P50 is stable, P99 doubled. What does it suggest? → *A few requests hit something slow: queueing, very long prompts or preemption.*

> **Build this:** "Latency hose". Dots rain into a histogram; percentile markers move; inject slow requests and watch mean versus P99.

**Free sources:** [OpenIntro Statistics](https://www.openintro.org/book/os/); [Google SRE books](https://sre.google/books/)

#### Deep dive

##### How it works
A **percentile** is the value below which that share of observations fall. Sort 100 latencies; the 95th is P95.

Tail latency matters because one user action often triggers several model calls. If each call has a 5% chance of being slow, a task with 5 calls has about a 23% chance of hitting at least one slow call.

A benchmark plan: fixed hardware state (nothing else using the GPU), warm-up runs discarded, fixed prompt set, fixed maximum output, temperature 0 where possible, several repeats, and a written record of versions.

To compare A and B, **alternate** them rather than running all of A then all of B, so that heat or background load affects both.

##### Worked example
Times in ms: 210, 205, 198, 202, 1,900, 207, 201, 199, 204, 206.

- Mean: 373. Median: 204.5.
- One outlier moved the mean by 170 ms and the median hardly at all.

With 20 samples, "P99" is just the slowest one. You need several hundred before P99 says much.

##### In code
```python
import numpy as np, time
def bench(fn, warm=3, reps=30):
    for _ in range(warm):
        fn()
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return {p: round(float(np.percentile(times, p)), 3) for p in (50, 95)}
print(bench(lambda: sum(range(100_000))))
print(round(1 - 0.95 ** 5, 2))
```
On a GPU, call `torch.cuda.synchronize()` before reading the clock, or you will time only the launch.

##### When to use it
Every time you claim something is faster.

##### Common mistakes
- Timing the first run, which includes loading and compiling.
- Comparing runs with different output lengths.
- Averaging percentiles from separate runs.

##### Check yourself
1. Which is robust to one huge outlier? → *The median.*
2. Why warm up? → *First runs include one-off costs.*
3. Why alternate A and B? → *So drift affects both equally.*

##### Read for this card
Written from general knowledge.

---

### I-04 Set up your workbench
**Covers:** inference 00-05 Python & PyTorch for Inference; inference 00-07 Linux, SSH & Remote GPU Machines; inference 00-08 CUDA, Drivers, PyTorch & GPU Compatibility; inference 00-09 Lab — Build Your Inference Engineering Setup

**Big idea:** Version mismatches waste more hours than any hard concept.

The chain: GPU → **NVIDIA driver** → **CUDA** runtime → **PyTorch** build → libraries. The driver must be new enough for the CUDA version your PyTorch was built with. Check with `nvidia-smi` and `torch.cuda.is_available()`. Use one virtual environment per project (`uv` or `venv`). Learn a few Linux commands (`cd`, `ls`, `df -h`, `htop`, `tmux`) and **SSH** for rented machines. For inference code use `model.eval()` and `torch.inference_mode()`.

**Lab:** install WSL2 or Linux, driver, Python env, PyTorch with CUDA; run a matrix multiply on the GPU; save the version list to a file.

**In practice:** Let the installer on the PyTorch website give you the exact command, since it selects a matching CUDA build. Usually you do not need to install the full CUDA toolkit just to run PyTorch; the driver plus the PyTorch package is enough. You need the toolkit when compiling custom kernels. Once everything works, save the output of pip freeze so that you can return to a working state.

**Check:** `cuda.is_available()` is False. Two likely causes? → *CPU-only PyTorch build, or driver problem.*

> **Build this:** "Compatibility checklist". Paste `nvidia-smi` and `pip list` output; it highlights mismatches.

**Free sources:** [PyTorch install guide](https://pytorch.org/get-started/locally/); [CUDA documentation](https://docs.nvidia.com/cuda/)

#### Deep dive

##### How it works
Layers depend downward. The **driver** talks to the card. **PyTorch** wheels ship their own CUDA libraries, so for most work you need only a recent driver, not a separate CUDA toolkit. Tools that compile kernels may need the toolkit.

`nvidia-smi` shows the driver version and the **highest** CUDA version that driver supports, which is not the version your PyTorch uses. Check `torch.version.cuda` for that.

On Windows, **WSL2** gives a Linux environment that uses the Windows NVIDIA driver; do not install a Linux display driver inside it.

One environment per project keeps upgrades from breaking other work.

##### Worked example
Symptoms and first guesses:

| Symptom | Likely cause |
|---|---|
| `cuda.is_available()` is False | CPU-only PyTorch build installed |
| "CUDA driver version is insufficient" | driver older than the build needs |
| out of memory at load | model too large or another process holds memory |
| works in one shell, not another | wrong environment active |

##### In code
```python
import platform, sys
try:
    import torch
    info = {"python": sys.version.split()[0], "os": platform.system(),
            "torch": torch.__version__, "cuda_build": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
except ImportError:
    info = {"python": sys.version.split()[0], "torch": None}
print(info)
```
Save this output with every benchmark.

##### When to use it
Once, carefully, at the start. Freeze the versions that work (`pip freeze` or a lock file).

##### Common mistakes
- Upgrading everything at once after something breaks.
- Installing packages into the system Python.
- Filling the disk with model downloads; check the cache folder.

##### Check yourself
1. Which shows the CUDA version PyTorch was built with? → *torch.version.cuda.*
2. cuda not available: first check? → *Whether a CPU-only build was installed.*
3. Why record versions with benchmarks? → *Results change between versions.*

##### Read for this card
Written from general knowledge.

---

### I-05 ⭐ Run your first open model
**Covers:** inference 01-01 Choose & Download an Open Model; inference 01-02 Load, Tokenize & Inspect the Model; inference 01-03 Generate & Stream Your First Tokens; inference 01-04 Watch GPU Memory, Utilization & Power

**Big idea:** Choose by licence, size and your task, then watch the GPU while it runs.

On a model page check: **licence**, parameter count, context length, available formats (safetensors, GGUF), chat template. For 8 GB start with a model of about 4B in 4-bit. Load it, print the layer structure and parameter count, tokenize a sentence in English and one in Bahasa Indonesia and compare token counts. **Stream** tokens so the user sees text immediately. In another terminal run `nvidia-smi -l 1`: note memory used, utilisation and power. "100% utilisation" only means the GPU was busy, not that it was efficient.

**In practice:** Keep a small notes table as you try models: name, size on disk, memory used, tokens per second, and how it did on five questions of your own. After three models you will have a feel for the trade-off that no article can give. Watch for a sudden large drop in speed: it often means part of the model moved to CPU because the GPU was full.

**Check:** Why might the same meaning cost more tokens in one language? → *The tokenizer learned fewer common pieces for it, so words split more.*

> **Build this:** "Token splitter". Type text; see coloured tokens, IDs and count, comparing two languages.

**Free sources:** [Ollama library](https://ollama.com/library); [Hugging Face LLM course](https://huggingface.co/learn/llm-course)

#### Deep dive

##### How it works
Loading a model means reading the config (to build the structure), the tokenizer files, and the weights. **safetensors** stores raw arrays without running code, unlike old pickle files. **GGUF** packs weights and settings in one file for llama.cpp and Ollama.

Instruction models expect their **chat template**. Base models simply continue text, which is why a base model "ignores" your question.

Token counts differ by language. Text in Bahasa Indonesia often needs more tokens than the same meaning in English, which costs more time and context.

##### Worked example
Budget for a 4-billion model at 4-bit: weights about 2.5 GB; KV cache for 4,000 tokens well under 1 GB; runtime overhead around 0.5 to 1 GB. That fits in 8 GB with room for a longer context.

At 40 tokens per second, a 200-token answer takes 5 s. Streaming shows the first words in under a second, which **feels** far faster.

##### In code
```python
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, device_map="auto")
ids = tok.apply_chat_template([{"role": "user", "content": "Explain OTP in one sentence."}],
                              add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
model.generate(**ids, max_new_tokens=60, streamer=TextStreamer(tok, skip_prompt=True))
for text in ("How do I block my card?", "Bagaimana cara memblokir kartu saya?"):
    print(len(tok.encode(text)), text)
```
This needs a model download of about 1 GB on first run. It is the smallest useful end-to-end check of your setup.

##### When to use it
Before any serving work: confirm the model runs, and look at its answers in your languages.

##### Common mistakes
- Skipping the chat template.
- Choosing by leaderboard without trying your own inputs.
- Ignoring the licence.

##### Check yourself
1. Why prefer safetensors? → *Loading it does not execute code.*
2. A model continues your question instead of answering: why? → *It is a base model or the template is missing.*
3. What should you watch in a second terminal? → *GPU memory, utilisation and power.*

##### Read for this card
- [stas00/ml-engineering: README.md](https://github.com/stas00/ml-engineering/blob/HEAD/inference/README.md): prefill and decode behaviour seen in latency

---

### I-06 Serve it over HTTP, reproducibly
**Covers:** inference 01-05 Serve the Model Over HTTP; inference 01-06 Lab — Build a Reproducible GPU Inference Server

**Big idea:** A server turns a script into something other programs can rely on.

Serving engines offer an **OpenAI-compatible API**, so client code barely changes between them. Load the model **once** at startup, not per request. Support streaming, set timeouts and a maximum output length, expose `/health` and metrics, and limit request size. Pin versions and the exact model revision in a Docker file or lock file.

**Lab:** serve a small model with Ollama or llama.cpp first, then try vLLM; write a client that sends 20 requests and saves timings to CSV.

**Check:** Why pin the model revision? → *The same name can point to updated weights later.*

> **Build this:** "Request lanes". Requests animate from clients through the server to the GPU, showing waiting and streaming.

**Free sources:** [vLLM documentation](https://docs.vllm.ai/en/latest/); [llama.cpp](https://github.com/ggml-org/llama.cpp); [Ollama](https://ollama.com)

#### Deep dive

##### How it works
The server holds the model in memory and accepts HTTP requests. The **OpenAI-compatible** shape (`/v1/chat/completions` with a list of messages) is a shared convention, so you can swap engines by changing the base URL.

**Streaming** sends tokens as server-sent events: lines starting with `data:`.

Protect the server: cap prompt and output length, limit concurrent requests, set timeouts, and require a key if anything beyond your own machine can reach it. vLLM publishes Prometheus-style metrics at `/metrics`.

**Reproducibility** means pinning the engine version, model revision (commit hash), and launch flags.

##### Worked example
A client measures for each request: send time, first chunk time, last chunk time, token count.

TTFT = first − send. TPOT = (last − first) / (tokens − 1). From 0.0, 0.35 and 2.35 s with 101 tokens: TTFT 350 ms, TPOT 20 ms, so 50 tokens per second.

##### In code
```python
import json, time, urllib.request
def ask(prompt, base="http://localhost:11434/v1", model="qwen2.5:0.5b"):
    body = {"model": model, "stream": True, "max_tokens": 80,
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    start, first, chunks = time.perf_counter(), None, 0
    with urllib.request.urlopen(req, timeout=60) as resp:
        for line in resp:
            if line.startswith(b"data: ") and b"[DONE]" not in line:
                first = first or time.perf_counter()
                chunks += 1
    return {"ttft_s": round(first - start, 3), "total_s": round(time.perf_counter() - start, 3), "chunks": chunks}
print(ask("Name three payment fraud types."))
```
It assumes a local server such as Ollama is already running. A chunk is usually, but not always, one token.

##### When to use it
As soon as a second program needs the model.

##### Common mistakes
- Exposing the server to a network with no authentication.
- Loading the model inside the request handler.
- No output limit, so one request runs for minutes.

##### Check yourself
1. Why the OpenAI-compatible shape? → *Client code stays the same across engines.*
2. Where does vLLM expose metrics? → *The /metrics endpoint.*
3. What pins a model exactly? → *Its revision hash.*

##### Read for this card
- [vllm-project/vllm: metrics.md](https://github.com/vllm-project/vllm/blob/HEAD/docs/usage/metrics.md): a metrics endpoint on the OpenAI-compatible server

---

### I-07 Trace the forward pass and write the generation loop
**Covers:** inference 02-01 Trace the Transformer Forward Pass; inference 02-02 Q, K, V & Causal Attention During Inference; inference 02-05 Build a Tiny Autoregressive Generation Loop

**Big idea:** Generation is one forward pass per token in a loop you can write in ten lines.

Attach **hooks** to print each layer's shapes. Then write the loop: tokenize → forward → take the last position's scores → apply temperature → pick a token → append → repeat until end token or limit. **Autoregressive** means each output becomes the next input. During inference there is no backward pass, so no gradients are stored.

```python
for _ in range(max_new):
    logits = model(ids).logits[:, -1, :]
    nxt = logits.argmax(-1, keepdim=True)
    ids = torch.cat([ids, nxt], dim=1)
```

This version recomputes everything each time. That is the problem card I-08 fixes.

**Check:** Which row of the logits do you sample from? → *The last position.*

> **Build this:** "Loop stepper". Step through the four lines with the tensors shown beside each line.

**Free sources:** [nanoGPT](https://github.com/karpathy/nanoGPT); [Transformer Explainer](https://poloclub.github.io/transformer-explainer/)

#### Deep dive

##### How it works
`model(ids)` returns scores for every position. Only the last one predicts the next token. After choosing, the chosen ID is appended and the model runs again.

Stop conditions: the end-of-sequence token, a stop string, or the maximum length. Without a limit a loop can run until memory fails.

**Hooks** are functions PyTorch calls when a layer runs. They are the cleanest way to see shapes or capture activations without editing model code.

`torch.inference_mode()` turns off gradient tracking entirely.

##### Worked example
Prompt of 4 tokens, generate 3. Without a cache the model processes 4, then 5, then 6 tokens: 15 token positions for 3 outputs. With a cache: 4, then 1, then 1: 6 positions. At 1,000 prompt tokens and 500 new ones: about 625,000 against 1,500.

##### In code
```python
import torch, torch.nn as nn
torch.manual_seed(0)
class Tiny(nn.Module):
    def __init__(self, V=20, d=16):
        super().__init__()
        self.emb, self.head = nn.Embedding(V, d), nn.Linear(d, V)
    def forward(self, ids):
        return self.head(self.emb(ids))
model = Tiny().eval()
shapes = []
model.head.register_forward_hook(lambda m, i, o: shapes.append(tuple(o.shape)))
def generate(ids, max_new, eos=0, temperature=0.0):
    with torch.inference_mode():
        for _ in range(max_new):
            logits = model(ids)[:, -1, :]
            if temperature == 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                nxt = torch.multinomial((logits / temperature).softmax(-1), 1)
            ids = torch.cat([ids, nxt], dim=1)
            if nxt.item() == eos:
                break
    return ids
print(generate(torch.tensor([[3, 7]]), 5).tolist(), shapes[:3])
```
The printed shapes grow by one each step: the model is re-reading everything.

##### When to use it
Write it once; it makes every serving concept concrete.

##### Common mistakes
- Using logits from all positions instead of the last.
- Forgetting the end token, so output rambles.
- Leaving dropout on.

##### Check yourself
1. Which logits choose the next token? → *Those of the last position.*
2. Name two stop conditions. → *End token and maximum length.*
3. What do hooks give you? → *A view inside layers without changing code.*

##### Read for this card
Written from general knowledge.

---

### I-08 ⭐ Why generation recomputes work, and building a KV cache
**Covers:** inference 03-01 Why Autoregressive Generation Recomputes Work; inference 03-04 Build a KV Cache

**Big idea:** Cache once, then process only the new token.

Without a cache, step n re-processes n tokens, so total work for N tokens grows like N². Two phases exist. **Prefill** reads the whole prompt in one parallel pass and is limited by compute. **Decode** produces one token at a time and is limited by memory bandwidth. To build the cache: keep each layer's K and V; on each step compute Q, K, V for the new token only, append K and V, attend the new Q over all stored keys. Test that outputs match the no-cache version exactly (with greedy decoding).

**In practice:** You can see this effect on your own machine: time the simple loop from I-07 for 50, 200 and 800 tokens, then enable the cache (use_cache=True in Transformers) and repeat. Plot both. The curves make the idea stick far better than the formula. The cost of the speed-up is memory, which is why long chats eventually fill the card even though the model did not grow.

**Math in plain words:** 100 tokens without a cache: about 1+2+...+100 = 5,050 token-computations. With it: 100.

**Check:** Which phase dominates a very long prompt with a one-word answer? → *Prefill.*

> **Build this:** "Recompute counter". Side-by-side loops with and without cache; work counters diverge dramatically.

**Free sources:** [BentoML LLM handbook](https://bentoml.com/llm); [Stanford CS336](https://cs336.stanford.edu)

#### Deep dive

##### How it works
The cache holds, per layer, two growing arrays of shape (batch, heads, tokens so far, head width). A position counter must advance with it, because the new token's position is the cache length, not zero. Forgetting this is the commonest bug.

With a cache the query is one row and the keys are many, so no causal mask is needed for a single new token: everything in the cache is in the past.

Appending by concatenation copies the whole cache every step. Real implementations reserve space in advance and write into it.

The KV cache makes decode cheap in arithmetic, which is exactly why it then becomes limited by memory reading.

##### Worked example
Keys for a sequence: after prefill of 100 tokens, shape (1, 8, 100, 64). After 3 decode steps: (1, 8, 103, 64). The new query is (1, 8, 1, 64), giving 103 scores per head.

##### In code
```python
import torch
torch.manual_seed(0)
d = 32
x = torch.randn(1, 12, d, dtype=torch.float64)
Wq, Wk, Wv = [torch.randn(d, d, dtype=torch.float64) for _ in range(3)]
def full(x):
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    s = q @ k.transpose(-2, -1) / d ** 0.5
    s = s.masked_fill(torch.triu(torch.ones(x.size(1), x.size(1)), 1).bool(), float("-inf"))
    return s.softmax(-1) @ v
def cached(x, prompt=5):
    out = [full(x[:, :prompt])]
    K, V = x[:, :prompt] @ Wk, x[:, :prompt] @ Wv
    for t in range(prompt, x.size(1)):
        new = x[:, t:t+1]
        K, V = torch.cat([K, new @ Wk], 1), torch.cat([V, new @ Wv], 1)
        out.append(((new @ Wq) @ K.transpose(-2, -1) / d ** 0.5).softmax(-1) @ V)
    return torch.cat(out, 1)
print(torch.allclose(full(x), cached(x)))
```
It prints True: same answers, far less work. This equality test is the one to keep.

##### When to use it
Always on for generation. Build it once to understand memory limits.

##### Common mistakes
- Wrong position index after the prompt.
- Not clearing the cache between requests.
- Expecting bit-identical results with sampling or different batch sizes; compare with greedy and a tolerance.

##### Check yourself
1. Shape of the new query? → *(batch, heads, 1, head width).*
2. Why no mask in single-token decode? → *All cached tokens are in the past.*
3. How do you verify a cache? → *Match the no-cache outputs.*

##### Read for this card
- [rasbt/LLMs-from-scratch: README.md](https://github.com/rasbt/LLMs-from-scratch/blob/HEAD/ch04/03_kv-cache/README.md): building and testing a KV cache
- [stas00/ml-engineering: README.md](https://github.com/stas00/ml-engineering/blob/HEAD/inference/README.md): prefill compute-bound, decode bandwidth-bound

---

### I-09 ⭐ Latency and throughput metrics, SLOs and goodput
**Covers:** inference 04-01 TTFT, TPOT, ITL, E2E & Throughput; inference 04-06 Goodput, SLOs & Failure Rates

**Big idea:** Measure what the user feels and what the server delivers, separately.

| Metric | Meaning |
|---|---|
| **TTFT** | time to first token: queue + prefill |
| **TPOT** | average time per output token after the first |
| **ITL** | gap between consecutive tokens; spikes feel like stutter |
| **E2E** | whole request |
| **Throughput** | tokens per second across all requests |
| **Goodput** | requests per second that met the target and succeeded |

An **SLO** (service level objective) is your promise, such as "P95 TTFT under 1 s". High throughput with many broken promises is not success. Count errors and timeouts.

**In practice:** A chat user mostly feels TTFT and stutter; a nightly batch job only cares about throughput and cost. So decide who the user is before tuning anything. Record all metrics for every request in a CSV file from the start. When you later change a setting, you can show what improved and what got worse, which is the whole job in one table.

**Math in plain words:** E2E ≈ TTFT + TPOT × (output tokens − 1). 0.5 s + 0.02 × 199 ≈ 4.5 s.

**Check:** Bigger batches raise throughput. What usually worsens? → *Per-user latency (TPOT and ITL).*

> **Build this:** "Token timeline". One request drawn as a ruler with TTFT, gaps and E2E labelled; sliders change batch size.

**Free sources:** [LLM Inference Handbook](https://handbook.modular.com/); [Google SRE books](https://sre.google/books/)

#### Deep dive

##### How it works
The metrics map to causes:

- **TTFT** high: long queue or long prompt.
- **TPOT** high: model too big for the bandwidth, or batch very large.
- **ITL spikes**: someone else's prompt being prefilled in the middle of your answer.

End-to-end ≈ TTFT + TPOT × (output tokens − 1).

Per-user speed and total throughput pull against each other: bigger batches raise total tokens per second while each user's tokens arrive more slowly.

An SLO needs a percentile and a window: "95% of requests in each hour get the first token within 1 s".

##### Worked example
100 requests in 10 seconds. 4 failed, 10 had TTFT above 1 s.

- Requests per second: 10.
- Goodput: (100 − 14) / 10 = 8.6 per second, if a success must also meet the target.

One request: TTFT 0.6 s, TPOT 25 ms, 201 tokens: 0.6 + 5.0 = 5.6 s.

##### In code
```python
import numpy as np
def summarise(rows, ttft_slo=1.0, window_s=10):
    ok = [r for r in rows if r["ok"]]
    tpot = [(r["end"] - r["first"]) / (r["tokens"] - 1) for r in ok]
    ttft = [r["first"] - r["start"] for r in ok]
    good = sum(t <= ttft_slo for t in ttft)
    return {"p95_ttft": round(float(np.percentile(ttft, 95)), 2),
            "mean_tpot_ms": round(1000 * float(np.mean(tpot)), 1),
            "tokens_per_s": sum(r["tokens"] for r in ok) / window_s,
            "goodput_rps": good / window_s}
rng = np.random.default_rng(0)
rows = []
for i in range(100):
    start = i * 0.1
    first = start + float(rng.gamma(2, 0.25))
    rows.append({"ok": i % 25 != 0, "start": start, "first": first, "end": first + 200 * 0.02, "tokens": 201})
print(summarise(rows))
```

##### When to use it
Decide the targets before tuning, from what the user experiences.

##### Common mistakes
- Reporting tokens per second without saying per user or total.
- Excluding failed requests from the report.
- Mean latency only.

##### Check yourself
1. Stuttering mid-answer: which metric? → *ITL.*
2. TTFT 1 s, TPOT 50 ms, 101 tokens: E2E? → *6 s.*
3. Does goodput count failures? → *No, only successes within target.*

##### Read for this card
- [stas00/ml-engineering: README.md](https://github.com/stas00/ml-engineering/blob/HEAD/inference/README.md): TTFT, TPOT, ITL and which phase drives each
- [vllm-project/vllm: disagg_prefill.md](https://github.com/vllm-project/vllm/blob/HEAD/docs/features/disagg_prefill.md): prefill inserted during decode raises tail ITL

---

### I-10 Capacity: find the breaking point
**Covers:** inference 05-05 Find Saturation, SLO Failure & OOM Boundaries

**Big idea:** Push load gradually until something breaks, and write down where.

Raise the request rate step by step. Throughput rises, then flattens (**saturation**). Past that, queues grow and latency climbs sharply. Note three limits: where the **SLO** first fails, where throughput stops rising, and where you run **out of memory** (OOM). Operate below the first one with headroom. Test with realistic prompt and answer lengths, because they change everything.

**Math in plain words:** **Little's law**: requests in flight = arrival rate × time each spends. 2 requests/s × 5 s = 10 at once.

**Check:** Arrivals exceed capacity for a long time. What happens to the queue? → *It grows without limit until requests time out.*

> **Build this:** "Load ramp". A dial for requests per second; charts show the knee, the SLO line and an OOM warning.

**Free sources:** [BentoML LLM handbook](https://bentoml.com/llm); [Google SRE books](https://sre.google/books/)

#### Deep dive

##### How it works
Two ways to apply load. **Fixed concurrency**: N users who each send the next request when the last finishes; the system is never flooded. **Fixed arrival rate**: requests arrive whether or not earlier ones finished; this reveals queue growth and is closer to real traffic.

**Little's law** links them: requests in the system = arrival rate × time each spends there.

When arrivals exceed capacity, the queue grows without limit; latency in a longer test is simply worse. So test long enough to see whether it settles.

vLLM prints at start-up how many tokens its cache can hold and an estimated maximum concurrency. Use it as a first guess and then measure. It also has a sweep command for comparing settings.

##### Worked example
Each request takes 4 s and arrives at 5 per second: about 20 in flight. If the cache holds 64,000 tokens and each request uses 2,000, it can hold 32. Margin is fine at 5 per second; at 9 per second you would need 36 and requests would queue or be preempted.

##### In code
```python
import random
def simulate(rate, service=4.0, slots=32, seconds=600, seed=0):
    rng, t, free, waits = random.Random(seed), 0.0, [0.0] * slots, []
    while t < seconds:
        t += rng.expovariate(rate)
        i = min(range(slots), key=free.__getitem__)
        start = max(t, free[i])
        waits.append(start - t)
        free[i] = start + service
    waits.sort()
    return round(waits[int(0.95 * len(waits))], 2)
for rate in (4, 6, 7, 7.8, 9):
    print(rate, "req/s -> p95 wait", simulate(rate), "s")
```
Capacity here is 32 / 4 = 8 per second. Waiting is near zero well below it and explodes above it.

##### When to use it
Before launch, and after any change of model, prompt length or hardware.

##### Common mistakes
- Testing for 30 seconds.
- Load generator slower than the server, so you measure the generator.
- Planning to run at 100% of measured capacity.

##### Check yourself
1. 10 req/s, 3 s each: how many in flight? → *30.*
2. What shows saturation? → *Throughput flattens while latency climbs.*
3. Which test reveals queue growth? → *A fixed arrival rate.*

##### Read for this card
- [vllm-project/vllm: sweeps.md](https://github.com/vllm-project/vllm/blob/HEAD/docs/benchmarking/sweeps.md): running the same benchmark across configurations
- [vllm-project/vllm: parallelism_scaling.md](https://github.com/vllm-project/vllm/blob/HEAD/docs/serving/parallelism_scaling.md): the engine logs its KV cache size and estimated maximum concurrency

---

### I-11 Continuous batching and paged attention
**Covers:** inference 07-03 Continuous Batching; inference 08-03 PagedAttention

**Big idea:** Let requests join and leave the batch at every step.

GPUs are efficient when processing several requests together. **Static batching** waits for the longest answer before admitting anyone new. **Continuous batching** swaps finished requests out and new ones in after each token step, keeping the GPU busy. It needs flexible memory, which PagedAttention supplies (E-13). When memory runs out, the engine may **preempt** a request: pause it and swap or recompute it later.

**In practice:** You get continuous batching for free by using a serving engine such as vLLM, so your job is mostly to see its effect. Send 1, 4, 16 and 64 requests at once and record tokens per second and time per token. Total speed rises a lot while each user slows a little. Where the curve flattens is the capacity of your setup.

**Check:** One request needs 500 tokens, three need 10. Who suffers under static batching? → *The three short ones, and the GPU slots sit idle.*

> **Build this:** "Bus seats". Passengers board and leave at every stop (continuous) versus only when the whole bus empties (static).

**Free sources:** [vLLM documentation](https://docs.vllm.ai/en/latest/); [PagedAttention paper](https://arxiv.org/abs/2309.06180); [Orca (OSDI 2022)](https://www.usenix.org/conference/osdi22/presentation/yu)

#### Deep dive

##### How it works
Each engine step is one forward pass for the current batch. The scheduler runs between steps, so it can:

1. remove requests that finished,
2. admit waiting ones if cache blocks are free,
3. mix new prefills with ongoing decodes,
4. **preempt** if blocks run out: drop a request's blocks and recompute or restore them later.

The gain is largest when output lengths vary a lot, which is normal for chat.

Settings that matter most are the maximum number of sequences and the maximum tokens per step. Larger raises throughput and raises per-token latency.

##### Worked example
4 slots, request lengths (in steps) 2, 10, 3, 2, 4, 3.

- Static: batch one is [2, 10, 3, 2] and takes 10 steps; batch two [4, 3] takes 4. Total 14.
- Continuous: when the 2s finish at step 2, the 4 and 3 start. Everything completes at step 10.

##### In code
```python
def static(lengths, slots):
    return sum(max(lengths[i:i+slots]) for i in range(0, len(lengths), slots))
def continuous(lengths, slots):
    queue, running, steps = list(lengths), [], 0
    while queue or running:
        while queue and len(running) < slots:
            running.append(queue.pop(0))
        steps += 1
        running = [n - 1 for n in running if n > 1]
    return steps
jobs = [2, 10, 3, 2, 4, 3]
print(static(jobs, 4), continuous(jobs, 4))
```
It prints 14 and 10.

##### When to use it
It is built into modern engines. You tune it, you do not build it.

##### Common mistakes
- Benchmarking with identical lengths, which hides the benefit.
- Maximising batch size and breaking the per-token target.
- Not watching preemption counts; frequent preemption means the cache is too small.

##### Check yourself
1. What can change between steps? → *Which requests are in the batch.*
2. What enables it for memory? → *Block-based cache.*
3. Frequent preemption means? → *Not enough KV cache for the load.*

##### Read for this card
- [vllm-project/vllm: paged_attention.md](https://github.com/vllm-project/vllm/blob/HEAD/docs/design/paged_attention.md): block-based cache that continuous batching relies on (marked historical)
- [vllm-project/vllm: disagg_prefill.md](https://github.com/vllm-project/vllm/blob/HEAD/docs/features/disagg_prefill.md): interaction of prefill and decode in one engine

---

### I-12 Chunked prefill and prefix caching
**Covers:** inference 10-02 Chunked Prefill & Choosing the Chunk Size; inference 10-05 Automatic Prefix Caching; inference 10-07 RadixAttention, Eviction & Cache Churn

**Big idea:** Do not let one long prompt freeze everyone, and never read the same beginning twice.

**Chunked prefill** cuts a long prompt into pieces and mixes them with others' decode steps. Small chunks: smoother output for others, slower first token for the long one. Large: the reverse. **Prefix caching** reuses the KV blocks of an identical beginning, such as a shared system prompt. **RadixAttention** (SGLang) organises cached prefixes as a tree and evicts the least recently used branches. **Churn** is constant eviction that destroys the benefit. Practical tip: put stable text first and changing text (time, user input) last.

**Check:** You put the current timestamp at the top of the system prompt. Effect? → *Every request has a different prefix, so the cache never hits.*

> **Build this:** "Prefix tree". Prompts arrive and merge into a tree; shared branches glow; old ones fade when memory fills.

**Free sources:** [SGLang paper](https://arxiv.org/abs/2312.07104); [Sarathi-Serve (chunked prefill)](https://arxiv.org/abs/2403.02310); [LLM Inference Handbook](https://handbook.modular.com/)

#### Deep dive

##### How it works
Without chunking, a 20,000-token prompt occupies a whole step for a long time, and every ongoing answer pauses. Chunking caps the work per step, so decodes continue between pieces.

The right chunk size depends on the model, hardware and traffic; the vLLM docs note it is hard to choose in practice. Measure.

Prefix caching works at block level: a request reuses the longest run of identical blocks from the start. **Hit rate** = reused prompt tokens ÷ all prompt tokens. Eviction of least recently used blocks frees space.

##### Worked example
A 20,000-token prompt at 4,000 tokens per second would block others for 5 s. In chunks of 1,000 tokens, each step's prefill lasts about 0.25 s: others' gaps drop from 5 s to about 0.25 s.

Hit rate: 2,000 shared tokens out of an average 2,400-token prompt, warm cache: about 83%, so prefill work falls to one sixth.

##### In code
```python
def stall(prompt_tokens, tps=4000, chunk=None):
    piece = prompt_tokens if chunk is None else min(chunk, prompt_tokens)
    return piece / tps
for chunk in (None, 4000, 1000, 250):
    print(chunk, stall(20_000, chunk=chunk), "s pause for others")
def hit_rate(shared, own, requests):
    total = requests * (shared + own)
    return (requests - 1) * shared / total
print(round(hit_rate(2000, 400, 50), 3))
```

##### When to use it
Prefix caching: any shared system prompt, few-shot examples or repeated document. Chunked prefill: mixed long and short requests.

##### Common mistakes
- Putting the date or a request ID at the start of the prompt.
- Tiny chunks that add overhead and slow the long request badly.
- Assuming a hit without checking the metric.

##### Check yourself
1. What must match for reuse? → *The text from the very beginning, block by block.*
2. Smaller chunks help whom? → *Other users' ongoing answers.*
3. What is churn? → *Entries evicted before they can be reused.*

##### Read for this card
- [vllm-project/vllm: prefix_caching.md](https://github.com/vllm-project/vllm/blob/HEAD/docs/design/prefix_caching.md): hash-based reuse of prefix blocks
- [vllm-project/vllm: disagg_prefill.md](https://github.com/vllm-project/vllm/blob/HEAD/docs/features/disagg_prefill.md): chunked prefill controls tail latency but the right chunk size is hard to pick

---

### I-13 ⭐ Quantization in practice
**Covers:** inference 11-02 BF16, FP8, INT8 & 4-Bit Inference; inference 11-03 AWQ, GPTQ & SmoothQuant; inference 11-05 KV Cache Quantization

**Big idea:** Fewer bits means less memory and faster reads; the skill is knowing what quality you lost.

**BF16** (16-bit) is the normal baseline. **INT8** and **4-bit** store integers plus **scale** factors. **FP8** is 8-bit floating point and needs newer GPUs than yours. **GPTQ** and **AWQ** are 4-bit weight methods that use a small **calibration** sample to protect what matters; AWQ protects weights tied to large activations. **SmoothQuant** shifts difficulty from activations to weights so both can be 8-bit. **GGUF** formats such as Q4_K_M are the llama.cpp equivalents. The **KV cache** can also be quantized (8-bit is usually gentle) to fit longer context.

**In practice:** On your card, 4-bit is usually the difference between running a model and not running it. Start with a popular ready-made 4-bit version rather than quantizing yourself. Then compare it with a higher precision on your own test set, if the higher one fits or on a free notebook. Pay attention to numbers, code and non-English text, where small quality losses often show first.

**Math in plain words:** value ≈ scale × (integer − zero point). With scale 0.02, stored 37 means about 0.74. 4 bits give only 16 levels, so scales are set per small group.

**Check:** Your average score is unchanged after 4-bit. Done? → *Not yet. Check hard cases and long inputs separately.*

> **Build this:** "Bit crusher". A weight histogram snaps to fewer levels as bits drop; error and memory shown.

**Free sources:** [GPTQ paper](https://arxiv.org/abs/2210.17323); [AWQ paper](https://arxiv.org/abs/2306.00978); [SmoothQuant paper](https://arxiv.org/abs/2211.10438); [KVQuant paper](https://arxiv.org/abs/2401.18079)

#### Deep dive

##### How it works
A group of weights is divided by a **scale** and rounded to a small integer; at use time it is multiplied back. Smaller groups give better accuracy and slightly more overhead.

The llama.cpp flow has two steps: convert the original model to GGUF in high precision, then quantize. Its documentation measures loss with perplexity or KL divergence and offers an **importance matrix** built from sample text to protect the weights that matter.

What breaks first at low precision: exact numbers, rare words, less-used languages, long reasoning and strict formats. A casual chat will not show it.

##### Worked example
7 billion weights: BF16 14 GB; 8-bit 7 GB; Q4 with scales about 4.1 to 4.4 GB; Q2 about 2.5 GB.

A comparison on your own 100 questions: 16-bit 84 right, 8-bit 84, Q4 81, Q2 62. Q4 loses a little, Q2 is unusable. Check Indonesian questions as their own slice.

##### In code
```python
import numpy as np
rng = np.random.default_rng(0)
w = rng.normal(0, 0.02, 4096).astype("float32")
w[::500] *= 15
def quantize(w, bits, group):
    out = np.empty_like(w)
    top = 2 ** (bits - 1) - 1
    for i in range(0, len(w), group):
        g = w[i:i+group]
        scale = np.abs(g).max() / top
        out[i:i+group] = np.round(g / scale) * scale
    return out
for group in (4096, 256, 32):
    err = np.linalg.norm(w - quantize(w, 4, group)) / np.linalg.norm(w)
    print(group, round(float(err), 3))
```
A few large outliers ruin one global scale; small groups contain the damage. That is the idea behind block-wise formats.

##### When to use it
Default for local models. Start with a 4-bit variant of good reputation, compare against 8-bit on your tasks, and move up if needed.

##### Common mistakes
- Judging by file size alone.
- Quantizing an already quantized model.
- Trusting a random community file without checking its source.

##### Check yourself
1. What stores the range of a weight group? → *A scale factor.*
2. Why does a calibration sample help? → *It shows which weights matter most in use.*
3. What should you compare before and after? → *Scores on your own evaluation set.*

##### Read for this card
- [artidoro/qlora: README.md](https://github.com/artidoro/qlora/blob/HEAD/README.md): NF4 4-bit format
- [ggml-org/llama.cpp: README.md](https://github.com/ggml-org/llama.cpp/blob/HEAD/tools/quantize/README.md): converting to GGUF and measuring accuracy loss, with an importance matrix

---

### I-14 Profiling and the roofline model
**Covers:** inference 12-03 Nsight Systems; inference 12-04 Nsight Compute; inference 12-07 Compute-Bound vs Memory-Bound & the Roofline Model

**Big idea:** Measure where time goes before changing anything.

**Nsight Systems** shows the timeline: CPU work, GPU kernels, copies and gaps. **Nsight Compute** zooms into one kernel. Start with `torch.profiler`, which is enough for most cases. The **roofline** model: a task is **compute-bound** if it does lots of arithmetic per byte fetched, **memory-bound** if little. Speed ≤ the smaller of peak compute and (arithmetic per byte × bandwidth). Prefill tends to be compute-bound, single-request decode memory-bound.

**Math in plain words:** a kitchen. Either the chef is too slow (compute) or ingredients arrive too slowly (memory). A faster chef does not help the second case.

**Check:** A kernel does 1 operation per byte on a GPU with 600 GB/s and 20,000 GFLOPS peak. Limit? → *About 600 GFLOPS: memory-bound.*

> **Build this:** "Roofline plot". Drag a kernel dot along arithmetic intensity; it hits the slanted or the flat roof.

**Free sources:** [How To Scale Your Model: rooflines](https://jax-ml.github.io/scaling-book/roofline); [PyTorch profiling tutorial](https://github.com/Quentin-Anthony/torch-profiling-tutorial); [Nsight Systems](https://developer.nvidia.com/nsight-systems)

#### Deep dive

##### How it works
**Profile** first: `torch.profiler` lists time per operation. Nsight Systems shows the timeline and, often more usefully, the **gaps** when the GPU waits for the CPU.

The **roofline**: plot arithmetic per byte on the x-axis and achievable speed on the y-axis. It rises with bandwidth, then flattens at peak compute. The corner is where the two limits meet.

Left of the corner (memory-bound): reduce bytes (quantize, batch, reuse). Right of it (compute-bound): use better kernels or faster arithmetic.

GPU work runs asynchronously, so naive timers measure launches. Use the profiler or synchronise.

##### Worked example
Take peak 100 teraFLOP/s and bandwidth 600 GB/s. The corner is 100×10¹² / 600×10⁹ ≈ 170 operations per byte.

Single-request decode with 16-bit weights does about 2 operations per 2 bytes ≈ 1 per byte: far left, so at most 600 GFLOP/s, under 1% of peak. With a batch of 32, about 32 per byte: still memory-bound but 32 times better.

##### In code
```python
def roofline(ops_per_byte, peak_tflops=100, bw_gbs=600):
    return min(peak_tflops, ops_per_byte * bw_gbs / 1000)
for name, x in [("decode batch 1", 1), ("decode batch 32", 32), ("large matmul", 500)]:
    print(name, round(roofline(x), 1), "TFLOP/s")
```
The peak figure here is an illustration; use your card's specification.

##### When to use it
Before optimising anything. A profile often shows the cost is somewhere you did not suspect, such as tokenisation or copies.

##### Common mistakes
- Optimising an operation that is 3% of time.
- Profiling only the first step.
- Reading "100% utilisation" as efficient.

##### Check yourself
1. Gaps in the GPU timeline suggest? → *The CPU or data is the holdup.*
2. Memory-bound: what helps? → *Moving fewer bytes or doing more work per byte.*
3. Batching raises which quantity? → *Arithmetic per byte fetched.*

##### Read for this card
- [stas00/ml-engineering: README.md](https://github.com/stas00/ml-engineering/blob/HEAD/inference/README.md): prefill compute-bound and decode bandwidth-bound

---

### I-15 Kernels: Triton and FlashAttention
**Covers:** inference 13-02 Triton Programming Model; inference 14-02 Tiled Attention & Online Softmax; inference 14-03 FlashAttention

**Big idea:** A kernel is the small program the GPU runs in thousands of copies; Triton lets you write one in Python.

In **Triton** you write code for a **block** of data; the compiler handles the low-level thread details. Start with vector addition, then a fused softmax. **Tiled attention** processes blocks of the score table. The difficulty: softmax needs the maximum and sum of a whole row, which you have not seen yet. **Online softmax** keeps a running maximum and sum and rescales as new blocks arrive. That trick plus tiling is the core of FlashAttention.

**Math in plain words:** scores arrive as [1, 2] then [5]. When 5 appears, multiply the old running sum by e^(2−5) and continue. The final answer equals doing it all at once.

**Check:** What does online softmax avoid? → *Holding the whole row (or score table) in memory.*

> **Build this:** "Tile marcher". A score grid processed tile by tile with running max and sum counters.

**Free sources:** [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/); [GPU MODE lectures](https://github.com/gpu-mode/lectures); [FlashAttention paper](https://arxiv.org/abs/2205.14135)

#### Deep dive

##### How it works
A GPU runs a kernel as many small work groups. Each has a little very fast shared memory. Good kernels load a tile, do as much as possible with it, and write once.

**Triton** lets you write block-level Python: each program instance handles one block index, loads with masks for the edges, and stores.

**Online softmax** processes numbers in chunks. Keep the running maximum m and running sum s of exp(x − m). When a chunk raises the maximum, multiply the old sum by exp(old m − new m) before adding.

##### Worked example
Values [1, 2] then [5].

Chunk 1: m = 2, s = e⁻¹ + e⁰ = 1.368.
Chunk 2: new m = 5. Rescale: s = 1.368 × e⁻³ = 0.0681. Add e⁰: 1.0681.

Direct check: e⁻⁴ + e⁻³ + e⁰ = 0.0183 + 0.0498 + 1 = 1.0681. Same.

##### In code
```python
import numpy as np
def online_softmax_stats(x, block=4):
    m, s = -np.inf, 0.0
    for i in range(0, len(x), block):
        b = x[i:i+block]
        new_m = max(m, b.max())
        s = s * np.exp(m - new_m) + np.exp(b - new_m).sum()
        m = new_m
    return m, s
x = np.random.default_rng(0).normal(0, 5, 1000)
m, s = online_softmax_stats(x)
print(np.isclose(m + np.log(s), x.max() + np.log(np.exp(x - x.max()).sum())))
```
It prints True: the result equals the all-at-once calculation.

##### When to use it
Write your own kernels only after profiling shows a specific operation that libraries handle poorly. For attention, use the built-in fused kernels.

##### Common mistakes
- Expecting a first kernel to beat mature libraries.
- Ignoring edge blocks, giving out-of-bounds reads.
- Too many small transfers.

##### Check yourself
1. What must online softmax keep? → *Running maximum and running sum.*
2. Why tile? → *To reuse data in fast on-chip memory.*
3. When to write a kernel? → *When profiling shows a real unmet hotspot.*

##### Read for this card
Written from general knowledge.

---

### I-16 Compilation: torch.compile and CUDA graphs
**Covers:** inference 15-02 torch.compile & Kernel Fusion; inference 15-04 CUDA Graph Capture & Replay

**Big idea:** Remove overhead between operations.

Run one operation at a time and each reads from and writes to memory, with Python directing traffic. **torch.compile** captures the computation and **fuses** steps into fewer kernels. The first call is slow (compiling); changing shapes can force recompiles. **CUDA graphs** record a sequence of GPU launches once and replay it, cutting CPU launch overhead. That matters in decoding, where each step is tiny. Fixed or bucketed shapes help both.

**In practice:** Try it in one line on your tiny GPT: model = torch.compile(model). Time 20 training steps before and after, ignoring the first few. Sometimes the gain is large, sometimes small, and occasionally something fails to compile. All three outcomes are normal, which is why you measure instead of assuming.

**Check:** Your benchmark's first run is 40× slower. Why? → *Compilation and warm-up; exclude it.*

> **Build this:** "Fuse the trips". Three separate round trips to memory merge into one.

**Free sources:** [torch.compile tutorial](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html); [GPU MODE lectures](https://github.com/gpu-mode/lectures)

#### Deep dive

##### How it works
Python launching thousands of small GPU operations spends noticeable CPU time per step. Two fixes:

**Compile** turns the model code into fewer, fused kernels. Results can be cached on disk and reused while the model, settings, software and GPU stay the same.

**CUDA graphs** capture the launch sequence and replay it. Capture can cover the whole step or only pieces, when some operation cannot be captured.

vLLM exposes this as optimisation levels: less optimisation starts faster, more runs faster. For experiments, use a low level; for long-running servers, the default.

##### Worked example
Start-up 30 s plain, 90 s compiled. Step time 12 ms plain, 9 ms compiled.

Extra 60 s pays back after 60 / 0.003 = 20,000 steps, about 3 minutes of continuous serving. For a script that makes 100 calls, it is a loss.

##### In code
```python
def payback_steps(extra_start_s, plain_ms, compiled_ms):
    return round(extra_start_s / ((plain_ms - compiled_ms) / 1000))
print(payback_steps(60, 12, 9))
def buckets(n, sizes=(64, 128, 256, 512, 1024)):
    return next(s for s in sizes if s >= n)
print([buckets(n) for n in (10, 65, 300, 1000)])
```
**Bucketing** pads lengths to a few fixed sizes, so compiled code is reused instead of rebuilt.

##### When to use it
Servers that run for hours. Skip while developing.

##### Common mistakes
- Timing the compiling call as if it were normal.
- Constantly changing shapes, causing repeated recompiles.
- Rebuilding containers without the compile cache and paying each start.

##### Check yourself
1. What does fusing save? → *Memory round trips and launch overhead.*
2. Why is the first call slow? → *It compiles.*
3. What invalidates the cache? → *Changes in model, settings, software or GPU.*

##### Read for this card
- [vllm-project/vllm: torch_compile.md](https://github.com/vllm-project/vllm/blob/HEAD/docs/design/torch_compile.md): compilation cache and what invalidates it
- [vllm-project/vllm: cuda_graphs.md](https://github.com/vllm-project/vllm/blob/HEAD/docs/design/cuda_graphs.md): piecewise and full graph capture
- [vllm-project/vllm: optimization.md](https://github.com/vllm-project/vllm/blob/HEAD/docs/configuration/optimization.md): optimization levels trading start-up time for speed

---

### I-17 Advanced speculative decoding
**Covers:** inference 16-02 Draft Models, Target Models & Parallel Verification; inference 16-06 Medusa, EAGLE & Multi-Token Prediction

**Big idea:** Get several tokens per expensive pass.

Read E-16 first. A separate draft model needs its own memory, which is tight on 8 GB. **Medusa** adds small extra prediction heads to the target model to guess several future tokens. **EAGLE** drafts using the target's internal features, which tends to raise acceptance. **Acceptance rate** decides the gain.

**Math in plain words:** draft 4 tokens with 70% acceptance each: expected accepted ≈ 0.7 + 0.49 + 0.34 + 0.24 = 1.8, plus the target's own correction or bonus token ≈ 2.8 tokens per pass. Subtract drafting cost.

**Check:** Acceptance drops to 10%. Use speculation? → *No, the overhead outweighs the gain.*

> **Build this:** "Guess and check". Draft tokens appear in grey; the target ticks or crosses them; speed meter responds.

**Free sources:** [Speculative decoding paper](https://arxiv.org/abs/2211.17192); [Medusa paper](https://arxiv.org/abs/2401.10774); [EAGLE paper](https://arxiv.org/abs/2401.15077)

#### Deep dive

##### How it works
All variants share one loop: draft cheaply, verify with the large model in one pass, keep the accepted prefix.

- **Separate draft model:** simple, needs memory and a matching tokenizer.
- **Extra heads (Medusa):** predict several positions ahead at once; heads are trained for that model.
- **Feature-based drafter (EAGLE):** a small network reads the large model's internal state, so it guesses better.
- **Prompt lookup (n-gram):** if the last few tokens appeared before, propose what followed. No extra model.

Under heavy load the server is already busy with useful batched work, and speculation can lower total throughput.

##### Worked example
Prompt lookup on a "rewrite this document" task. The document says "... the customer must report the loss within ...". After generating "the customer must", lookup finds that phrase in the prompt and proposes "report the loss within". All accepted: 4 tokens for one pass.

On a free-form poem, matches are rare and acceptance near zero.

##### In code
```python
def lookup_draft(context, n=2, k=4):
    key = context[-n:]
    for i in range(len(context) - n - 1, -1, -1):
        if context[i:i+n] == key:
            return context[i+n:i+n+k]
    return []
def accept(draft, truth):
    count = 0
    for d, t in zip(draft, truth):
        if d != t:
            break
        count += 1
    return count
context = "the customer must report the loss within one day . rewrite : the customer".split()
draft = lookup_draft(context)
print(draft, accept(draft, "must report the loss".split()))
```

##### When to use it
Editing, summarising with quotes, code changes. Measure acceptance on your own traffic.

##### Common mistakes
- Reporting speed-up from a favourable task only.
- Forgetting the draft model's memory on an 8 GB card.
- Ignoring the effect under concurrency.

##### Check yourself
1. Which method needs no extra model? → *Prompt lookup.*
2. What decides the gain? → *Acceptance rate and drafting cost.*
3. Does verification change the output distribution? → *Not with the correct acceptance rule.*

##### Read for this card
Written from general knowledge.

---

### I-18 Choosing a serving runtime
**Covers:** inference 17-02 vLLM vs SGLang Architecture; inference 17-03 TensorRT-LLM & Hardware-Specific Optimization; inference 17-04 llama.cpp & Edge-Oriented Runtimes

**Big idea:** Pick by hardware and workload, then benchmark with your own traffic.

| Runtime | Good at | Note for you |
|---|---|---|
| **Ollama** | easiest start | ideal for Project 1 |
| **llama.cpp** | GGUF, CPU + GPU split | can spill layers to your 32 GB RAM (slower) |
| **vLLM** | many concurrent users | good for learning serving; keep models small |
| **SGLang** | heavy prefix reuse, structured output | try for agent workloads |
| **TensorRT-LLM** | peak NVIDIA performance | more setup; skip at first |

Features move between projects quickly, so compare current documentation rather than old blog posts.

**Check:** A model is slightly too big for 8 GB and you only need one user. Which runtime? → *llama.cpp (or Ollama) with partial GPU offload.*

> **Build this:** "Runtime picker". Answer hardware and workload questions; get a ranked suggestion with reasons.

**Free sources:** [vLLM documentation](https://docs.vllm.ai/en/latest/); [SGLang documentation](https://docs.sglang.io/); [llama.cpp](https://github.com/ggml-org/llama.cpp)

#### Deep dive

##### How it works
Engines differ in what they optimise. llama.cpp is a lean C++ engine built around GGUF that runs on CPUs, many GPUs, or both. Ollama wraps that style of engine with model download and an API. vLLM and SGLang are built to serve many requests at once with careful cache management.

Choose with four questions: How many users at once? Does the model fit on the GPU? Which format do you have? How much operating effort can you spend?

For one user on 8 GB, simplicity matters more than peak throughput.

##### Worked example
| Case | Choice |
|---|---|
| you alone, chat and RAG | Ollama |
| 14 B model that does not fit | llama.cpp with some layers on CPU |
| 20 teammates, one small model | vLLM |
| long shared agent prompts | SGLang or vLLM with prefix caching |

##### In code
```python
def fits(params_billion, bits, context_gb=1.0, overhead_gb=0.8, vram_gb=8.0):
    need = params_billion * bits / 8 + context_gb + overhead_gb
    return round(need, 1), need <= vram_gb
for size in (3, 7, 14):
    for bits in (16, 4):
        print(size, "B", bits, "bit", fits(size, bits))
```

##### When to use it
Pick one for the project and move on. Keep your client on the OpenAI-compatible API so you can switch.

##### Common mistakes
- Comparing engines using different quantization.
- Choosing by someone else's benchmark.
- Running two engines at once on one small GPU.

##### Check yourself
1. Which engine can split a model between GPU and CPU easily? → *llama.cpp.*
2. Main strength of vLLM? → *Many concurrent requests.*
3. What makes switching easy? → *A common API shape.*

##### Read for this card
- [ggml-org/llama.cpp: README.md](https://github.com/ggml-org/llama.cpp/blob/HEAD/tools/quantize/README.md): GGUF conversion and quantization for llama.cpp
- [vllm-project/vllm: conserving_memory.md](https://github.com/vllm-project/vllm/blob/HEAD/docs/configuration/conserving_memory.md): options when a model does not fit

---

### I-19 Distributed execution
**Covers:** inference 18-03 Tensor Parallelism; inference 18-06 Pipeline Parallelism; inference 18-08 Context Parallelism

**Big idea:** When one GPU is not enough, split the matrix, the layers or the sequence.

**Tensor parallelism:** each GPU holds a slice of each matrix; they exchange results constantly, so fast links are needed. **Pipeline parallelism:** each GPU holds some layers; tokens pass along like an assembly line, and GPUs can idle. **Context parallelism:** split a very long sequence across GPUs, passing keys and values around (**Ring Attention** is one method). **Data parallelism** (copies of the model) is the simplest when the model fits. You can read this without owning two GPUs.

**Check:** Model fits on one GPU but you need more requests per second. Simplest choice? → *Run copies (replicas).*

> **Build this:** "Split screen". The same model cut three ways, with animated messages between GPUs.

**Free sources:** [How To Scale Your Model](https://jax-ml.github.io/scaling-book); [Ring Attention paper](https://arxiv.org/abs/2310.01889); [GPipe paper](https://arxiv.org/abs/1811.06965)

#### Deep dive

##### How it works
The vLLM guidance is a ladder. Model fits on one GPU: do not distribute. Fits on one machine with several: **tensor parallelism**. Needs several machines: tensor parallel inside each, **pipeline parallel** across them.

The reason: tensor parallelism exchanges data at every layer, so it needs the fast links inside a machine; pipeline parallelism passes only one layer's output between stages, which tolerates slower networks.

Tensor parallelism often requires the GPU count to divide the model's head count or width evenly.

##### Worked example
Weights 140 GB, GPUs with 24 GB each (keeping about 20 GB for weights): at least 7 GPUs, in practice 8. With 4 per machine: tensor size 4 and pipeline size 2.

A model that fits one GPU, with more traffic than it can handle: run **copies** behind a load balancer. That is simplest and scales throughput almost linearly.

##### In code
```python
import math
def plan(model_gb, gpu_gb=24, per_node=4, usable=0.85):
    need = math.ceil(model_gb / (gpu_gb * usable))
    if need <= 1:
        return "one GPU"
    tensor = min(per_node, 2 ** math.ceil(math.log2(need)))
    nodes = math.ceil(need / per_node)
    return f"tensor={tensor} pipeline={nodes}"
for gb in (14, 60, 140):
    print(gb, "GB ->", plan(gb))
```

##### When to use it
Only when one GPU truly cannot do the job. On your card, choose a smaller or quantized model.

##### Common mistakes
- Distributing for speed before the single GPU is used well.
- Tensor parallelism across slow networks.
- Forgetting that each extra GPU adds a failure point.

##### Check yourself
1. Model fits one GPU, more users: do what? → *Run copies behind a load balancer.*
2. Which needs faster links? → *Tensor parallelism.*
3. Pipeline parallel splits what? → *Layers.*

##### Read for this card
- [vllm-project/vllm: parallelism_scaling.md](https://github.com/vllm-project/vllm/blob/HEAD/docs/serving/parallelism_scaling.md): choosing single GPU, tensor or pipeline parallel

---

### I-20 Serving mixture-of-experts models
**Covers:** inference 19-01 How MoE Inference Differs From Dense Models; inference 19-03 Expert Parallelism & Expert Placement

**Big idea:** The work per request depends on where the router sends the tokens.

Read E-14 first. A dense model does identical work for every token. A MoE does uneven work: popular experts become hot spots. **Expert parallelism** places different experts on different GPUs, and tokens travel to them (an **all-to-all** exchange), which can dominate the time. **Placement** balances load by copying hot experts.

**In practice:** This explains a common surprise when benchmarking: a MoE model's speed can depend on the content of the requests, because different prompts light up different experts. Use prompts that resemble real traffic. On a single 8 GB card most MoE models are too large, so treat this card as reading knowledge for now.

**Check:** One GPU holding two popular experts is always busy while others wait. Fix? → *Rebalance placement or replicate hot experts.*

> **Build this:** "Hot spots". Heatmap of experts across GPUs; drag experts to balance the load.

**Free sources:** [Switch Transformers paper](https://arxiv.org/abs/2101.03961); [vLLM documentation](https://docs.vllm.ai/en/latest/)

#### Deep dive

##### How it works
With experts spread over GPUs, each MoE layer does: route, send token vectors to the GPUs holding their experts, compute, send results back. That exchange happens at every MoE layer.

Load is uneven because tokens choose. The slowest GPU sets the step time.

Common remedies: capacity limits during training, replicating hot experts, grouping experts so that popular and unpopular share a GPU, and using tensor parallelism for the dense parts while experts are split.

##### Worked example
4 GPUs, one expert each, 1,000 token-expert assignments. Balanced: 250 each. Actual: 550, 200, 150, 100. Step time follows 550, so effective speed is 250/550 = 45% of ideal.

Now also place a copy of the hot expert on the GPU that had only 100, and split its 550 in two: loads become 275, 200, 150 and 375. Efficiency rises from 45% to about 67%.

##### In code
```python
import numpy as np
def efficiency(load):
    return round(float(np.mean(load) / np.max(load)), 2)
print(efficiency([250, 250, 250, 250]))
print(efficiency([550, 200, 150, 100]))
rng = np.random.default_rng(0)
popularity = rng.dirichlet(np.ones(16))
order = np.argsort(popularity)[::-1]
load = np.zeros(4)
for e in order:
    load[load.argmin()] += popularity[e]
print(efficiency(load), efficiency(popularity.reshape(4, 4).sum(1)))
```
Greedy placement by popularity balances far better than assigning experts in index order.

##### When to use it
Relevant when you operate large MoE models. For a single small GPU it is background knowledge.

##### Common mistakes
- Assuming MoE speed on many GPUs from its active parameter count.
- Placing experts without measuring real traffic.
- Ignoring the network in capacity plans.

##### Check yourself
1. What sets step time? → *The most loaded GPU.*
2. What extra communication does expert parallelism need? → *Sending tokens to experts and back.*
3. One remedy for hot experts? → *Replicate them or rebalance placement.*

##### Read for this card
- [rasbt/LLMs-from-scratch: README.md](https://github.com/rasbt/LLMs-from-scratch/blob/HEAD/ch04/07_moe/README.md): routing and shared experts
- [vllm-project/vllm: parallelism_scaling.md](https://github.com/vllm-project/vllm/blob/HEAD/docs/serving/parallelism_scaling.md): parallelism options

---

### I-21 Separate prefill and decode
**Covers:** inference 21-01 Why Separate Prefill and Decode

**Big idea:** Two different jobs, two different worker pools.

Prefill is compute-hungry and bursty; decode is memory-bound and steady. Sharing one GPU, long prompts interrupt ongoing answers. **Disaggregation** runs them on separate machines and ships the KV cache from one to the other. It gives independent scaling and steadier latency, but adds a network transfer and complexity. It is for large deployments.

**In practice:** A simple picture: one person typing a 20-page document into the chat should not make everyone else's answers stutter. Chunked prefill (I-12) reduces that on one machine; disaggregation removes it by giving long prompts their own workers. Choose the simpler fix first and measure whether it is enough.

**Check:** What must travel between the two pools? → *The KV cache.*

> **Build this:** "Two kitchens". Prep cooks (prefill) pass trays (cache) to servers (decode).

**Free sources:** [DistServe paper](https://arxiv.org/abs/2401.09670); [LLM Inference Handbook](https://handbook.modular.com/)

#### Deep dive

##### How it works
Two pools: **prefill** instances build the KV cache, then hand it to **decode** instances that stream the answer. A connector moves the cache over the network or shared storage.

The vLLM documentation gives two reasons: tune first-token time and per-token time separately, and control tail latency between tokens. It states plainly that this **does not improve throughput**, and marks the feature experimental.

Each pool can have its own parallelism and be scaled on its own signal.

##### Worked example
Cache to transfer for a 4,000-token prompt: 32 layers, 8 KV heads, width 128, 2 bytes: about 0.52 GB.

Over a 100 Gbit/s link (12.5 GB/s): about 42 ms. Over 1 Gbit/s: over 4 s, which would be far worse than not splitting.

##### In code
```python
def kv_gb(tokens, layers=32, kv_heads=8, head_dim=128, bytes_each=2):
    return 2 * layers * kv_heads * head_dim * tokens * bytes_each / 1e9
for tokens in (500, 4000, 32000):
    size = kv_gb(tokens)
    print(tokens, round(size, 2), "GB", [round(size / bw * 1000) for bw in (12.5, 0.125)], "ms")
```
The two times are for a fast data-centre link and an ordinary office network.

##### When to use it
Large fleets with long prompts and strict streaming targets. Try chunked prefill first.

##### Common mistakes
- Expecting more total tokens per second.
- Ignoring transfer time.
- Adding this complexity to a single-GPU setup.

##### Check yourself
1. Main benefit? → *Steadier latency and separate tuning.*
2. Raises throughput? → *No.*
3. What must be moved between pools? → *The KV cache.*

##### Read for this card
- [vllm-project/vllm: disagg_prefill.md](https://github.com/vllm-project/vllm/blob/HEAD/docs/features/disagg_prefill.md): reasons for separating the phases, and that it does not raise throughput

---

### I-22 Serving many LoRA adapters
**Covers:** inference 26-02 Multi-LoRA Serving

**Big idea:** One base model in memory, many small personalities.

Because adapters are tiny (R-20), a server can keep one base model and apply a different adapter per request, even within one batch. Adapters are loaded and evicted like a cache. All must share the same base model, and each adds some overhead. Isolation matters: a user must only be able to select adapters they are allowed to use.

**In practice:** A practical case: a company wants one assistant per department, each with its own tone and format. Twenty separate models would need twenty GPUs' worth of memory; one base model with twenty adapters needs about one. You can try it at small scale by training two adapters in Project 2 and serving both from one vLLM server.

**Check:** 20 tasks, 20 adapters, 8 GB card. Why is this possible while 20 merged models is not? → *The base weights are stored once.*

> **Build this:** "Hat rack". One model character swaps hats (adapters) per incoming request.

**Free sources:** [vLLM documentation](https://docs.vllm.ai/en/latest/); [Hugging Face PEFT](https://huggingface.co/docs/peft)

#### Deep dive

##### How it works
The server loads the base once and registers adapters by name. In vLLM, you list them at start-up, and each request names one in its `model` field. Settings cap how many adapters can be active together and the largest rank.

Within a batch, the shared base computation runs once; each request adds its own small low-rank correction.

A router or application decides which adapter a user gets. Check permission there, since the server simply does what the request asks.

##### Worked example
Base 7 billion at 16-bit = 14 GB. A rank-16 adapter is often some tens of MB.

20 tasks as 20 merged models: 280 GB. As one base plus 20 adapters of 50 MB: 15 GB.

##### In code
```python
def memory_gb(base_gb, adapters, adapter_mb, merged=False):
    return base_gb * adapters if merged else base_gb + adapters * adapter_mb / 1000
print(memory_gb(14, 20, 50, merged=True), memory_gb(14, 20, 50))
ALLOWED = {"team_a": {"complaints"}, "team_b": {"kyc-summary"}}
def pick_adapter(team, requested):
    if requested not in ALLOWED.get(team, set()):
        raise PermissionError(f"{team} may not use {requested}")
    return requested
print(pick_adapter("team_a", "complaints"))
try:
    pick_adapter("team_a", "kyc-summary")
except PermissionError as e:
    print(e)
```

##### When to use it
Several related tasks or customers on one base model.

##### Common mistakes
- Adapters trained on a different base or revision.
- Letting the client choose any adapter name.
- Not re-testing all adapters after changing the base.

##### Check yourself
1. What must all adapters share? → *The same base model.*
2. Why is it memory-efficient? → *Only the small matrices are duplicated.*
3. Where do you enforce access? → *In your application or gateway, before the server.*

##### Read for this card
- [vllm-project/vllm: lora.md](https://github.com/vllm-project/vllm/blob/HEAD/docs/features/lora.md): per-request adapters, how they are registered and the limits on number and rank
- [huggingface/peft: lora.md](https://github.com/huggingface/peft/blob/HEAD/docs/source/package_reference/lora.md): low-rank adapter structure

---

# Part 5: System Design

The general engineering underneath any AI product. Cards marked ⭐ are the ones AI apps hit first. Treat the rest as reference.

### S-01 Start with requirements, then estimate
**Covers:** system 01.01 Requirements clarification; system 01.02 Logical system design; system 01.03 Non-functional requirements; system 01.04 System design tradeoffs; system 01.05 Availability, durability, consistency, cost; system 01.06 Back-of-the-envelope capacity planning

**Big idea:** Know what you are building and roughly how big before drawing boxes.

**Functional** requirements are what it does. **Non-functional** ones are how well: speed, scale, **availability** (can I use it now?), **durability** (will my data survive?), **consistency** (does everyone see the same thing?) and cost. You cannot maximise all of them, so say which ones you are giving up. A **logical design** shows the parts and data flow before naming any product.

**In practice:** Try it on your own Project 3 before writing code. Who uses it? How many questions a day? How long may an answer take? What happens if it is wrong? Five short answers will remove many design choices: a tool for ten people needs no autoscaling, while anything that affects a customer needs a human check and a record of what was shown.

**Math in plain words:** 10,000 questions a day ≈ 0.12 per second on average; assume a peak of 10×, about 1.2 per second. 99.9% availability allows about 43 minutes of downtime a month.

**Check:** 1,000 requests a day, 2,000 tokens each. Tokens per month? → *About 60 million.*

> **Build this:** "Napkin calculator". Users, requests and sizes in; requests per second, storage and monthly tokens out.

**Free sources:** [System Design Primer](https://github.com/donnemartin/system-design-primer)

#### Deep dive

##### How it works
Work in this order and write it down.

1. **Users and actions:** who does what?
2. **Numbers:** requests per day, peak rate, size of each item, how long to keep it.
3. **Targets:** latency (with a percentile), availability, how much data loss is acceptable.
4. **Sketch:** data flow first, products later.
5. **Risks:** what breaks first at 10× load?

**Availability** in nines: 99% allows about 3.65 days of downtime a year, 99.9% about 8.8 hours, 99.99% about 53 minutes. Parts in a chain multiply, so three 99.9% parts in a row give about 99.7%. Two copies in parallel improve it.

**Latency** is time per action; **throughput** is actions per unit of time.

##### Worked example
A document assistant for 500 staff: 20 questions each per working day = 10,000 a day. Over 8 hours that is 0.35 per second; assume a peak of 5×: under 2 per second.

Each question: 3,000 input and 400 output tokens. Daily: 30 million input, 4 million output. Stored: 50,000 documents × 20 chunks × about 8 KB each (text and vector) ≈ 8 GB. One database holds that easily.

##### In code
```python
def estimate(users, per_user, hours=8, peak=5, in_tok=3000, out_tok=400):
    daily = users * per_user
    return {"per_day": daily, "peak_rps": round(daily / (hours * 3600) * peak, 2),
            "tokens_in_m": daily * in_tok / 1e6, "tokens_out_m": daily * out_tok / 1e6}
print(estimate(500, 20))
chain = 0.999 ** 3
pair = 1 - (1 - 0.99) ** 2
print(round(chain, 4), round(pair, 4), round((1 - 0.999) * 365 * 24, 1))
```

##### When to use it
Before any design discussion, interview or project. Ten minutes of arithmetic removes most bad ideas.

##### Common mistakes
- Designing for imaginary scale.
- Using average load and ignoring the peak.
- Listing every quality as "high".

##### Check yourself
1. 99.9% availability allows roughly? → *About 8.8 hours down per year.*
2. Two 99% servers in parallel (independent)? → *99.99%.*
3. First thing to estimate? → *Request rate and data size.*

##### Read for this card
- [karanpratapsingh/system-design: README.md](https://github.com/karanpratapsingh/system-design/blob/HEAD/README.md): availability and the "nines" table
- [donnemartin/system-design-primer: README.md](https://github.com/donnemartin/system-design-primer/blob/HEAD/README.md): latency versus throughput

---

### S-02 Keep it as simple as possible
**Covers:** system 01.07 How a server handles many requests; system 01.08 Horizontal vs vertical scaling; system 01.09 Monolith vs microservices; system 01.10 Repository pattern; system 01.11 Extensible data modeling; system 01.12 Cost-aware architecture; system 01.13 When not to add infrastructure

**Big idea:** One good server and one database go a very long way.

A server handles many requests with **processes**, **threads** or **async** (switching away while waiting on the network, which is most of an LLM app). **Vertical** scaling is a bigger machine; **horizontal** is more machines, which requires keeping little state on each. A **monolith** is one deployable app and is the right start; **microservices** buy team independence at the price of network failures. The **repository pattern** hides database code behind an interface, so you can swap storage. Model data so new fields are easy to add, watch cost per request, and add a queue or cache only when a measurement demands it.

**In practice:** A sensible first version of nearly every AI app is one web service, one PostgreSQL database and a model called over HTTP. It is easy to run, debug and explain. Since the service mostly waits for the model, async handling or a few threads serves many users. Note in your README what would force a change, for example a queue once uploads take longer than a few seconds.

**Check:** Your app has 20 users. Kubernetes? → *No.*

> **Build this:** "Grow the system". A traffic slider; components appear only when a bottleneck turns red.

**Free sources:** [System Design Primer](https://github.com/donnemartin/system-design-primer)

#### Deep dive

##### How it works
Much of an LLM application's time is **waiting** for the model or the database. **Async** code lets one process handle many waiting requests. CPU-heavy work (parsing big files, local embeddings) does not benefit and belongs in separate processes or a queue.

**Stateless** app servers keep sessions and files in a database or object store, so any server can answer any request. That is what makes horizontal scaling easy.

A **modular monolith** gives most of the benefit of services: clear internal boundaries, one deployment. Split something out only for a real reason, such as needing a GPU or a different release rhythm.

##### Worked example
A request waits 2 s for the model and uses 20 ms of CPU.

- One synchronous worker: 0.5 requests per second.
- One async process: CPU limit about 50 per second, with about 100 waiting at once.

A hundred times more from the same machine, without any new service.

##### In code
```python
import asyncio, time
async def call_model(i):
    await asyncio.sleep(0.2)
    return i
async def main():
    start = time.perf_counter()
    await asyncio.gather(*(call_model(i) for i in range(50)))
    print("concurrent", round(time.perf_counter() - start, 2), "s")
class Repo:
    def __init__(self): self._items = {}
    def add(self, key, value): self._items[key] = value
    def get(self, key): return self._items.get(key)
asyncio.run(main())
r = Repo(); r.add("q1", "answer"); print(r.get("q1"))
```
Fifty calls of 0.2 s finish in about 0.2 s together. The small `Repo` class is the repository pattern: swap its insides for a database without touching callers.

##### When to use it
Always start here.

##### Common mistakes
- A blocking call inside async code, which freezes every request.
- Keeping chat history in a server's memory, then adding a second server.
- Microservices for a team of one.

##### Check yourself
1. Best fit for waiting on a model API? → *Async.*
2. What must be true to add servers easily? → *They keep no important state.*
3. When to add a cache? → *When measurements show the need.*

##### Read for this card
Written from general knowledge.

---

### S-03 APIs and protocols
**Covers:** system 02.01 API design contracts; system 02.02 Service-to-service communication; system 02.03 HTTP, REST, and gRPC; system 02.04 TCP vs UDP; system 02.08 Event contracts

**Big idea:** An API is a promise about what goes in and what comes out.

A **contract** fixes fields, types, errors and versioning, so clients do not break. **REST** uses HTTP verbs on resources with JSON: easy to debug. **gRPC** uses compact binary messages with a strict schema: efficient between services. **TCP** guarantees ordered delivery; **UDP** just sends, which suits live audio and video. Services talk **synchronously** (wait for the answer) or through **events** (announce and move on). Events need contracts too: add fields, do not rename or remove.

**In practice:** For your project, write the request and response as typed models (Pydantic works well) before the code behind them. Return clear errors: what was wrong and what the caller can do. Put a version in the path, such as /v1/ask. This also helps with language models, because a strict schema on your side catches malformed model output before it reaches anyone else.

**Check:** Which is safer for consumers, adding a field or renaming one? → *Adding.*

> **Build this:** "Contract breaker". Edit a response schema and see which fake clients fail.

**Free sources:** [MDN: HTTP](https://developer.mozilla.org/en-US/docs/Web/HTTP); [gRPC documentation](https://grpc.io/docs/)

#### Deep dive

##### How it works
A contract answers: what may I send, what comes back, how are errors shown, and what may change.

| Method | Meaning | Safe to repeat? |
|---|---|---|
| GET | read | yes |
| PUT | replace | yes |
| DELETE | remove | yes |
| POST | create or act | no, unless you add a key |

Status codes: 2xx success, 4xx the caller's fault (400 bad input, 401 not signed in, 403 not allowed, 429 too many), 5xx the server's fault.

**Compatible changes:** add optional fields. **Breaking:** remove or rename fields, change types or meanings. Publish a new version for those and keep the old one for a while.

For LLM answers, **server-sent events** stream tokens over ordinary HTTP.

##### Worked example
A score endpoint returns `{"score": 0.82, "model": "v3"}`. Adding `"reasons": []` breaks nobody. Renaming `score` to `risk` breaks every client. Changing the range from 0–1 to 0–1000 is the worst kind: nothing errors, and decisions silently go wrong.

##### In code
```python
def check_request(body):
    rules = {"account_id": str, "amount": (int, float)}
    errors = [f"missing {k}" for k in rules if k not in body]
    errors += [f"bad type {k}" for k, t in rules.items() if k in body and not isinstance(body[k], t)]
    if errors:
        return 400, {"errors": errors}
    return 200, {"score": 0.1, "model": "v3"}
print(check_request({"account_id": "A1", "amount": 5}))
print(check_request({"amount": "5"}))
```

##### When to use it
REST with JSON for public and simple internal APIs. gRPC for high-volume calls between your own services. Events when the caller does not need an answer now.

##### Common mistakes
- Returning 200 with an error inside.
- Retrying a POST that creates money movements.
- Undocumented fields that clients start to rely on.

##### Check yourself
1. Safe change to a response? → *Adding an optional field.*
2. 429 means? → *Too many requests; slow down.*
3. How to make a POST safe to retry? → *An idempotency key.*

##### Read for this card
- [donnemartin/system-design-primer: README.md](https://github.com/donnemartin/system-design-primer/blob/HEAD/README.md): communication over HTTP

---

### S-04 Surviving failure and load
**Covers:** system 02.05 API gateway vs load balancer; system 02.06 Load balancers; system 02.07 Consistent-hashing load balancing; system 02.09 Retries, timeouts, and idempotency; system 02.10 Batching; system 02.11 Backpressure; system 02.12 Tail latency; system 02.13 Load shedding

**Big idea:** Things will fail and slow down; decide in advance how to behave.

A **load balancer** spreads requests over servers; an **API gateway** adds authentication, rate limits and routing. **Consistent hashing** sends the same key to the same server, useful for prefix caches. Every network call needs a **timeout**. **Retries** need exponential back-off with random **jitter**, and are only safe when the operation is **idempotent** (doing it twice equals doing it once). **Batching** groups work. **Backpressure** tells callers to slow down; **load shedding** rejects some work to protect the rest. **Tail latency** grows when one request fans out to many services.

**In practice:** Model APIs time out and hit rate limits routinely, so this is daily work in AI apps. Set a timeout on every call, retry a few times with growing pauses, and show a useful message when you give up. Cap the number of agent steps and tokens per request, so one odd input cannot run up a large bill. Test these paths on purpose by switching the model server off.

**Math in plain words:** if each of 20 parallel calls is slow 1% of the time, the whole request is slow about 18% of the time.

**Check:** Why add jitter? → *So clients do not all retry at the same instant.*

> **Build this:** "Retry storm". A server wobbles; compare naive retries with back-off and jitter.

**Free sources:** [AWS Builders' Library](https://builder.aws.com/learn/topics/builders-library); [Google SRE books](https://sre.google/books/)

#### Deep dive

##### How it works
**Timeouts** stop one slow dependency from tying up every worker. **Retries** fix brief failures but multiply load: three layers each retrying three times can turn one request into 27.

**Jitter** matters because clients that failed together would otherwise retry together.

A **circuit breaker** counts failures; after a threshold it "opens" and fails at once, then lets a trial request through later.

**Rate limiting** with a **token bucket**: tokens refill at a steady rate, each request spends one, bursts are allowed up to the bucket size.

When a queue grows beyond use, rejecting with "try later" is kinder than letting everyone time out.

##### Worked example
Back-off base 0.5 s: waits 0.5, 1, 2, 4 s (random within each). Token bucket with rate 5 per second and size 10: an idle user may send 10 at once, then 5 per second.

Fan-out: a request calls 20 services, each slow 1% of the time: 1 − 0.99²⁰ ≈ 18% of requests are slow.

##### In code
```python
import random
def retry(fn, attempts=4, base=0.5, rng=random.Random(0)):
    waits = []
    for n in range(attempts):
        try:
            return fn(), waits
        except TimeoutError:
            waits.append(round(rng.uniform(0, base * 2 ** n), 2))
    raise TimeoutError("gave up")
calls = iter([TimeoutError, TimeoutError, "ok"])
def flaky():
    r = next(calls)
    if r is TimeoutError: raise r
    return r
print(retry(flaky))
class Bucket:
    def __init__(self, rate, size): self.rate, self.size, self.t, self.n = rate, size, 0.0, size
    def allow(self, now):
        self.n = min(self.size, self.n + (now - self.t) * self.rate); self.t = now
        if self.n >= 1:
            self.n -= 1; return True
        return False
b = Bucket(5, 10)
print(sum(b.allow(0.0) for _ in range(25)), sum(b.allow(1.0) for _ in range(25)))
```
(The waits are recorded, not slept, to keep the example instant.)

##### When to use it
Every call that leaves your process, including every model API call.

##### Common mistakes
- No timeout at all.
- Retrying errors that will never succeed, such as bad input.
- Retrying non-idempotent actions.

##### Check yourself
1. Why jitter? → *So clients do not retry in step.*
2. What does an open circuit do? → *Fails fast without calling.*
3. Safe-to-retry word? → *Idempotent.*

##### Read for this card
- [karanpratapsingh/system-design: README.md](https://github.com/karanpratapsingh/system-design/blob/HEAD/README.md): circuit breaker, rate limiting and consistent hashing
- [donnemartin/system-design-primer: README.md](https://github.com/donnemartin/system-design-primer/blob/HEAD/README.md): back pressure

---

### S-05 Relational design and indexing
**Covers:** system 03.01 Relational database design; system 03.02 a key-value store on SQL; system 03.03 Database indexing; system 03.04 B-tree; system 03.05 Query planning

**Big idea:** Store each fact once, and index the questions you ask often.

Tables have **primary keys** and **foreign keys**; **normalisation** avoids duplicated facts. A simple key-value store can be a two-column table. An **index** is a sorted lookup structure, usually a **B-tree**: a wide, shallow tree that finds a row in a few page reads. It speeds reads and slows writes. The **query planner** chooses how to run your SQL; `EXPLAIN ANALYZE` shows the choice. For AI apps PostgreSQL can hold users, documents, logs and vectors together.

**In practice:** A minimal schema for an AI app: users, documents, chunks (with an embedding column if you use pgvector), requests and feedback. The requests table, holding question, retrieved chunk IDs, answer, tokens and latency, is what lets you debug and evaluate later. Add an index when a query is slow and EXPLAIN shows a full scan, not before.

**Math in plain words:** with about 100 children per node, three or four levels reach over a million rows.

**Check:** Index on (user_id, created_at). Does it help a query filtering only by created_at? → *Usually not much.*

> **Build this:** "B-tree walk". Search a key and watch the path; compare rows touched with a full scan.

**Free sources:** [Use The Index, Luke](https://use-the-index-luke.com); [CMU 15-445 database course](https://15445.courses.cs.cmu.edu); [PostgreSQL documentation](https://www.postgresql.org/docs/current/)

#### Deep dive

##### How it works
Without an index, finding rows means reading them all. An index keeps the column values sorted with pointers to the rows, so reads are fast and every write must also update the index.

A **composite index** on (a, b) helps queries filtering on a, or on a and b, but not on b alone, like a phone book sorted by surname then first name.

The planner uses statistics to choose. If a query returns most of a table, scanning is cheaper than using the index.

##### Worked example
10 million rows, about 100 per page: a full scan reads 100,000 pages. A B-tree with a few hundred entries per page is 3 or 4 levels deep, so finding one row costs about 4 page reads. That is thousands of times less.

##### In code
```python
import sqlite3
db = sqlite3.connect(":memory:")
db.execute("create table txn(id integer primary key, account text, day int, amount int)")
db.executemany("insert into txn(account, day, amount) values (?,?,?)",
               [(f"A{i % 1000}", i % 30, i % 500) for i in range(50_000)])
q = "explain query plan select * from txn where account='A7' and day=3"
print(db.execute(q).fetchall()[0][-1])
db.execute("create index ix_acc_day on txn(account, day)")
print(db.execute(q).fetchall()[0][-1])
print(db.execute("explain query plan select * from txn where day=3").fetchall()[0][-1])
```
The plan changes from SCAN to SEARCH with the index, and filtering by `day` alone still scans.

##### When to use it
Index the columns in frequent filters, joins and sorts. Check the plan rather than guessing.

##### Common mistakes
- An index on every column, slowing all writes.
- Wrapping an indexed column in a function, so the index is skipped.
- Testing on 100 rows where everything is fast.

##### Check yourself
1. Index cost? → *Slower writes and more storage.*
2. Index on (a, b) helps a filter on b only? → *Generally no.*
3. Tool to see the plan? → *EXPLAIN.*

##### Read for this card
- [karanpratapsingh/system-design: README.md](https://github.com/karanpratapsingh/system-design/blob/HEAD/README.md): what indexes are and their trade-off

---

### S-06 Transactions, recovery and schema change
**Covers:** system 03.06 Database locking and isolation; system 03.07 MVCC; system 03.08 Database WAL and recovery; system 03.09 Database ticket servers; system 03.10 Relational database scaling; system 03.11 Online indexing; system 03.12 Schema evolution; system 03.13 Soft delete

**Big idea:** Transactions keep data correct when many things happen at once or the power fails.

**Isolation levels** control what concurrent transactions can see; **locks** stop conflicting writes. **MVCC** keeps several row versions so readers do not block writers. The **write-ahead log** records a change before applying it, so a crash can be replayed. A **ticket server** hands out unique IDs. Scale with a better query first, then a bigger machine, read **replicas**, and last **sharding**. Change schemas in steps: add the new column, write both, backfill, switch reads, remove the old. Build indexes without blocking writes. **Soft delete** marks rows as deleted; remember real deletion when privacy requires it.

**Check:** Why log before writing data? → *So unfinished changes can be completed or undone after a crash.*

> **Build this:** "Two tellers". Two transactions update one balance; toggle isolation and see the lost update appear.

**Free sources:** [PostgreSQL documentation](https://www.postgresql.org/docs/current/); [CMU 15-445](https://15445.courses.cs.cmu.edu)

#### Deep dive

##### How it works
A **transaction** is a unit of work: all of it happens or none does. **ACID**: atomic, consistent, isolated, durable.

Weaker isolation allows more concurrency and more surprises. The classic one: two requests each read a balance of 100 and each approve 80. Fixes: lock the row (`SELECT ... FOR UPDATE`), use one conditional update, or use serialisable isolation and retry on conflict.

The **write-ahead log** is why a committed change survives a crash: it is on disk in the log before the data pages are updated.

##### Worked example
Expand-and-contract for renaming `phone` to `msisdn`:
1. Add `msisdn`.
2. Write both.
3. Copy old rows in batches.
4. Read from `msisdn`.
5. Stop writing `phone`, then drop it.

Every step can be rolled back, and there is no downtime.

##### In code
```python
import sqlite3
db = sqlite3.connect(":memory:")
db.execute("create table acct(id text primary key, balance int check (balance >= 0))")
db.execute("insert into acct values ('a', 100), ('b', 0)")
def transfer(amount):
    try:
        with db:
            db.execute("update acct set balance = balance + ? where id='b'", (amount,))
            db.execute("update acct set balance = balance - ? where id='a'", (amount,))
        return "ok"
    except sqlite3.IntegrityError:
        return "rejected"
print(transfer(80), transfer(80))
print(db.execute("select * from acct").fetchall())
```
The second transfer credits b first, then fails on a; the whole transaction is undone, so b stays at 80.

##### When to use it
Any change touching money, counts or several related rows.

##### Common mistakes
- Read, decide in code, then write, without a lock or condition.
- Long transactions that hold locks while calling a slow model.
- One huge backfill that locks the table.

##### Check yourself
1. Atomic means? → *All or nothing.*
2. What is logged first? → *The change, before the data is modified.*
3. First scaling step? → *Improve the query.*

##### Read for this card
- [karanpratapsingh/system-design: README.md](https://github.com/karanpratapsingh/system-design/blob/HEAD/README.md): transactions, their states and ACID

---

### S-07 Choosing NoSQL and partitioning
**Covers:** system 04.01 NoSQL decision boundaries; system 04.02 Document vs key-value stores; system 04.03 Columnar vs wide-column stores; system 04.04 Graph database decision boundary; system 04.05 Sharding and partitioning; system 04.06 Hot partitions; system 04.07 Consistent hashing

**Big idea:** Pick the store that matches how you read the data.

**Key-value:** get by key, very fast. **Document:** flexible JSON records. **Wide-column:** huge write volumes, queried by a partition key. **Columnar:** analytics over few columns of many rows. **Graph:** many-hop relationships, such as fraud rings. **Sharding** splits data across machines by a key. A bad key creates a **hot partition** that takes most traffic. **Consistent hashing** places keys and servers on a ring, so adding a server moves only a small share of keys.

**Math in plain words:** with "key mod N", going from 4 to 5 servers moves about 80% of keys. With a ring, about 20%.

**Check:** Shard chat logs by date. Problem? → *All of today's writes hit one shard.*

> **Build this:** "Hash ring". Add and remove servers; moved keys flash.

**Free sources:** [System Design Primer](https://github.com/donnemartin/system-design-primer); [Amazon Dynamo paper](https://www.allthingsdistributed.com/files/amazon-dynamo-sosp2007.pdf)

#### Deep dive

##### How it works
Choose by access pattern. If you always fetch by one key, key-value fits. If you need joins and transactions, stay relational.

**Sharding** splits rows by a **partition key**. A good key has many values, spreads load evenly and matches your common query. Queries without the key must ask every shard.

Plain `hash(key) % N` moves almost every key when N changes. On a **ring**, each server owns an arc, so adding one only takes keys from its neighbours. **Virtual nodes** (many points per server) even out the arcs.

##### Worked example
Partition key "country" with 80% of users in one country: one shard takes 80%. Key "account_id": even, but "all transactions yesterday" now touches every shard.

Going from 4 to 5 servers: modulo moves about 80% of keys; consistent hashing about 20%.

##### In code
```python
import hashlib, bisect
h = lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16)
def ring(servers, v=200):
    points = sorted((h(f"{s}#{i}"), s) for s in servers for i in range(v))
    hashes = [p[0] for p in points]
    return lambda key: points[bisect.bisect(hashes, h(key)) % len(points)][1]
keys = [f"user{i}" for i in range(20_000)]
old, new = ring("ABCD"), ring("ABCDE")
print(round(sum(old(k) != new(k) for k in keys) / len(keys), 2))
print(round(sum(h(k) % 4 != h(k) % 5 for k in keys) / len(keys), 2))
```
About 0.2 against 0.8.

##### When to use it
Shard only when one machine truly cannot cope; it complicates everything after.

##### Common mistakes
- A time-based key, sending all new writes to one shard.
- Choosing NoSQL to avoid designing a schema.
- Cross-shard joins discovered too late.

##### Check yourself
1. What is a hot partition? → *A shard receiving most of the load.*
2. Ring benefit? → *Few keys move when servers change.*
3. Best store for many-hop relationships? → *A graph database.*

##### Read for this card
- [karanpratapsingh/system-design: README.md](https://github.com/karanpratapsingh/system-design/blob/HEAD/README.md): sharding, partition methods and consistent hashing

---

### S-08 IDs, pagination and Bloom filters
**Covers:** system 04.08 Distributed ID generation; system 04.09 UUID, ObjectId, and Snowflake; system 04.10 Snowflake ID design; system 04.11 Clock skew and ID ordering; system 04.12 Keyset pagination; system 04.13 Bloom filters; system 04.14 Hot and cold storage, archival

**Big idea:** Small building blocks you will reuse everywhere.

A **UUID** is random and needs no coordination; **ObjectId** and **Snowflake** embed time, so they sort roughly by creation. A Snowflake packs timestamp, machine number and counter into 64 bits. Clocks disagree (**skew**), so do not trust ID order for strict sequencing. **Keyset pagination** ("rows after ID 500") stays fast where "skip 1,000,000 rows" does not. A **Bloom filter** is a compact bit array answering "definitely not present" or "maybe present". Keep recent data on fast storage and archive old data cheaply.

**Math in plain words:** about 10 bits per item gives roughly 1% false positives.

**Check:** Can a Bloom filter say "no" wrongly? → *No. It can only say "maybe" wrongly.*

> **Build this:** "Bit board". Add words, watch hashed bits light, then test words and catch a false positive.

**Free sources:** [System Design Primer](https://github.com/donnemartin/system-design-primer); [Use The Index, Luke](https://use-the-index-luke.com)

#### Deep dive

##### How it works
**Snowflake**: 41 bits of milliseconds since a chosen start, 10 bits of machine ID, 12 bits of counter. Each machine creates up to 4,096 IDs per millisecond without asking anyone, and IDs sort roughly by time.

**Keyset pagination** passes the last value seen; the index jumps straight there. Offset pagination reads and throws away all skipped rows, and pages shift when rows are inserted.

**Bloom filter**: k hash functions each set a bit. To test, check those k bits. Any bit unset means definitely absent. All set means maybe: other items may have set them.

##### Worked example
Bloom filter for 1 million items with 1% false positives needs about 9.6 million bits (1.2 MB) and 7 hashes. A plain set of 1 million strings takes tens of MB.

##### In code
```python
import hashlib, time
class Bloom:
    def __init__(self, bits=96_000, k=7): self.bits, self.k, self.a = bits, k, bytearray(bits)
    def _pos(self, item):
        return [int(hashlib.sha256(f"{i}:{item}".encode()).hexdigest(), 16) % self.bits for i in range(self.k)]
    def add(self, item):
        for p in self._pos(item): self.a[p] = 1
    def __contains__(self, item): return all(self.a[p] for p in self._pos(item))
b = Bloom()
for i in range(10_000): b.add(f"seen{i}")
print(all(f"seen{i}" in b for i in range(10_000)))
print(sum(f"new{i}" in b for i in range(10_000)) / 10_000)
ms, machine, seq = int(time.time() * 1000) - 1_700_000_000_000, 5, 1
print((ms << 22) | (machine << 12) | seq)
```
No false negatives (True), and about 1% false positives.

##### When to use it
Bloom filters: skip pointless lookups. Keyset: any long list. Time-ordered IDs: keys that should index well.

##### Common mistakes
- Treating "maybe" as "yes".
- Trusting ID order across machines as exact event order.
- Offset pagination on huge tables.

##### Check yourself
1. Can a Bloom filter say "absent" wrongly? → *No.*
2. Why is deep offset slow? → *Skipped rows are still read.*
3. Why are UUIDs easy to generate? → *No coordination is needed.*

##### Read for this card
Written from general knowledge.

---

### S-09 Caching
**Covers:** system 05.01 Caching layers; system 05.02 Distributed cache design; system 05.03 Cache eviction policies; system 05.04 TTL expiration and cache reapers; system 05.05 Cache concurrency control; system 05.06 Cache availability and database fallback

**Big idea:** Keep a nearby copy of what is expensive to get.

Caches sit in the browser, CDN, application and database. A **distributed cache** such as Redis is shared by all servers. When full, **eviction** removes something, often the least recently used (**LRU**). **TTL** makes entries expire; a background reaper cleans them. When a popular entry expires, many requests may rebuild it at once (**stampede**): let one rebuild while others wait. If the cache dies, the database must survive the flood. In AI apps you can cache embeddings, retrieval results and exact-match answers. Never let one user receive another's cached answer.

**In practice:** Exact-match caching is safe and simple: same model, same prompt, same settings, reuse the answer. 'Semantic' caching, which reuses answers for similar questions, can save more but may return the answer to a subtly different question, so use it with care. Include anything that changes the answer in the cache key, especially the user's permissions and the document version.

**Math in plain words:** 90% hit rate, 5 ms hit, 500 ms miss: average 54.5 ms.

**Check:** Hardest part of caching? → *Knowing when the copy is stale.*

> **Build this:** "Shelf space". Items arrive on a small shelf; choose LRU or LFU and watch hit rate.

**Free sources:** [Redis documentation](https://redis.io/docs/); [AWS Builders' Library](https://builder.aws.com/learn/topics/builders-library)

#### Deep dive

##### How it works
**Cache-aside** (most common): look in the cache; on a miss, read the database, store the result, return it.

- **Write-through:** write cache and database together; fresher, slower writes.
- **Write-back:** write cache now, database later; fast, and data can be lost.

Its known drawbacks: a miss costs three trips, data can go stale (use a TTL or update on write), and a fresh cache node starts empty.

For LLM apps, the cache **key** must include everything that changes the answer: model, prompt version, parameters, the question and the user's permissions.

##### Worked example
Database read 50 ms, cache 2 ms, hit rate 90%: average 0.9×2 + 0.1×52 = 7 ms, and the database sees one tenth of the reads. If the cache restarts empty, database load jumps tenfold at once.

##### In code
```python
from collections import OrderedDict
class TTLCache:
    def __init__(self, size=2, ttl=60):
        self.size, self.ttl, self.data = size, ttl, OrderedDict()
    def get(self, key, now):
        item = self.data.get(key)
        if not item or now - item[1] > self.ttl:
            return None
        self.data.move_to_end(key)
        return item[0]
    def set(self, key, value, now):
        self.data[key] = (value, now); self.data.move_to_end(key)
        if len(self.data) > self.size:
            self.data.popitem(last=False)
def key(model, version, user_group, question):
    return (model, version, user_group, question.strip().lower())
c = TTLCache()
c.set(key("m1", "p3", "staff", "Card limit?"), "A", now=0)
print(c.get(key("m1", "p3", "staff", "card limit?"), now=10), c.get(key("m1", "p3", "vip", "card limit?"), now=10),
      c.get(key("m1", "p3", "staff", "card limit?"), now=100))
```
One hit, a miss for another user group, and a miss after expiry.

##### When to use it
Read-heavy data that may be slightly old.

##### Common mistakes
- A key that omits the user or tenant: a data leak.
- No TTL and no invalidation.
- Caching errors.

##### Check yourself
1. Cache-aside fills the cache when? → *On a miss.*
2. Risk of write-back? → *Losing data not yet written.*
3. Stampede fix? → *One rebuilds while others wait.*

##### Read for this card
- [donnemartin/system-design-primer: README.md](https://github.com/donnemartin/system-design-primer/blob/HEAD/README.md): cache-aside and its drawbacks
- [karanpratapsingh/system-design: README.md](https://github.com/karanpratapsingh/system-design/blob/HEAD/README.md): cache invalidation and eviction policies

---

### S-10 Consistency and replication
**Covers:** system 06.01 Distributed systems foundations; system 06.02 Consistency models; system 06.03 Replication; system 06.04 CAP and PACELC; system 06.05 Clocks and ordering

**Big idea:** Copies make systems survive failure, and copies can disagree.

In a distributed system, messages get delayed or lost and you cannot tell a slow machine from a dead one. **Replication** keeps copies: one leader, several leaders, or none. **Strong** consistency reads the latest write; **eventual** consistency converges later. **CAP:** during a network split, choose consistency or availability. **PACELC** adds: else, choose latency or consistency. Without a shared clock, **logical clocks** track "happened before".

**Math in plain words:** 3 copies, write to 2 (W), read from 2 (R): since W + R > 3, a read overlaps the latest write.

**Check:** Which matters more for a bank balance? → *Consistency.*

> **Build this:** "Split network". Cut the cable between replicas and choose what each side does.

**Free sources:** [Jepsen consistency models](https://jepsen.io/consistency); [MIT 6.5840 distributed systems](https://pdos.csail.mit.edu/6.824/)

#### Deep dive

##### How it works
**Leader–follower:** one node takes writes and copies them on. Reading a follower may show old data (**replication lag**). If the leader dies, a follower is promoted; unreplicated writes can be lost.

**Leaderless with quorums:** write to W of N copies, read from R. If W + R > N, a read overlaps the latest write.

CAP is about behaviour **during a partition**: refuse to answer (consistent) or answer with possibly old data (available). Networks do fail, so you must pick. PACELC adds that even normally, waiting for more copies costs latency.

##### Worked example
N = 3. W = 2, R = 2: overlap guaranteed, tolerates one node down. W = 1, R = 1: fast, may read stale.

A user updates their limit, then reads from a lagging follower and sees the old value. Fix for this: **read your own writes** from the leader for a short time.

##### In code
```python
import itertools
def stale_possible(n, w, r):
    nodes = range(n)
    return any(not (set(a) & set(b)) for a in itertools.combinations(nodes, w)
               for b in itertools.combinations(nodes, r))
for w, r in [(2, 2), (1, 1), (3, 1), (1, 3)]:
    print((w, r), stale_possible(3, w, r), "W+R>N" if w + r > 3 else "")
```
Stale reads are possible only when W + R ≤ N.

##### When to use it
Decide per kind of data: balances and limits need strong consistency; view counts and feeds do not.

##### Common mistakes
- "Pick two of three" taken as a permanent choice.
- Forgetting replication lag in tests on one machine.
- Using wall-clock time to decide which write is newer.

##### Check yourself
1. N=5, W=3: smallest safe R? → *3.*
2. During a partition, CP systems do what? → *Refuse some requests rather than be wrong.*
3. PACELC's "else" trade-off? → *Latency versus consistency.*

##### Read for this card
- [karanpratapsingh/system-design: README.md](https://github.com/karanpratapsingh/system-design/blob/HEAD/README.md): CAP and PACELC
- [donnemartin/system-design-primer: README.md](https://github.com/donnemartin/system-design-primer/blob/HEAD/README.md): availability versus consistency

---

### S-11 Consensus, leaders, locks and discovery
**Covers:** system 06.06 Consensus; system 06.07 Leader election; system 06.08 Distributed locks and leases; system 06.09 Redis Redlock and fencing tokens; system 06.10 Circuit breakers and timeouts; system 06.11 Gossip protocol; system 06.12 Metadata service and node discovery; system 06.13 Distributed hash tables

**Big idea:** Getting machines to agree is hard, so reuse proven tools.

**Consensus** (Raft, Paxos) lets a majority agree despite failures; it powers **leader election**. A **lock with a lease** expires on its own, but a paused holder may wake up and write late; a **fencing token** (an increasing number checked by storage) stops that. The safety of Redis **Redlock** is debated. A **circuit breaker** stops calling a failing service for a while. **Gossip** spreads state by random chatter. A **metadata service** records who holds what; a **distributed hash table** finds data without a central index.

**Check:** 5 nodes. How many failures can consensus survive? → *2.*

> **Build this:** "Raft theatre". Kill the leader and watch a new election.

**Free sources:** [Raft visualisation](https://raft.github.io); [MIT 6.5840](https://pdos.csail.mit.edu/6.824/)

#### Deep dive

##### How it works
Consensus needs a **majority**: 3 nodes survive 1 failure, 5 survive 2. An even number adds no tolerance. Tools such as etcd and ZooKeeper implement it; do not write your own.

The lock problem: A takes a lease, pauses (a long memory cleanup), the lease expires, B takes it, then A wakes and writes. With **fencing**, each grant carries a larger number and storage rejects anything older.

**Service discovery** lets services find each other's current addresses through a registry with health checks.

##### Worked example
A gets token 33 and pauses. B gets token 34 and writes. A wakes and writes with 33: the store has seen 34 and refuses. Without the token, A silently overwrites B.

##### In code
```python
class Store:
    def __init__(self): self.token, self.value = 0, None
    def write(self, token, value):
        if token < self.token:
            return "rejected"
        self.token, self.value = token, value
        return "ok"
s = Store()
print(s.write(34, "B"), s.write(33, "A"), s.value)
majority = lambda n: n // 2 + 1
for n in (3, 4, 5):
    print(n, "needs", majority(n), "tolerates", n - majority(n))
```

##### When to use it
Scheduled jobs that must run once, leader-only tasks. Often a database row lock is enough.

##### Common mistakes
- Trusting a lease without fencing for critical writes.
- Two nodes for "high availability", which cannot form a majority after a split.
- Building consensus yourself.

##### Check yourself
1. Failures tolerated with 5 nodes? → *Two.*
2. What stops a late writer? → *A fencing token checked by storage.*
3. Purpose of a circuit breaker? → *Stop hammering a failing service.*

##### Read for this card
- [karanpratapsingh/system-design: README.md](https://github.com/karanpratapsingh/system-design/blob/HEAD/README.md): circuit breaker

---

### S-12 Storage engines: from a file to a log
**Covers:** system 07.01 Storage engine design constraints; system 07.02 Storage engine tradeoffs; system 07.03 A file-backed dictionary; system 07.04 Custom binary file format; system 07.05 Byte-range indexed object storage; system 07.06 Immutable versioned data files; system 07.07 Log-structured storage; system 07.08 Bitcask storage engine

**Big idea:** Appending is fast; finding things again needs an index.

Disks and SSDs favour sequential access. A **file-backed dictionary** saves a map to disk; a **binary format** adds headers, lengths and checksums so it can be read reliably. With an index of **byte offsets**, you fetch just one slice (safetensors and GGUF files also have headers that describe where tensors sit). **Immutable** files are never edited, only replaced by a new version. A **log-structured** store appends every change. **Bitcask** keeps an in-memory map from key to file position and compacts old entries.

**Check:** Why are immutable files easy to cache? → *Their content never changes.*

> **Build this:** "Append tape". Writes append to a tape; the in-memory pointer jumps; compaction removes dead entries.

**Free sources:** [CMU 15-445](https://15445.courses.cs.cmu.edu)

#### Deep dive

##### How it works
Appending to the end of a file is the fastest write. Updating in place means seeking and risking half-written records.

A readable record format: length, key, value, checksum. The length tells where the next one starts; the checksum detects damage.

**Bitcask:** every write appends; an in-memory dictionary maps key to file offset; reading is one seek. Old versions pile up, so **compaction** rewrites only the newest into a fresh file. Its limit: all keys must fit in memory.

##### Worked example
1 million keys, each updated 10 times, 100-byte values: the log holds about 10 million records (around 1 GB); after compaction about 100 MB. The index in memory, at perhaps 60 to 100 bytes per key, is under 100 MB.

##### In code
```python
import io, struct, zlib
log, index = io.BytesIO(), {}
def put(key, value):
    data = f"{key}\x00{value}".encode()
    log.seek(0, 2); index[key] = log.tell()
    log.write(struct.pack("<II", len(data), zlib.crc32(data)) + data)
def get(key):
    log.seek(index[key])
    length, crc = struct.unpack("<II", log.read(8))
    data = log.read(length)
    assert zlib.crc32(data) == crc, "corrupt"
    return data.split(b"\x00", 1)[1].decode()
put("a", "1"); put("b", "2"); put("a", "3")
print(get("a"), get("b"), log.seek(0, 2), "bytes in log")
live = {k: get(k) for k in index}
log, index = io.BytesIO(), {}
for k, v in live.items(): put(k, v)
print(get("a"), log.seek(0, 2), "bytes after compaction")
```

##### When to use it
Understanding this explains logs, queues, databases and model file formats.

##### Common mistakes
- Assuming a write is durable before it is flushed to disk (`fsync`).
- No checksum, so corruption is silent.
- Never compacting.

##### Check yourself
1. Why append? → *Sequential writes are fast and simple.*
2. What does the offset index give? → *Direct jumps to a record.*
3. Bitcask's main limit? → *Keys must fit in memory.*

##### Read for this card
Written from general knowledge.

---

### S-13 LSM trees
**Covers:** system 07.09 LSM-tree storage engine; system 07.10 Memtable, WAL, and SSTable; system 07.11 LSM read path: Bloom filters and sparse index; system 07.12 Compaction and amplification

**Big idea:** Buffer writes in memory, flush them sorted, and merge later.

A write goes to the **WAL** (for safety) and the **memtable** (sorted, in memory). When full, the memtable becomes an immutable **SSTable** on disk. A read checks memory, then files from newest to oldest, skipping files with a **Bloom filter** and jumping inside them with a **sparse index**. **Compaction** merges files and drops stale values. You trade three "amplifications": extra writes, extra reads, extra space.

**Check:** Which is favoured, LSM or B-tree, for very heavy writes? → *Usually LSM.*

> **Build this:** "Flush and merge". Keys fill a memtable, spill into files, and merge.

**Free sources:** [CMU 15-445](https://15445.courses.cs.cmu.edu)

#### Deep dive

##### How it works
Writes are cheap: log, then memory. Order is created when the memtable is flushed, so each SSTable is sorted and never changes.

Deletes write a **tombstone**, a marker that hides older values until compaction removes both.

Compaction strategies trade costs. **Size-tiered** merges files of similar size: fewer rewrites, more space and reads. **Levelled** keeps non-overlapping files per level: better reads and space, more rewriting.

B-trees update pages in place and favour reads; LSM trees favour heavy writing.

##### Worked example
Memtable 64 MB. 1 GB of writes creates about 16 SSTables. A lookup of a missing key would check all 16, but a Bloom filter with 1% false positives means about 0.16 wasted file reads instead of 16.

##### In code
```python
class LSM:
    def __init__(self, limit=3): self.mem, self.tables, self.limit = {}, [], limit
    def put(self, k, v):
        self.mem[k] = v
        if len(self.mem) >= self.limit:
            self.tables.insert(0, dict(sorted(self.mem.items()))); self.mem = {}
    def get(self, k):
        for t in [self.mem] + self.tables:
            if k in t:
                return t[k]
    def compact(self):
        merged = {}
        for t in reversed(self.tables):
            merged.update(t)
        self.tables = [{k: v for k, v in sorted(merged.items()) if v is not None}]
db = LSM()
for k, v in [("a", 1), ("b", 2), ("c", 3), ("a", 9), ("b", None), ("d", 4)]:
    db.put(k, v)
print(db.get("a"), db.get("b"), len(db.tables))
db.compact()
print(db.tables)
```
`None` acts as the tombstone: after compaction, key b is gone.

##### When to use it
Write-heavy stores: events, metrics, message history. Many databases use it underneath.

##### Common mistakes
- Ignoring compaction cost when planning disk and I/O.
- Expecting deleted data to vanish at once.
- Range scans assumed to be as cheap as in a B-tree.

##### Check yourself
1. Where does a write go first? → *The log and the memtable.*
2. What skips useless files? → *Bloom filters.*
3. What is a tombstone? → *A marker recording a delete.*

##### Read for this card
Written from general knowledge.

---

### S-14 Object storage and durability
**Covers:** system 07.13 Object storage vs database; system 07.14 S3 object storage architecture; system 07.15 Range partitioning vs consistent hashing for storage; system 07.16 Partition manager and map table; system 07.17 Metadata database for object storage; system 07.18 Append-only stream layer; system 07.19 Durability and replication; system 07.20 End-to-end checksums

**Big idea:** Big files go in object storage; facts about them go in a database.

**Object storage** (S3 style) stores whole blobs by name, cheap and durable: datasets and model weights belong there. Inside, a **metadata database** maps names to locations, data is written to an **append-only** layer, and a **partition manager** with a map table decides which server owns which range. **Range** partitioning keeps keys ordered; **hashing** spreads load evenly. Durability comes from **replication** or **erasure coding**, and **checksums** verified end to end catch silent corruption.

**Check:** Where do model weights go, and where the model's version record? → *Object storage; a database or registry.*

> **Build this:** "Find my file". A request travels metadata → partition map → data node; corrupt a block and watch the checksum catch it.

**Free sources:** [AWS Builders' Library](https://builder.aws.com/learn/topics/builders-library); [System Design Primer](https://github.com/donnemartin/system-design-primer)

#### Deep dive

##### How it works
Object storage offers whole-object put, get, list and delete by name. You do not edit the middle of an object; you write a new one. It is slower per request than a disk but very cheap, durable and scalable.

**Replication** stores full copies (3× space). **Erasure coding** splits data into k pieces plus m parity pieces; any k rebuild it, using (k+m)/k space but more computing to repair.

**Checksums** should travel with the data and be verified on upload, in storage and on download.

Good practice: immutable, versioned names (`models/fraud/2026-12-01/…`) and lifecycle rules that move old data to cheaper tiers.

##### Worked example
1 TB of data: 3 copies use 3 TB and survive 2 lost disks. 10+4 erasure coding uses 1.4 TB and survives 4 lost pieces.

##### In code
```python
import hashlib
def xor_parity(parts):
    out = bytearray(len(parts[0]))
    for p in parts:
        for i, b in enumerate(p):
            out[i] ^= b
    return bytes(out)
data = [b"abcd", b"efgh", b"ijkl"]
parity = xor_parity(data)
rebuilt = xor_parity([data[0], data[2], parity])
print(rebuilt, rebuilt == data[1])
print(hashlib.sha256(b"".join(data)).hexdigest()[:16])
```
One parity piece rebuilds any one lost piece: the simplest erasure code.

##### When to use it
Datasets, model weights, logs, backups and uploaded files.

##### Common mistakes
- Storing large blobs inside the relational database.
- Public buckets.
- Assuming durability means backup: a bad delete is replicated too, so keep versions.

##### Check yourself
1. Where do model weights belong? → *Object storage.*
2. Erasure coding's advantage? → *Less space for similar safety.*
3. Why checksums? → *To catch silent corruption.*

##### Read for this card
Written from general knowledge.

---

### S-15 ⭐ Async work, queues and streams
**Covers:** system 08.01 Delegation and async work; system 08.02 Task queue vs event stream; system 08.03 Event bus for product events; system 08.04 Queue lag; system 08.05 Distributed task scheduler; system 08.06 Postgres SKIP LOCKED work queue

**Big idea:** If the user does not need it now, queue it.

Embedding 10,000 documents should not block a web request: reply "accepted", let **workers** do it, report status. A **task queue** hands each job to one worker and removes it when acknowledged. An **event stream** (Kafka) keeps an ordered log that many consumers read at their own pace. An **event bus** broadcasts product events. **Lag** is how far consumers are behind. A **scheduler** runs jobs at set times. In PostgreSQL, `FOR UPDATE SKIP LOCKED` lets workers claim different rows, which is enough for a small project. Jobs can run twice, so make them idempotent.

**In practice:** In Project 1, uploading a document is a natural first queue: save the file, add a job row, return at once, and let a worker chunk and embed it. Give each job a status (waiting, running, done, failed) and a retry count. After a few failures, park it for a human to look at instead of retrying forever. This small pattern covers a surprising amount of production work.

**Check:** Lag keeps rising. Two options? → *Add or speed up workers, or reduce incoming work.*

> **Build this:** "Job belt". Producer and workers with speed sliders; the queue grows and shrinks.

**Free sources:** [Apache Kafka documentation](https://kafka.apache.org/documentation/); [PostgreSQL documentation](https://www.postgresql.org/docs/current/)

#### Deep dive

##### How it works
A producer adds a job and returns at once. A worker takes a job, does it, and **acknowledges**. If the worker dies before acknowledging, the job is given to another. That is **at-least-once** delivery: no loss, possible repeats.

A repeat is harmless if the job is idempotent: use a unique job key and write results with "insert or update", or record finished keys.

After several failures, move a job to a **dead-letter queue** so it stops blocking others and can be inspected.

A queue that only grows means workers are too few. Limit its size and tell callers to retry later.

##### Worked example
Jobs arrive at 20 per second; a worker takes 0.4 s, so 2.5 per second each. You need at least 8; with 10 running at 80% busy there is room for bursts. With 6 workers (15 per second), the backlog grows by 5 per second: 18,000 after an hour.

##### In code
```python
import sqlite3
db = sqlite3.connect(":memory:")
db.execute("create table jobs(key text primary key, status text, tries int default 0)")
def enqueue(key):
    db.execute("insert or ignore into jobs(key, status) values (?, 'queued')", (key,))
def work(handler, max_tries=3):
    row = db.execute("select key, tries from jobs where status='queued' limit 1").fetchone()
    if not row:
        return False
    key, tries = row
    try:
        handler(key); status = "done"
    except Exception:
        status = "dead" if tries + 1 >= max_tries else "queued"
    db.execute("update jobs set status=?, tries=? where key=?", (status, tries + 1, key))
    return True
def embed(key):
    if key == "doc-bad": raise ValueError("cannot parse")
for k in ("doc-1", "doc-bad", "doc-1"):
    enqueue(k)
while work(embed):
    pass
print(db.execute("select key, status, tries from jobs").fetchall())
```
The duplicate was ignored and the bad job ended as `dead` after three tries.

##### When to use it
Anything slow, retryable or bursty: ingestion, email, report generation, batch model calls.

##### Common mistakes
- Assuming exactly-once delivery.
- No dead-letter handling.
- Adding Kafka when a database table would do.

##### Check yourself
1. Queue versus stream? → *A queue hands each job to one worker; a stream keeps a log many can read.*
2. Why idempotent jobs? → *They may run more than once.*
3. Growing lag means? → *Consumers cannot keep up.*

##### Read for this card
- [karanpratapsingh/system-design: README.md](https://github.com/karanpratapsingh/system-design/blob/HEAD/README.md): message queues, producers and consumers
- [donnemartin/system-design-primer: README.md](https://github.com/donnemartin/system-design-primer/blob/HEAD/README.md): back pressure when queues grow

---

### S-16 Workflows, triggers and fan-out
**Covers:** system 08.07 DAG workflow orchestration; system 08.08 Rule engine and trigger framework; system 08.09 Fanout patterns; system 08.10 Flash sale inventory locking

**Big idea:** Chain steps as a graph, and be careful when one event causes many actions.

A **DAG** (directed acyclic graph) lists steps and dependencies with retries: your training and ingestion pipelines are DAGs. A **rule engine** checks conditions on events and fires actions, familiar territory in fraud. **Fan-out** copies one event to many destinations; **fan-in** collects results. A **flash sale** shows the race condition: many buyers, little stock. Use an atomic conditional update or a reservation with expiry.

**Math in plain words:** `UPDATE stock SET n = n - 1 WHERE n > 0` cannot go below zero; read-then-write can.

**Check:** Why must a DAG have no cycles? → *Otherwise there is no valid order and it may never finish.*

> **Build this:** "Workflow graph". Steps light in order; fail one and retry only it.

**Free sources:** [System Design Primer](https://github.com/donnemartin/system-design-primer)

#### Deep dive

##### How it works
A DAG runs a step only when all its parents succeeded. Retrying one step must not redo or double-apply earlier ones, so each writes to a place named by the run.

A **rule** is condition plus action. Rules need versions, priorities, and a **shadow mode** that records what would have happened before they act.

**Fan-out** multiplies load: one event × many subscribers. Make each branch independent so one failure does not block the rest.

For races, let the database decide: `UPDATE stock SET n = n - 1 WHERE item = ? AND n > 0`, then check that a row changed.

##### Worked example
100 units, 10,000 buyers. Read-then-write: many read "1 left" and all succeed, overselling. Conditional update: exactly 100 updates change a row; the other 9,900 get "sold out".

##### In code
```python
from graphlib import TopologicalSorter
dag = {"train": {"features"}, "features": {"ingest"}, "evaluate": {"train"}, "report": {"evaluate", "features"}}
print(list(TopologicalSorter(dag).static_order()))
import sqlite3
db = sqlite3.connect(":memory:")
db.execute("create table stock(n int)"); db.execute("insert into stock values (3)")
sold = sum(db.execute("update stock set n = n - 1 where n > 0").rowcount for _ in range(10))
print(sold, db.execute("select n from stock").fetchone()[0])
```

##### When to use it
DAGs for pipelines with dependencies; rules for decisions that business owners must read and change.

##### Common mistakes
- A cycle hidden in workflow logic.
- Rules added for years and never removed.
- Check-then-act without atomicity.

##### Check yourself
1. What does "acyclic" mean? → *No path returns to an earlier step.*
2. Safe way to sell the last item? → *A conditional atomic update.*
3. What is shadow mode? → *Evaluate and log without acting.*

##### Read for this card
Written from general knowledge.

---

### S-17 ⭐ Keyword search and ranking
**Covers:** system 09.01 Information retrieval system design; system 09.02 Inverted index and posting lists; system 09.03 Boolean and tiered search; system 09.04 TF-IDF relevance scoring; system 09.05 BM25 production ranking; system 09.06 Stop words and champion lists; system 09.13 Vector search and hybrid retrieval

**Big idea:** Old-fashioned search is still half of a good RAG system.

An **inverted index** maps each word to the list of documents containing it (**posting list**). **Boolean** search intersects lists; **tiered** search tries a small high-quality set first. **TF-IDF** favours words frequent in this document and rare overall. **BM25** improves it: repeats help less and less, and long documents are adjusted. **Stop words** are very common words; **champion lists** precompute the best documents per word. **Hybrid** retrieval combines BM25 with vectors (E-05).

**In practice:** You can add keyword search to a small project with the rank_bm25 Python package or PostgreSQL full-text search (which ranks differently from BM25). Run it beside vector search and look at where they disagree. Those cases teach you the most: names, codes and rare terms usually favour keywords, while rephrased questions favour vectors.

**Math in plain words:** a word in 10 of 1,000,000 documents is far more informative than one in 500,000. IDF captures that.

**Check:** Search for error code "E4021". Vector or keyword? → *Keyword.*

> **Build this:** "Index builder". Type sentences, see posting lists, run a query and see each BM25 term contribution.

**Free sources:** [Stanford IR book](https://nlp.stanford.edu/IR-book/)

#### Deep dive

##### How it works
**Building the index:** split text into words, normalise, and for each word store the documents containing it, with counts.

**Searching:** look up only the query's words, so documents without them are never touched.

**BM25** score adds, per query word: rarity (IDF) × a term-frequency factor that rises quickly and then levels off, adjusted by document length. Two settings, k1 (saturation, around 1.2 to 2) and b (length correction, around 0.75).

Keyword search is excellent for exact codes, names and rare terms, where vector search is often weak.

##### Worked example
1,000,000 documents. "the" is in 990,000: IDF near 0, it barely counts. "chargeback" is in 500: IDF ≈ ln(2,000) ≈ 7.6.

Saturation with k1 = 1.5 (average length): 1 occurrence → 1.0; 2 → 1.43; 10 → 2.17; 100 → 2.46. Repeating a word helps less and less.

##### In code
```python
import math, re
from collections import Counter, defaultdict
docs = ["block a lost card", "card limit increase", "report lost phone and card card card", "loan interest rate"]
tok = [re.findall(r"\w+", d.lower()) for d in docs]
index = defaultdict(dict)
for i, words in enumerate(tok):
    for w, c in Counter(words).items():
        index[w][i] = c
avg = sum(map(len, tok)) / len(tok)
def bm25(query, k1=1.5, b=0.75):
    scores = Counter()
    for w in query.split():
        post = index.get(w, {})
        idf = math.log(1 + (len(docs) - len(post) + 0.5) / (len(post) + 0.5))
        for i, tf in post.items():
            scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(tok[i]) / avg))
    return [(docs[i], round(s, 2)) for i, s in scores.most_common()]
print(bm25("lost card"))
```
The short document about blocking a lost card ranks first, despite the other repeating "card".

##### When to use it
The baseline for any search, and half of hybrid retrieval for RAG.

##### Common mistakes
- Different text processing for documents and queries.
- Stemming or stop-word lists for the wrong language.
- Dropping keyword search because vectors are fashionable.

##### Check yourself
1. What is a posting list? → *The documents containing a word.*
2. Why does a rare word weigh more? → *It separates documents better.*
3. BM25's saturation means? → *Extra repeats add less and less.*

##### Read for this card
Written from general knowledge.

---

### S-18 Query understanding, evaluation and the search pipeline
**Covers:** system 09.07 Query understanding pipeline; system 09.08 Search feedback and relevance signals; system 09.09 Search evaluation metrics; system 09.10 Search index synchronization; system 09.11 Search index sharding; system 09.12 Crawler and indexing pipeline; system 09.14 autocomplete; system 09.15 did-you-mean and spell correction; system 09.16 related searches; system 09.17 recent searches

**Big idea:** Clean up the question, keep the index fresh and measure ranking quality.

**Query understanding** normalises, corrects and expands the query. Clicks and ratings are **feedback** (biased towards what was shown). Metrics: **precision@k** (how many shown are relevant), **recall@k**, **MRR** (how high the first good one is), **nDCG** (graded, rewards good results high up). A **crawler** or ingestion pipeline feeds the index; **synchronisation** applies updates and deletions; **sharding** splits it. **Autocomplete** uses prefix structures, **spell correction** uses edit distance, related and recent searches come from logs.

**Math in plain words:** first relevant result at position 1 and at position 4: MRR = (1 + 0.25)/2 = 0.625.

**Check:** A document was deleted but still appears in answers. Which part failed? → *Index synchronisation.*

> **Build this:** "Rank judge". Drag results into order and watch MRR and nDCG change.

**Free sources:** [Stanford IR book](https://nlp.stanford.edu/IR-book/)

#### Deep dive

##### How it works
The query path: clean → correct spelling → expand with synonyms → retrieve candidates → rank → present.

Metrics need **judgements**: for a set of real queries, mark which results are relevant.

- precision@k: of the k shown, the share relevant.
- recall@k: of all relevant, the share shown.
- MRR: average of 1 ÷ rank of the first relevant result.
- nDCG: graded relevance, discounted by position, divided by the best possible.

Click data is biased: users click what is on top. Do not treat clicks as truth.

##### Worked example
Results (relevant = ✓): ✓ ✗ ✓ ✗ ✗, and 4 relevant exist.
precision@5 = 0.4; recall@5 = 0.5; reciprocal rank = 1.

DCG = 1/log2(2) + 1/log2(4) = 1.5. Ideal (four relevant first) = 1 + 0.63 + 0.5 + 0.43 = 2.56. nDCG = 0.59.

##### In code
```python
import math
def metrics(rels, total_relevant, k=5):
    top = rels[:k]
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(top))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(total_relevant, k)))
    first = next((i + 1 for i, r in enumerate(rels) if r), None)
    return {"p": sum(top) / k, "r": sum(top) / total_relevant,
            "rr": 1 / first if first else 0, "ndcg": round(dcg / ideal, 2)}
print(metrics([1, 0, 1, 0, 0], 4))
def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j-1] + 1, prev + (x != y))
    return row[-1]
print(edit_distance("transfr", "transfer"))
```

##### When to use it
Any change to search or retrieval: run these on the same judged queries before and after.

##### Common mistakes
- Judging by a few favourite queries.
- Deleted documents still in the index.
- Optimising clicks over usefulness.

##### Check yourself
1. Which metric rewards order with graded relevance? → *nDCG.*
2. First relevant at rank 4: reciprocal rank? → *0.25.*
3. Why are clicks biased? → *People click what is shown high.*

##### Read for this card
Written from general knowledge.

---

### S-19 Counting at scale and sketches
**Covers:** system 10.01 Counting at scale; system 10.02 View counting at scale; system 10.03 Impression counting; system 10.04 HyperLogLog cardinality estimation; system 10.05 Mergeable sketches for analytics; system 10.08 Count-min sketch; system 10.09 Top-k heavy hitters; system 10.10 Reservoir sampling

**Big idea:** At huge volume, a close estimate in tiny memory beats an exact answer.

One counter updated by everyone becomes a bottleneck; use several and add them. Views and **impressions** need deduplication rules. **HyperLogLog** estimates how many distinct items you saw using kilobytes. **Count-min sketch** estimates each item's frequency and can only over-count. **Top-k** finds the most frequent. **Mergeable** sketches from different machines combine. **Reservoir sampling** keeps a fair random sample from a stream of unknown length, handy for picking traces to review.

**Math in plain words:** reservoir of size k: keep item number n with probability k/n, replacing a random one.

**Check:** Unique users across 10 servers: add the counts? → *No, users repeat; merge the HyperLogLogs.*

> **Build this:** "Estimate versus truth". Stream items; compare sketch and exact count with memory used.

**Free sources:** [Redis documentation](https://redis.io/docs/)

#### Deep dive

##### How it works
**Sharded counter:** write to one of N rows at random; read by summing.

**HyperLogLog:** hash each item; the longest run of leading zeros seen hints at how many distinct hashes there were. Averaging over many buckets gives about 1% to 2% error in a few kilobytes.

**Count-min:** several hash rows of counters; add to one in each; the estimate is the smallest, so collisions can only inflate it.

**Reservoir:** keep the first k; for item number i after that, keep it with probability k/i, replacing a random one. Every item ends equally likely.

##### Worked example
100 million distinct visitors: an exact set needs gigabytes; a HyperLogLog about 12 KB, with a typical error near 0.8%.

##### In code
```python
import random, hashlib
def reservoir(stream, k, rng):
    keep = []
    for i, x in enumerate(stream, 1):
        if i <= k:
            keep.append(x)
        elif rng.random() < k / i:
            keep[rng.randrange(k)] = x
    return keep
rng = random.Random(0)
hits = sum(0 in reservoir(range(100), 10, rng) for _ in range(5000))
print(hits / 5000)
table = [[0] * 200 for _ in range(4)]
h = lambda x, row: int(hashlib.md5(f"{row}{x}".encode()).hexdigest(), 16) % 200
for item in ["a"] * 500 + [f"n{i}" for i in range(2000)]:
    for row in range(4):
        table[row][h(item, row)] += 1
print(min(table[r][h("a", r)] for r in range(4)))
```
The first number is near 0.1: the earliest item is as likely as any other. The second is at least 500, a little above because of collisions.

##### When to use it
Distinct counts, heavy hitters and sampling at volumes where exact answers are too costly. Sampling traces for human review is one you will use.

##### Common mistakes
- Using a sketch where money needs exactness.
- "Sampling" the first n items, which is biased to early ones.
- Adding distinct counts across days; merge the sketches instead.

##### Check yourself
1. Which way can count-min err? → *Only upwards.*
2. Reservoir: chance item 1,000 is kept with k=10? → *10/1000 = 1% at that moment.*
3. HyperLogLog estimates what? → *The number of distinct items.*

##### Read for this card
Written from general knowledge.

---

### S-20 Time windows and percentiles
**Covers:** system 10.06 Bucketed time-window aggregation; system 10.07 Raw events vs derived analytics; system 10.11 t-digest quantile sketch; system 10.12 Streaming percentile analytics; system 10.13 live reactions at high throughput

**Big idea:** Group events into time buckets, and keep the raw events if you can.

Count per minute bucket, then add buckets for any window. **Raw events** let you recompute anything later; **derived** tables are fast but fixed. You cannot average percentiles from different servers; a **t-digest** summarises a distribution so summaries can be merged, then queried for P95 or P99. High-rate reactions are batched and aggregated before being shown.

**Check:** Server A P99 = 1 s, server B P99 = 3 s. Is the overall P99 2 s? → *Not necessarily; percentiles do not average.*

> **Build this:** "Bucket belt". Events drop into minute buckets; a sliding window adds them.

**Free sources:** [Prometheus overview](https://prometheus.io/docs/introduction/overview/)

#### Deep dive

##### How it works
A **tumbling** window cuts time into fixed blocks. A **sliding** window looks back a fixed span from now. **Session** windows group activity separated by gaps.

Events arrive late. Decide which time counts (**event time** or **arrival time**), how long to wait, and whether to revise results.

Percentiles do not average: the P95 of the whole depends on the whole distribution. Keep histograms or digests, which can be added.

For features, compute them **as of** the decision time, or you leak the future.

##### Worked example
Server A: 1,000 requests, P95 100 ms. Server B: 10 requests, P95 2,000 ms. Averaging gives 1,050 ms. The true P95 of all 1,010 is about 100 ms.

##### In code
```python
import numpy as np
from collections import Counter
rng = np.random.default_rng(0)
a, b = rng.normal(90, 6, 1000), rng.normal(1800, 100, 10)
print(round((np.percentile(a, 95) + np.percentile(b, 95)) / 2),
      round(np.percentile(np.concatenate([a, b]), 95)))
edges = np.arange(0, 2501, 25)
merged = np.histogram(a, edges)[0] + np.histogram(b, edges)[0]
print(edges[np.searchsorted(np.cumsum(merged), 0.95 * merged.sum()) + 1])
events = [("A1", 5), ("A1", 65), ("A1", 70), ("A1", 200)]
print(Counter(minute for _, t in events for minute in [t // 60]))
def count_last(events, now, span=180):
    return sum(now - span < t <= now for _, t in events)
print(count_last(events, 200))
```
Averaged percentiles are badly wrong; merged histograms agree with the truth.

##### When to use it
Dashboards, rate limits and velocity features.

##### Common mistakes
- Averaging percentiles.
- Mixing time zones.
- Features computed with data that arrived after the decision.

##### Check yourself
1. Can you add histograms from two servers? → *Yes, if bins match.*
2. Can you average their P95s? → *No.*
3. Why keep raw events? → *To recompute when definitions change.*

##### Read for this card
Written from general knowledge.

---

### S-21 Real-time delivery and social feeds
**Covers:** system 11.01 Realtime database and WebSocket scaling; system 11.02 WebSockets vs SSE vs long polling; system 11.03 Social network database modeling; system 11.04 Social graph: follows and FlockDB; system 11.05 Feed generation: push, pull, hybrid; system 11.06 a newly-unread indicator; system 11.07 Hashtag extraction and tag store; system 11.08 Reaction modeling; system 11.09 photo tagging coordinates; system 11.10 live commentary

**Big idea:** Choose how the server pushes updates, and when to do the work.

**Long polling** holds a request until there is news. **SSE** streams one way from server to client and is what token streaming usually uses. **WebSockets** are two-way and need care to scale, since connections are stateful. Follows form a **graph** (FlockDB was one store built for it). Feeds: **push** copies a post to followers when written, **pull** gathers at read time, **hybrid** pushes for most and pulls for celebrities. Unread flags compare last-seen with latest. Tags and reactions are simple relation tables; photo tags store coordinates as fractions of image size.

**In practice:** For a chat page, SSE is usually all you need: the browser opens one request and the server keeps writing small messages as tokens arrive. Handle two cases people forget: the user closing the tab (stop generating, so you free the GPU) and an error halfway through (send an error event, so the page does not wait forever).

**Check:** Best fit for streaming LLM tokens to a browser? → *SSE.*

> **Build this:** "Three pipes". The same messages via polling, SSE and WebSocket with visible overhead.

**Free sources:** [MDN: server-sent events and WebSockets](https://developer.mozilla.org/en-US/docs/Web/API); [System Design Primer](https://github.com/donnemartin/system-design-primer)

#### Deep dive

##### How it works
| Method | Direction | Note |
|---|---|---|
| Long polling | client asks and waits | works everywhere |
| SSE | server to client | simple, auto-reconnects |
| WebSocket | both ways | stateful, needs care to scale |

With thousands of open connections, a server holds state per client, so another layer (often publish/subscribe) routes messages to the right server.

**Feeds:** fan-out on write makes reads fast and writes expensive; fan-out on read is the reverse.

##### Worked example
An author with 100 followers: push costs 100 writes per post. A celebrity with 10 million: 10 million writes per post. Hence hybrid: push for most, pull the few large accounts at read time and merge.

##### In code
```python
def sse(tokens):
    for t in tokens:
        yield f"data: {t}\n\n"
    yield "data: [DONE]\n\n"
print("".join(sse(["Block", " your", " card"])), end="")
followers = {"ana": ["b", "c"], "star": [f"u{i}" for i in range(100_000)]}
inbox = {}
def post(author, text, limit=10_000):
    if len(followers[author]) > limit:
        return "stored once, pulled at read time"
    for f in followers[author]:
        inbox.setdefault(f, []).append(text)
    return f"pushed to {len(followers[author])}"
print(post("ana", "hi"), "|", post("star", "hello"))
```
In Flask, return the `sse` generator with the `text/event-stream` content type to stream model output.

##### When to use it
SSE for streaming LLM answers. WebSockets for chat or collaboration.

##### Common mistakes
- No reconnect handling.
- A proxy that buffers, so streaming appears all at once.
- Push fan-out for every account.

##### Check yourself
1. One-way token streaming: which? → *SSE.*
2. Why are WebSockets harder to scale? → *Each connection is state on one server.*
3. Celebrity problem solution? → *Pull for them at read time.*

##### Read for this card
Written from general knowledge.

---

### S-22 Geo search, matching and recommendations
**Covers:** system 12.01 Nearby geospatial search; system 12.02 Geohash prefix spatial index; system 12.03 Grid systems: H3, S2, geohash; system 12.04 Redis GEO hot path; system 12.05 Geofencing: point in polygon; system 12.06 Ray casting point in polygon; system 12.07 Seen filtering: Bloom vs exact sets; system 12.08 Matching and recommendation algorithms

**Big idea:** Turn two-dimensional places into keys you can index.

A **geohash** turns latitude and longitude into a string where shared prefixes usually mean nearby (check neighbour cells too). **H3** uses hexagons, **S2** square-like cells on a sphere. Redis has GEO commands for fast nearby lookups. **Geofencing** asks whether a point is inside a shape: **ray casting** draws a line and counts edge crossings, odd means inside. Recommenders filter already-**seen** items, generate candidates and rank them.

**Check:** A ray crosses the polygon edge twice. Inside? → *No.*

> **Build this:** "Ray caster". Drag a point around a polygon; crossings are counted live.

**Free sources:** [H3](https://h3geo.org); [S2 Geometry](https://s2geometry.io)

#### Deep dive

##### How it works
A geohash halves longitude and latitude alternately and writes the bits as characters. Longer strings mean smaller cells. Two close points can fall on different sides of a border and share little prefix, hence search the eight neighbours too.

Then filter candidates by exact distance (**haversine**).

A recommender usually runs in two stages: cheap **candidate generation** (hundreds from millions), then a heavier **ranking** model.

##### Worked example
Rough cell sizes: 5 characters ≈ 5 km, 6 ≈ 1 km, 7 ≈ 150 m.

Distance Monas to Blok M in Jakarta is about 8 km: different 6-character cells.

##### In code
```python
import math
def haversine_km(a, b):
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = math.sin((lat2-lat1)/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin((lon2-lon1)/2)**2
    return 2 * 6371 * math.asin(math.sqrt(h))
def inside(point, polygon):
    x, y, hit = *point, False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            hit = not hit
    return hit
print(round(haversine_km((-6.175, 106.827), (-6.244, 106.801)), 1))
square = [(0, 0), (4, 0), (4, 4), (0, 4)]
print(inside((2, 2), square), inside((5, 2), square))
```

##### When to use it
Nearby search, location checks in fraud ("impossible travel" uses distance over time), delivery zones.

##### Common mistakes
- Searching only the point's own cell.
- Treating degrees as equal distances everywhere.
- Trusting device location as proof.

##### Check yourself
1. Longer geohash means? → *A smaller area.*
2. Point-in-polygon rule? → *Odd number of crossings means inside.*
3. Two recommender stages? → *Candidate generation and ranking.*

##### Read for this card
Written from general knowledge.

---

### S-23 Media, files and CDNs
**Covers:** system 13.01 Direct-to-object-storage upload; system 13.02 Image CDN and resizing; system 13.03 An avatar service; system 13.04 Video upload: signed URLs and multipart; system 13.05 Video transcoding pipeline; system 13.06 Adaptive bitrate and the CDN decider; system 13.07 Signed URLs, DRM, and video security; system 13.08 Live streaming, WebRTC, and latency; system 13.09 Remote file sync design; system 13.10 Fixed-block chunking and content addressing; system 13.11 Blocklist versioned file metadata

**Big idea:** Do not push big files through your app server.

A **signed URL** is a temporary permission to upload or download directly from storage. **Multipart** upload sends pieces that can be retried. A **CDN** caches copies near users and can resize images. Video is **transcoded** into several qualities, and **adaptive bitrate** switches between them; **DRM** restricts playback. **WebRTC** gives very low latency for live calls. File sync splits files into **chunks** named by their hash (**content addressing**); only changed chunks move, and a version is a list of chunk hashes.

**Check:** Change one block of a 1 GB file. What is re-uploaded? → *That chunk, plus the new block list.*

> **Build this:** "Chunk sync". Edit a file and see only changed blocks travel.

**Free sources:** [WebRTC](https://webrtc.org); [System Design Primer](https://github.com/donnemartin/system-design-primer)

#### Deep dive

##### How it works
Upload flow: the app checks the user, creates a short-lived **signed URL**, the client uploads straight to storage, storage notifies a worker to scan and process.

A CDN serves copies from the nearest location. Set cache lifetimes and use new file names for new versions.

**Content addressing:** the chunk's hash is its name. Identical chunks are stored once, and integrity is checked for free.

##### Worked example
A 100 MB file in 4 MB chunks = 25 chunks. Editing 1 MB in place changes one chunk: upload 4 MB. Inserting one byte at the start shifts every fixed-size chunk, and all 25 change. **Content-defined chunking** (cut where a rolling hash matches a pattern) fixes that.

##### In code
```python
import hashlib, hmac
def chunks(data, size=8):
    return [hashlib.sha256(data[i:i+size]).hexdigest()[:8] for i in range(0, len(data), size)]
old = b"The quarterly fraud report for the retail bank."
new = old.replace(b"retail", b"RETAIL")
a, b = chunks(old), chunks(new)
print(len(b), sum(x != y for x, y in zip(a, b)), "chunks changed")
print(sum(x != y for x, y in zip(a, chunks(b"!" + old))), "changed after inserting one byte")
secret = b"server-key"
def signed(path, expires):
    sig = hmac.new(secret, f"{path}|{expires}".encode(), hashlib.sha256).hexdigest()[:16]
    return f"/{path}?exp={expires}&sig={sig}"
print(signed("uploads/id.jpg", 1_800_000_000))
```

##### When to use it
Any user upload or large download.

##### Common mistakes
- Proxying large files through the app server.
- Signed URLs with long lifetimes.
- Trusting the file type the client claims.

##### Check yourself
1. Why upload directly to storage? → *The app server is not tied up.*
2. What names a chunk? → *Its hash.*
3. Weakness of fixed-size chunks? → *Insertions shift everything after.*

##### Read for this card
Written from general knowledge.

---

### S-24 ⭐ Observability, SLOs and incidents
**Covers:** system 14.01 Observability for distributed systems; system 14.02 SLOs and error budgets; system 14.03 Incident response

**Big idea:** You cannot fix what you cannot see.

Three signals: **logs** (events), **metrics** (numbers over time), **traces** (one request's path through all parts). For LLM apps also record prompt version, retrieved chunks, tokens, cost and feedback, with care for private data. An **SLO** is the target; the **error budget** is the failure you allow yourself. If it is used up, slow down on new features. In an incident: stop the damage first (often roll back), communicate, then write a **blameless** review.

**In practice:** Start cheap: write one JSON line per request to a file, with an ID, timings for each step, token counts, the model version and whether it failed. A short script can turn that into charts. Tracing tools are helpful later, but the habit of recording each step matters more than the tool. Remove or mask personal data before it reaches the log.

**Math in plain words:** SLO 99.5% on 10,000 requests allows 50 failures.

**Check:** First action when a release breaks production? → *Roll back.*

> **Build this:** "Trace waterfall". One RAG request as nested bars; click the slowest span.

**Free sources:** [Google SRE books](https://sre.google/books/)

#### Deep dive

##### How it works
**Metrics** tell you something is wrong, **traces** where, **logs** why. Share one request ID across all three.

Log in a structured form (JSON) so you can query it. Never log secrets; mask personal data.

For LLM apps, a trace has spans for retrieval, each model call and each tool, with tokens and time.

Alert on the SLO burning fast, not on every small spike.

##### Worked example
SLO 99.5% success over 30 days with 1,000,000 requests: budget 5,000 failures. A bad release fails 2% of 100,000 requests = 2,000, which is 40% of the month's budget in one incident.

##### In code
```python
import json, time, uuid
from contextlib import contextmanager
@contextmanager
def span(trace, name, **info):
    start = time.perf_counter()
    try:
        yield info
    finally:
        info.update(trace=trace, span=name, ms=round((time.perf_counter() - start) * 1000, 1))
        print(json.dumps(info))
trace = uuid.uuid4().hex[:8]
with span(trace, "retrieve") as s:
    s["chunk_ids"] = ["d3#2", "d9#1"]
with span(trace, "generate", prompt_version="v7") as s:
    s.update(tokens_in=812, tokens_out=96)
budget = 1_000_000 * (1 - 0.995)
print(round(budget), f"{2000 / budget:.0%} used")
```
These two lines of JSON let you reconstruct why an answer was wrong.

##### When to use it
From the first deployment.

##### Common mistakes
- Logs nobody can search.
- Storing full prompts with personal data without a rule for access and deletion.
- Reviews that blame a person instead of the system.

##### Check yourself
1. Which signal follows one request? → *A trace.*
2. 99.9% target: budget of 1 million requests? → *1,000 failures.*
3. First move in an incident? → *Limit the harm, often by rolling back.*

##### Read for this card
Written from general knowledge.

---

### S-25 ⭐ Safe change, recovery, security and limits
**Covers:** system 14.04 Deployment and migration safety; system 14.05 Database migration safety; system 14.06 Parallel monolith read drain; system 14.07 Backups and restore; system 14.08 Disaster recovery; system 14.09 Data retention, deletion, and privacy; system 14.10 Security and abuse prevention; system 14.11 Rate limiter placement and keys; system 14.12 Sliding window rate limiter; system 14.13 Multi-tenant design

**Big idea:** Change in small reversible steps, and assume someone will misuse it.

**Canary** releases send a little traffic to the new version. Migrate in expand-then-contract steps; move reads to a new system gradually while comparing results. A backup counts only after a **test restore**. **RPO** is how much data you can lose, **RTO** how long you can be down. Keep data only as long as needed and be able to delete it. Check authorisation on every request; for LLM apps add prompt-injection defences. **Rate limit** by user or key at the edge; a **sliding window** avoids bursts at window boundaries. **Multi-tenant** systems must never leak across tenants.

**In practice:** An assistant that can read documents and call tools combines two risks: hostile text can arrive inside a document, and the tools can act on it. Give tools the smallest permissions they need, keep read and write actions separate, and ask a person to confirm anything that changes data. Assume a clever input will eventually get past the prompt, and make sure that the damage it can do is small.

**Check:** Where must permission filtering happen in RAG? → *At retrieval, before text reaches the model.*

> **Build this:** "Rate window". Fire requests and compare fixed and sliding windows.

**Free sources:** [OWASP Top 10 for LLM applications](https://genai.owasp.org); [Google SRE books](https://sre.google/books/)

#### Deep dive

##### How it works
A canary sends, say, 1% then 10% then 100%, with automatic rollback if errors or quality worsen.

**Fixed-window** rate limits reset on the clock, so a caller can send a full quota just before and just after the boundary. A **sliding window** counts the last 60 seconds whenever it is asked.

**Authorisation** asks "may this user do this to this object?" on every request. The common failure is checking that someone is signed in but not that the record is theirs.

Deletion must reach copies too: caches, search indexes, vector stores and backups (by expiry).

##### Worked example
Limit 100 per minute. Fixed window: 100 at 10:00:59 and 100 at 10:01:00 = 200 in one second. Sliding window: the second batch is refused.

RPO 1 hour means backups at least hourly. RTO 4 hours means you have rehearsed restoring within 4 hours.

##### In code
```python
from collections import deque
class Sliding:
    def __init__(self, limit=100, span=60): self.limit, self.span, self.q = limit, span, deque()
    def allow(self, now):
        while self.q and self.q[0] <= now - self.span:
            self.q.popleft()
        if len(self.q) < self.limit:
            self.q.append(now); return True
        return False
s = Sliding()
print(sum(s.allow(59) for _ in range(100)), sum(s.allow(60) for _ in range(100)), sum(s.allow(119) for _ in range(100)))
DOCS = {"d1": "team_a"}
def can_read(team, doc):
    return DOCS.get(doc) == team
print(can_read("team_a", "d1"), can_read("team_b", "d1"))
```
100 allowed, then none one second later, then 100 after a minute.

##### When to use it
Every system with users. Limits also cap your model bill.

##### Common mistakes
- Backups never restored.
- Filtering by tenant only in the user interface.
- Instant full rollout.

##### Check yourself
1. Canary purpose? → *Limit the damage of a bad release.*
2. RPO versus RTO? → *Data you can lose versus time you can be down.*
3. Weakness of fixed windows? → *Double bursts at the boundary.*

##### Read for this card
- [karanpratapsingh/system-design: README.md](https://github.com/karanpratapsingh/system-design/blob/HEAD/README.md): rate limiting and why it is needed

---

### S-26 Design walkthroughs: services and data
**Covers:** system 15.01 a URL shortener, one machine; system 15.02 rate limiting and abuse prevention; system 15.03 a URL shortener at scale; system 15.04 a product listing; system 15.05 a collaborative editor; system 15.06 an object store (S3); system 15.07 a Kafka-style log

**Big idea:** Practise one method: requirements, estimate, data model, API, design, failures.

**URL shortener:** short code → long URL; start with one server and a table; at scale add ID generation, cache and replicas. **Rate limiter:** counters per key with expiry. **Product listing:** indexed filters, pagination, caching. **Collaborative editor:** merge concurrent edits with operational transforms or CRDTs. **Object store:** S-14. **Kafka-style log:** partitioned append-only files; consumers remember an offset.

**Check:** 62 characters, 7-character codes. Roughly how many URLs? → *About 3.5 trillion.*

> **Build this:** "Design board". Drag components to answer a prompt; a checklist scores what is missing.

**Free sources:** [System Design Primer](https://github.com/donnemartin/system-design-primer)

#### Deep dive

##### How it works
Use the same six steps every time: **requirements, estimate, data model, API, design, failures**. Spend most time on the one hard part.

URL shortener, the hard part: unique short codes. Take a counter or random ID and write it in base 62. Seven characters give 62⁷ ≈ 3.5 trillion.

Collaborative editor: two users edit at once. **Operational transforms** adjust one edit's position for the other; **CRDTs** give each character a stable ID so all copies converge.

##### Worked example
100 million new links a month = about 39 writes per second; reads 10× = 380 per second. 500 bytes each, 5 years: 6 billion rows ≈ 3 TB. Writes are easy; reads go through a cache; storage drives eventual partitioning.

##### In code
```python
import string
ALPHABET = string.digits + string.ascii_letters
def encode(n):
    s = ""
    while True:
        n, r = divmod(n, 62)
        s = ALPHABET[r] + s
        if n == 0:
            return s
def decode(s):
    n = 0
    for c in s:
        n = n * 62 + ALPHABET.index(c)
    return n
print(encode(125_000_000), decode(encode(125_000_000)), f"{62**7:.2e}")
print(round(100e6 / (30 * 86400)), round(100e6 * 12 * 5 * 500 / 1e12, 1), "TB")
```

##### When to use it
As practice for interviews and for your own project reviews.

##### Common mistakes
- Naming products before stating requirements.
- Skipping estimates.
- No failure discussion.

##### Check yourself
1. First step? → *Requirements.*
2. Why base 62? → *Short codes using letters and digits.*
3. What do CRDTs guarantee? → *All copies converge to the same result.*

##### Read for this card
Written from general knowledge.

---

### S-27 Design walkthroughs: products
**Covers:** system 16.01 a notification system; system 16.02 a ticket booking system; system 16.03 a payment system; system 16.04 a search service; system 16.05 a recommendation system; system 16.06 chat and messaging; system 16.07 a social feed; system 16.08 nearby search

**Big idea:** Each product has one hard point; find it first.

**Notifications:** queues, retries, user preferences, no duplicates. **Tickets:** do not sell a seat twice. **Payments:** idempotency keys and a ledger you append to, never edit. **Search:** S-17 and S-18. **Recommendations:** candidates then ranking, familiar ground for you. **Chat:** ordering, delivery status, offline users. **Feed:** push versus pull (S-21). **Nearby:** geo index (S-22).

**Check:** A payment request times out and is retried. What prevents a double charge? → *An idempotency key.*

> **Build this:** "Hard part first". Pick a product and animate its one failure case and fix.

**Free sources:** [System Design Primer](https://github.com/donnemartin/system-design-primer)

#### Deep dive

##### How it works
| Product | Hard point | Usual tool |
|---|---|---|
| Notifications | duplicates and preferences | dedup key, queue |
| Tickets | two buyers, one seat | hold with expiry, atomic update |
| Payments | never charge twice | idempotency key, append-only ledger |
| Chat | order and offline users | per-chat sequence number, inbox |

A **ledger** records entries that always balance. Corrections are new entries, so history remains.

##### Worked example
A payment request times out. The client retries with the same key `order-77`. The server finds the key, returns the first result, and charges once. Without the key: two charges.

##### In code
```python
ledger, seen = [], {}
def pay(key, payer, payee, amount):
    if key in seen:
        return seen[key]
    ledger.extend([(payer, -amount), (payee, amount)])
    seen[key] = {"status": "ok", "entry": len(ledger) // 2}
    return seen[key]
print(pay("order-77", "ana", "shop", 50), pay("order-77", "ana", "shop", 50))
print(len(ledger), sum(a for _, a in ledger))
```
Two entries that sum to zero, despite two calls. In a real system the key and the entries are written in one transaction.

##### When to use it
Practise the payment one well; it is directly relevant to banking work.

##### Common mistakes
- Editing balances in place with no history.
- Checking the key and writing the charge as separate steps.
- Sending a notification on every retry.

##### Check yourself
1. Why append-only ledgers? → *Full history; fixes are new entries.*
2. What makes a retry safe? → *The same idempotency key.*
3. Seat holds need what? → *An expiry.*

##### Read for this card
Written from general knowledge.

---

### S-28 Design walkthroughs: media and operations
**Covers:** system 17.01 ride matching; system 17.02 a video platform; system 17.03 a file sync service; system 17.04 observability and SLOs; system 17.05 a database migration; system 17.06 a photo-sharing interview

**Big idea:** These combine earlier cards; use them as a self-test.

**Ride matching:** live location index plus assignment (S-22). **Video:** upload, transcode, CDN (S-23). **File sync:** chunks and versions. **Observability:** collect, store, alert (S-24). **Migration:** dual write, backfill, compare, switch. **Photo sharing:** direct upload, resize, feed. Say your design aloud in ten minutes and note where you hesitate.

**Check:** In a migration, how do you know the new database is right? → *Compare reads and counts from both before switching.*

> **Build this:** "Ten-minute drill". Timer, random prompt and a self-score card.

**Free sources:** [System Design Primer](https://github.com/donnemartin/system-design-primer)

#### Deep dive

##### How it works
For each, say the hard point aloud, then the data path, then what fails.

A **migration** is the most useful to know: (1) write to both old and new; (2) backfill old records; (3) compare the two continuously; (4) switch reads for a small share, then all; (5) stop writing the old. Every step is reversible until the last.

##### Worked example
Backfill 500 million rows at 5,000 per second = 100,000 s, about 28 hours. At that pace, check that the database has spare capacity and that the job can resume from the last ID after a crash.

##### In code
```python
old = {i: f"v{i}" for i in range(1, 11)}
new, cursor = {}, 0
def backfill(batch=4):
    global cursor
    ids = [i for i in sorted(old) if i > cursor][:batch]
    for i in ids:
        new.setdefault(i, old[i])
    cursor = ids[-1] if ids else cursor
    return bool(ids)
def write(i, v):
    old[i] = v; new[i] = v
backfill(); write(7, "changed during migration")
while backfill():
    pass
print(sum(old[i] != new.get(i) for i in old), "mismatches", new[7])
```
`setdefault` matters: the backfill must not overwrite a newer value written meanwhile.

##### When to use it
Self-testing: pick one, set a ten-minute timer, draw it.

##### Common mistakes
- Switching all traffic at once.
- No comparison step.
- Backfill that overwrites fresh data.

##### Check yourself
1. Order of migration steps? → *Dual write, backfill, compare, switch, retire.*
2. Why must backfill be resumable? → *It runs for hours and can fail.*
3. Video serving needs which two things? → *Transcoding and a CDN.*

##### Read for this card
Written from general knowledge.

---

### S-29 Real engineering stories
**Covers:** system 18.01 Instagram's first architecture; system 18.02 Stripe's idempotency keys; system 18.03 how Discord stores trillions of messages; system 18.04 Amazon Dynamo, the paper; system 18.05 GitLab's database incident

**Big idea:** Real systems show which theory matters.

**Instagram** reached large scale early with a small team by choosing proven, simple tools. **Stripe** lets clients retry safely with a key that identifies one intent. **Discord** moved message storage as data grew, driven by hot partitions and operational pain. **Dynamo** combines consistent hashing, quorums and eventual consistency. **GitLab** lost data after a mistaken deletion, and found several backup methods had not been working: test your restores.

**Check:** The most repeatable lesson from GitLab? → *An untested backup is not a backup.*

> **Build this:** "Incident replay". A timeline of decisions; the learner picks an action at each step and sees what happened.

**Free sources:** [Instagram engineering](https://instagram-engineering.com/what-powers-instagram-hundreds-of-instances-dozens-of-technologies-adf2e22da2ad); [Stripe on idempotency](https://stripe.com/blog/idempotency); [Discord: trillions of messages](https://discord.com/blog/how-discord-stores-trillions-of-messages); [Dynamo paper](https://www.allthingsdistributed.com/files/amazon-dynamo-sosp2007.pdf); [GitLab postmortem](https://about.gitlab.com/blog/2017/02/10/postmortem-of-database-outage-of-january-31/)

#### Deep dive

##### How it works
Read a story with four questions: What broke or was hard? What did they choose? What did it cost? Would it apply at my size?

The recurring lessons: keep it simple until a measured limit; make retries safe; choose partition keys carefully; rehearse recovery; write honest post-incident reports.

Large-company solutions answer large-company problems. Copying them early adds cost with no benefit.

##### Worked example
GitLab, 2017: during an incident an engineer removed the primary database directory by mistake; several backup methods turned out not to be working, and about six hours of data were lost. The company published what happened in detail. The fix is not "be careful" but: tested restores, clear prompts showing which machine you are on, and protections on destructive commands.

##### In code
```python
import sqlite3, os, tempfile
src = sqlite3.connect(":memory:")
src.execute("create table t(x int)"); src.executemany("insert into t values (?)", [(i,) for i in range(1000)])
src.commit()
path = os.path.join(tempfile.mkdtemp(), "backup.db")
dst = sqlite3.connect(path); src.backup(dst); dst.close()
restored = sqlite3.connect(path)
check = lambda db: db.execute("select count(*), sum(x) from t").fetchone()
print(check(src) == check(restored), check(restored))
```
A backup job should end with a check like this, and alert when it fails.

##### When to use it
One story a week is a good habit; add the lesson to your project's checklist.

##### Common mistakes
- Copying an architecture without its constraints.
- Reading success stories only.
- Lessons never turned into checks.

##### Check yourself
1. What did GitLab's incident teach about backups? → *Untested backups may not work.*
2. Stripe's retry tool? → *An idempotency key.*
3. Before adopting a big company's design, ask? → *Do I have their problem?*

##### Read for this card
Written from general knowledge.

---

# Part 6: Your project ladder (RTX 3070 Ti, 8 GB; 32 GB RAM)

Three projects, each reusing the last. Finish a small ugly version before improving it. All use **public or synthetic data only**; keep employer and customer data out.

## Starting kit

| Need | Start with | Notes |
|---|---|---|
| OS | Linux, or Windows with WSL2 | install the NVIDIA driver on Windows itself; do not install a Linux driver inside WSL |
| Python | 3.11 or newer, with `uv` or `venv` | one environment per project |
| Run a model | Ollama | a model of about 4B; try about 9B in 4-bit with a short context later |
| Embeddings | a small model from Sentence-Transformers or Ollama | can run on CPU to save video memory |
| Vector store | FAISS or Qdrant; pgvector if you want SQL | |
| Fine-tuning | Unsloth (QLoRA) | close Ollama first to free video memory |
| Outside help | Colab or Kaggle free GPUs | check current quotas; use for two-GPU experiments |

Model names change every few months. Check the [Ollama library](https://ollama.com/library) for the newest small model and confirm its licence.

## Project 1: Ask-my-documents agent (weeks 3 to 4)

**Goal:** ask questions about 50 to 200 public documents and get cited answers.
**Cards:** E-02, E-04, E-05, E-08, E-18, E-19, S-17, M-15.

- [ ] Collect documents you are allowed to use (open documentation, your own notes).
- [ ] Write 40 test questions with the correct source for each. Do this **before** building.
- [ ] Chunk, embed, store. Measure recall@5.
- [ ] Add BM25 and fusion, then a reranker. Measure after each.
- [ ] Generate answers with citations and allow "I don't know".
- [ ] Add one tool (calculator or date) and a step limit.
- [ ] Put a small Flask page on it, stream the answer, log every trace.

**Done when:** recall@5 ≥ 0.85, you have read 50 traces and listed the top three failure types.
**If stuck for 30 minutes:** shrink to 5 documents and print every intermediate result.

## Project 2: Fine-tune a small model (weeks 5 to 6)

**Goal:** turn messy short text (for example fictional support messages) into strict JSON.
**Cards:** R-19, R-20, R-21, R-22, I-13.

- [ ] Define the JSON schema and 100 hand-checked test examples.
- [ ] Baseline: best prompt, then prompt plus structured output. Record scores.
- [ ] Create 500 to 2,000 training examples (public or synthetic), check for leakage.
- [ ] QLoRA on a 3 to 4B model, rank 16, 1 to 3 epochs, batch 1 to 2 with accumulation.
- [ ] Compare on valid-JSON rate and field accuracy, with confidence intervals.
- [ ] Export to GGUF, serve in Ollama, re-run the tests.

**Done when:** you can say, with numbers, whether fine-tuning was worth it. "No" is a valid, useful result.

## Project 3: Fraud-investigation assistant on synthetic data (weeks 7 to 8)

**Goal:** an assistant that explains why a case looks risky. It combines what you already know with what you learned.
**Cards:** R-24, R-25, R-27, S-15, S-24, S-25.

- [ ] Use a synthetic or openly licensed transaction dataset; read its licence.
- [ ] Train a gradient-boosted fraud model (your home ground). Track it with MLflow.
- [ ] Expose it as a tool: score a case and return the top reasons.
- [ ] Reuse Project 1 to retrieve from public fraud-typology documents.
- [ ] The language model writes the explanation using only tool output and retrieved text.
- [ ] Automated check: every number in the explanation appears in the tool output.
- [ ] Docker, CI with an eval gate, a small metrics dashboard, a rollback note.

**Done when:** a stranger can clone, run one command and use it; the README states limits. It is a learning demo, not a decision system.

## Research mini-project (week 8, or any time)

**Question:** how much quality does 4-bit lose on *your* Project 2 task, and on which inputs?
Write the expected result first. Compare at least two precisions, three seeds where randomness applies, and report intervals, speed and memory. Write two pages: problem, method, results, limitations. That is a complete piece of research.

## When your attention slips

- Set a 15-minute timer and do only the next unchecked box.
- End a session by writing the next tiny step at the top of your notes.
- Stuck is normal. Shrink the problem until something runs, then grow it.
- A skipped week is not failure. Restart at the last ticked box.

---

# Part 7: Glossary (powers the hover help)

Format, one per line: `- **Term** {type; aliases; scope=letters} — plain definition. e.g. example`. Aliases and scope are optional. `scope=M` means: only highlight on cards whose ID starts with M.

## Math symbols

- **Σ** {math; sigma, sum} — add up all the items. e.g. Σxᵢ for [1,2,3] is 6
- **Π** {math; product} — multiply all the items. e.g. Πpᵢ for [0.5,0.5] is 0.25
- **∂** {math; partial derivative} — slope with respect to one variable, others held still. e.g. ∂L/∂w
- **∇** {math; nabla, grad} — the vector of all partial derivatives; points uphill. e.g. ∇L
- **∈** {math; element of} — belongs to. e.g. x ∈ ℝ
- **ℝ** {math; real numbers} — all ordinary decimal numbers. e.g. ℝ^768 is a list of 768 of them
- **∀** {math; for all} — the statement holds for every item. e.g. ∀x, x² ≥ 0
- **∃** {math; there exists} — at least one item satisfies it. e.g. ∃x with x² = 4
- **‖x‖** {math; ‖} — the length of vector x. e.g. ‖[3,4]‖ = 5
- **⊙** {math; Hadamard product} — multiply matching elements. e.g. [1,2] ⊙ [3,4] = [3,8]
- **Qᵀ** {math; ᵀ, transpose} — flip rows and columns. e.g. a 2×3 matrix becomes 3×2
- **argmax** {math} — the input or position that gives the largest value. e.g. argmax [2,9,4] = 1
- **logarithm** {math; ln} — the power you raise the base to; turns products into sums. e.g. ln(e²) = 2
- **exp** {math; e^x, exponential} — e raised to a power. e.g. exp(0) = 1
- **√d** {math; √, square root} — the number that squared gives d. e.g. √64 = 8
- **P(A|B)** {math; conditional probability} — chance of A once B is known. e.g. P(next token | prompt)
- **E[x]** {math} — the long-run average. e.g. a fair die has E = 3.5
- **η** {math; eta, learning rate} — step size in gradient descent. e.g. 0.001
- **λ** {math; lambda, eigenvalue} — a stretch factor, or a penalty strength. e.g. Av = λv
- **γ** {math; gamma, discount factor} — how much future reward counts. e.g. 0.99
- **ε** {math; epsilon} — a tiny number, or a small perturbation. e.g. 1e-8
- **σ** {math; sigmoid} — spread of data, or the S-shaped function. e.g. σ(0) = 0.5
- **∝** {math; proportional to} — grows in step with. e.g. cost ∝ length²
- **≈** {math; approximately} — roughly equal. e.g. π ≈ 3.14

## Math words

- **vector** {math} — an ordered list of numbers. e.g. [0.2, −1.3]
- **matrix** {math; matrices} — a grid of numbers. e.g. 2 rows by 3 columns
- **tensor** {math; tensors} — a grid of numbers with any number of dimensions. e.g. batch × tokens × width
- **dot product** {math} — multiply matching entries and add. e.g. [1,2]·[3,4] = 11
- **cosine similarity** {math} — dot product after removing length; measures direction. e.g. 1 means same direction
- **orthogonal** {math} — at right angles; dot product 0. e.g. [1,0] and [0,1]
- **rank** {math; low-rank} — number of independent directions in a matrix. e.g. two identical rows add nothing
- **eigenvector** {math; eigenvectors} — a direction a matrix only stretches. e.g. Av = λv
- **singular value** {math; singular values, SVD} — stretch amounts from SVD. e.g. large ones carry most information
- **derivative** {math; derivatives} — how fast output changes as input changes. e.g. slope of x² is 2x
- **gradient** {math; gradients} — all slopes together. e.g. used to update weights
- **Jacobian** {math} — table of how each output depends on each input. e.g. 3 outputs, 4 inputs gives 3×4
- **chain rule** {math} — multiply slopes through nested functions. e.g. dy/dx = dy/du · du/dx
- **softmax** {math} — turns scores into probabilities summing to 1. e.g. [0,0] becomes [0.5,0.5]
- **logit** {math; logits} — a raw score before softmax. e.g. 2.3
- **entropy** {math} — average surprise. e.g. a fair coin has 1 bit
- **cross-entropy** {math} — average surprise of your predictions against the truth. e.g. the usual LLM loss
- **KL divergence** {math; KL} — extra surprise from using the wrong distribution. e.g. 0 when identical
- **perplexity** {math} — e to the loss; effective number of choices. e.g. 2 is like a coin flip
- **variance** {math} — average squared distance from the mean. e.g. [1,3] has variance 1
- **percentile** {math; P50, P95, P99, median} — value below which that share of data falls. e.g. P95 latency
- **confidence interval** {math} — a range expressing uncertainty of an estimate. e.g. 0.80 ± 0.11
- **likelihood** {math; maximum likelihood} — how probable the data is under given parameters. e.g. training maximises it
- **convex** {math} — bowl-shaped with a single minimum. e.g. linear regression loss

## Model and training words

- **token** {tech; tokens} — a chunk of text the model reads, often part of a word. e.g. "un" + "believ" + "able"
- **tokenizer** {tech; tokenization, BPE} — splits text into tokens. e.g. byte-pair encoding
- **embedding** {tech; embeddings} — a vector representing meaning. e.g. used for semantic search
- **context window** {tech} — the most tokens a model can consider at once. e.g. 32,000
- **parameter** {tech; parameters, weights, weight} — a learned number inside the model. e.g. 4B means 4 billion
- **attention** {tech; self-attention} — how tokens gather information from each other. e.g. "it" looks at "animal"
- **query key value** {tech; Q K V} — what a token seeks, offers and passes on. e.g. the three projections
- **transformer** {tech; transformers} — the block-based architecture behind LLMs. e.g. attention plus MLP
- **MLP** {tech; feed-forward network} — the small dense network inside each block. e.g. widen, activate, narrow
- **activation** {tech; ReLU, SwiGLU} — a non-linear function between layers. e.g. ReLU zeroes negatives
- **residual connection** {tech} — add the input back to the output of a layer. e.g. x + f(x)
- **RMSNorm** {tech; LayerNorm, normalisation} — rescales vectors to a stable size. e.g. used before attention
- **RoPE** {tech; positional embedding} — encodes position by rotating queries and keys. e.g. keeps word order
- **backpropagation** {tech; backprop} — computes gradients from output back to input. e.g. loss.backward()
- **epoch** {tech; epochs} — one full pass over the training data. e.g. 3 epochs
- **batch** {tech; batch size} — examples processed together. e.g. 8
- **overfitting** {tech; overfit} — memorising training data and failing on new data. e.g. train loss down, validation up
- **pretraining** {tech} — first training on huge text by next-token prediction. e.g. produces a base model
- **fine-tuning** {tech; fine-tune} — further training on your own examples. e.g. to fix format
- **LoRA** {tech; adapter, adapters} — small low-rank matrices trained on a frozen model. e.g. rank 16
- **QLoRA** {tech} — LoRA with the frozen model held in 4-bit. e.g. fits small GPUs
- **RLHF** {tech; preference tuning} — training from human preferences with reinforcement learning. e.g. "answer A is better"
- **DPO** {tech} — preference training without a separate reward model. e.g. pairs of chosen and rejected
- **PPO** {tech} — policy updates clipped to stay close to the previous policy. e.g. used in RLHF
- **GRPO** {tech} — PPO-like method that scores a group of answers against its average. e.g. math reasoning
- **hallucination** {tech} — fluent but false output. e.g. an invented citation
- **temperature** {tech} — sampling setting for randomness. e.g. 0 is nearly deterministic
- **top-p** {tech; nucleus sampling, top-k} — sample only from the most likely tokens. e.g. p = 0.9
- **chain of thought** {tech} — writing intermediate steps before answering. e.g. "first compute..."
- **distillation** {tech} — training a small model to imitate a big one. e.g. teacher and student
- **mixture of experts** {tech; MoE} — many sub-networks, few used per token. e.g. 2 of 8
- **safetensors** {tech} — a safe file format for model weights. e.g. model.safetensors
- **GGUF** {tech} — model file format used by llama.cpp and Ollama. e.g. Q4_K_M

## Application and search words

- **RAG** {tech; retrieval-augmented generation} — retrieve text first, then answer from it. e.g. answer from policy documents
- **chunk** {tech; chunks, chunking} — a piece of a document stored for retrieval. e.g. 400 tokens
- **vector database** {tech; vector store} — stores embeddings and finds nearest ones. e.g. Qdrant
- **ANN** {tech; approximate nearest neighbour} — fast, slightly inexact similarity search. e.g. HNSW
- **HNSW** {tech} — layered graph index for similarity search. e.g. efSearch trades speed for recall
- **IVF** {tech} — index that searches only the nearest clusters. e.g. nprobe
- **BM25** {tech} — standard keyword ranking formula. e.g. good for exact codes
- **reranker** {tech; cross-encoder, re-rank} — slower, more accurate second scoring step. e.g. top 50 to top 5
- **recall@k** {tech; recall} — share of correct items found in the top k. e.g. recall@5 = 0.82
- **precision** {tech; precision@k} — share of returned items that are correct. e.g. 3 of 5
- **faithfulness** {tech} — whether the answer is supported by the given text. e.g. no invented facts
- **agent** {tech; agents} — a model in a loop that chooses actions. e.g. search, read, answer
- **tool calling** {tech; function calling} — the model asks your code to run a function. e.g. get_weather
- **MCP** {tech; Model Context Protocol} — open standard for connecting tools to AI apps. e.g. a file server
- **prompt injection** {tech} — hostile text that tries to override instructions. e.g. hidden text in a web page
- **eval** {tech; evals, evaluation} — a repeatable test of output quality. e.g. 100 questions

## Inference and hardware words

- **inference** {tech} — using a trained model to produce output. e.g. answering a prompt
- **VRAM** {tech; GPU memory} — memory on the graphics card. e.g. 8 GB on a 3070 Ti
- **bandwidth** {tech; memory bandwidth} — how much data moves per second. e.g. about 608 GB/s on a desktop 3070 Ti
- **FLOPS** {tech; TFLOPS, GFLOPS} — floating-point operations per second. e.g. compute speed
- **CUDA** {tech} — NVIDIA's platform for GPU computing. e.g. PyTorch uses it
- **kernel** {tech; kernels} — a program run on the GPU in many parallel copies. e.g. matrix multiply
- **Triton** {tech} — Python-like language for writing GPU kernels. e.g. fused softmax
- **KV cache** {tech; key-value cache} — stored keys and values of past tokens. e.g. grows with context
- **prefill** {tech} — processing the whole prompt. e.g. compute-heavy
- **decode** {tech; decoding} — producing tokens one at a time. e.g. memory-bound
- **TTFT** {tech; time to first token} — delay before the first token. e.g. 0.5 s
- **TPOT** {tech; ITL, time per output token} — time between output tokens. e.g. 20 ms
- **throughput** {tech} — total work per second. e.g. tokens per second
- **goodput** {tech} — successful requests per second within targets. e.g. excludes timeouts
- **SLO** {tech; service level objective} — a performance promise. e.g. P95 TTFT under 1 s
- **OOM** {tech; out of memory} — the GPU ran out of memory. e.g. context too long
- **quantization** {tech; quantisation, quantized} — storing numbers with fewer bits. e.g. 4-bit
- **BF16** {tech; bfloat16} — a 16-bit number format. e.g. common for weights
- **FP8** {tech} — 8-bit floating point; needs newer GPUs than Ampere. e.g. Hopper
- **continuous batching** {tech} — requests join and leave a batch at every step. e.g. vLLM
- **PagedAttention** {tech; paged attention} — KV cache stored in small blocks. e.g. less waste
- **FlashAttention** {tech} — exact attention computed in tiles to move less data. e.g. faster long prompts
- **speculative decoding** {tech} — a small model drafts, the big one verifies. e.g. several tokens per pass
- **roofline** {tech; compute-bound, memory-bound} — model showing whether compute or memory limits speed. e.g. decode is memory-bound

## Systems and ops words

- **API** {tech} — the defined way programs talk to each other. e.g. POST /chat
- **latency** {tech} — time one request takes. e.g. 800 ms
- **idempotent** {tech; idempotency} — repeating it has no extra effect. e.g. set status to paid
- **load balancer** {tech} — spreads requests over servers. e.g. round robin
- **cache** {tech; caching} — a nearby copy of expensive results. e.g. Redis
- **index** {tech; indexing} — a structure that makes lookup fast. e.g. B-tree
- **sharding** {tech; partitioning} — splitting data across machines. e.g. by user id
- **replication** {tech; replica, replicas} — keeping copies of data or services. e.g. three copies
- **consistency** {tech; eventual consistency} — whether readers see the latest write. e.g. eventual means soon
- **queue** {tech; task queue} — holds work until a worker takes it. e.g. embedding jobs
- **Docker** {tech; container, image} — packages an app with its dependencies. e.g. a Dockerfile
- **Kubernetes** {tech; pod, EKS} — system that runs and restarts containers. e.g. deployments
- **CI/CD** {tech; continuous integration} — automatic testing and release. e.g. GitHub Actions
- **DVC** {tech} — version control for data and pipelines. e.g. dvc repro
- **MLflow** {tech} — tracks experiments and model versions. e.g. log_metric
- **observability** {tech} — seeing inside a system through logs, metrics and traces. e.g. a trace view
- **drift** {tech; data drift} — live data moving away from training data. e.g. new fraud pattern

## More math words

- **set-builder notation** {math} — describes a set by a rule. e.g. {x : x > 0}
- **Cartesian product** {math} — every possible pair from two sets. e.g. all (learning rate, batch) combinations
- **indicator function** {math} — 1 if a condition is true, else 0. e.g. 1[5 > 3] = 1
- **supremum** {math; infimum} — the tightest ceiling (or floor) of a set, reached or not. e.g. numbers below 1 have supremum 1
- **determinant** {math} — how much a matrix scales area or volume. e.g. 0 means flattened
- **invertible** {math; singular} — can be undone; singular means it cannot. e.g. identical rows make a matrix singular
- **span** {math; ; scope=M} — all points reachable by scaling and adding some vectors. e.g. two non-parallel arrows span the plane
- **basis** {math} — a minimal set of directions that reaches everything. e.g. the x and y axes
- **linearly dependent** {math} — one vector can be built from the others. e.g. [2,4] is twice [1,2]
- **null space** {math} — inputs that a matrix sends to zero. e.g. lost information
- **affine transformation** {math; affine} — multiply by a matrix, then shift. e.g. Wx + b
- **projection** {math} — the shadow of one vector on a direction. e.g. closest point on a line
- **norm** {math; norms} — the length of a vector. e.g. ‖[3,4]‖ = 5
- **L1** {math; L2, lasso, ridge} — two ways to measure size: sum of absolute values, or straight-line length. e.g. [3,4] has L1 7 and L2 5
- **PCA** {math; principal component analysis} — rotates data so the first axes keep the most spread. e.g. 2D plot of embeddings
- **residual** {math; residuals} — actual value minus predicted value. e.g. 10 − 8 = 2
- **integral** {math; integrals} — total built from tiny slices. e.g. area under a curve
- **expected value** {math; expectation} — average outcome weighted by probability. e.g. a fair die gives 3.5
- **Lagrange multiplier** {math} — turns a constraint into a penalty with a price. e.g. used in constrained optimization
- **Bayes' rule** {math; Bayes} — updates a probability when evidence arrives. e.g. fraud alert precision
- **log probability** {math; log probabilities, logprob} — the logarithm of a probability; safe to add. e.g. ln 0.5 = −0.69
- **distribution** {math; distributions} — how likely each value is. e.g. the bell curve
- **Gaussian** {math; normal distribution} — the bell-shaped distribution. e.g. mean 0, variance 1
- **standard deviation** {math} — typical distance from the mean, in the original units. e.g. square root of variance
- **covariance** {math} — whether two variables move together. e.g. positive when both rise
- **correlation** {math} — covariance rescaled to between −1 and 1. e.g. 0.9 is a strong straight-line link
- **marginal** {math} — probability of one variable ignoring the others. e.g. sum a table's rows
- **estimator** {math; estimators} — a recipe that guesses a quantity from a sample. e.g. the sample mean
- **bootstrap** {math} — resample your results many times to measure uncertainty. e.g. 1,000 resamples

## More model and training words

- **chat template** {tech} — the exact markers that wrap system, user and assistant text. e.g. a mismatch gives garbled output
- **base model** {tech} — a pretrained model before instruction training. e.g. continues text
- **post-training** {tech; supervised fine-tuning, SFT} — training after pretraining that shapes behaviour. e.g. example chats
- **greedy decoding** {tech; greedy} — always take the most likely token. e.g. temperature near 0
- **structured output** {tech; constrained decoding} — force output to match a schema. e.g. valid JSON
- **causal mask** {tech; masked attention, causal attention} — hides future tokens. e.g. token 3 cannot see token 4
- **attention head** {tech; multi-head attention, heads} — one of several parallel attention calculations. e.g. 12 heads
- **GQA** {tech; grouped-query attention} — query heads share fewer key and value heads. e.g. smaller cache
- **autoregressive** {tech} — each output becomes the next input. e.g. text generation
- **broadcasting** {math} — stretching size-1 dimensions so shapes match. e.g. (4,1) + (3,) gives (4,3)
- **autograd** {tech; computation graph} — PyTorch's record of operations used to compute gradients. e.g. loss.backward()
- **Adam** {tech; AdamW, optimizer} — optimizer with a step size per weight. e.g. the usual default is AdamW
- **EMA** {math; exponential moving average} — average that weights recent values most. e.g. smooth loss curve
- **warmup** {tech; learning rate schedule, warm up} — start with a small learning rate and raise it. e.g. first 100 steps
- **gradient accumulation** {tech} — add gradients over several small batches before updating. e.g. 8 × batch 2
- **vanishing gradient** {math; exploding gradient} — signals shrink to nothing or blow up through many layers. e.g. why normalisation helps
- **checkpoint** {tech; checkpoints} — saved model state. e.g. resume training
- **transfer learning** {tech} — reuse a pretrained model for a new task. e.g. train only the head
- **ensemble** {tech; ensembles} — average several models. e.g. bagging
- **convolutional network** {tech; CNN} — slides small filters over an image. e.g. edge detector
- **adversarial example** {tech} — input changed slightly to fool a model. e.g. invisible pixel noise
- **data loader** {tech} — feeds batches to training. e.g. parallel workers
- **data leakage** {tech; leakage} — test information reaching training. e.g. scaler fitted on all data
- **baseline** {tech} — the simple result you must beat. e.g. a good prompt
- **ablation** {tech} — remove one part to see if it mattered. e.g. no reranker
- **contrastive learning** {tech} — pull matching pairs together, push others apart. e.g. embedding training

## More search and inference words

- **hybrid search** {tech; hybrid retrieval} — combine keyword and vector search. e.g. BM25 plus embeddings
- **Reciprocal Rank Fusion** {tech; RRF} — merge ranked lists using positions only. e.g. 1/(60 + rank)
- **product quantization** {tech; binary quantization, scalar quantization} — ways to shrink stored vectors. e.g. 4× to 32× smaller
- **TF-IDF** {tech; IDF} — favours words frequent here and rare elsewhere. e.g. error codes score high
- **inverted index** {tech; posting list} — map from word to the documents containing it. e.g. "refund" → 3, 8
- **MRR** {tech; nDCG} — scores for how high good results appear. e.g. first hit at rank 2 gives 0.5
- **runtime** {tech; serving engine} — software that runs a model for requests. e.g. vLLM
- **prefix caching** {tech; RadixAttention} — reuse the cache for identical beginnings. e.g. shared system prompt
- **chunked prefill** {tech} — process a long prompt in pieces. e.g. others keep streaming
- **static batching** {tech} — wait for the whole batch to finish before adding requests. e.g. wasted slots
- **preempt** {tech; preemption} — pause a request to free memory. e.g. resumed later
- **calibration** {tech} — using sample data to set quantization scales. e.g. GPTQ
- **Amdahl's law** {math} — the part you do not speed up limits the gain. e.g. 50% at 10× gives 1.8×
- **torch.compile** {tech; kernel fusion} — merges operations into faster GPU programs. e.g. slow first call
- **tensor parallelism** {tech; pipeline parallelism, context parallelism, expert parallelism} — ways to split one model over several GPUs. e.g. by matrix, layer or sequence
- **WSL2** {tech} — Linux running inside Windows. e.g. Ubuntu terminal
- **SSH** {tech} — secure remote terminal. e.g. ssh user@server

## More systems words

- **timeout** {tech; timeouts} — give up after a set wait. e.g. 30 s
- **backpressure** {tech; load shedding} — slow or reject callers when overloaded. e.g. HTTP 429
- **circuit breaker** {tech} — stop calling a failing service for a while. e.g. open after 5 errors
- **consensus** {tech; Raft, Paxos, leader election} — machines agreeing despite failures. e.g. choosing a leader
- **lease** {tech; fencing token; scope=S} — a lock that expires, guarded by a rising number. e.g. 10 s lease
- **quorum** {tech; quorums} — enough copies must answer. e.g. 2 of 3
- **CAP** {tech; PACELC} — during a network split, pick consistency or availability. e.g. bank versus feed
- **write-ahead log** {tech; WAL} — record a change before applying it. e.g. crash recovery
- **MVCC** {tech} — keep row versions so readers do not block writers. e.g. PostgreSQL
- **B-tree** {tech} — wide sorted tree used for database indexes. e.g. few page reads
- **LSM-tree** {tech; memtable, SSTable, compaction} — buffer writes, flush sorted files, merge later. e.g. write-heavy stores
- **Bloom filter** {tech; Bloom filters} — says "definitely not" or "maybe". e.g. skip a file
- **object storage** {tech} — store whole files by name. e.g. S3
- **checksum** {tech; checksums} — a fingerprint to detect corruption. e.g. SHA-256
- **CDN** {tech} — servers near users that cache content. e.g. images
- **signed URL** {tech; signed URLs} — temporary permission link to a file. e.g. direct upload
- **WebSocket** {tech; WebSockets, SSE, long polling} — ways a server pushes updates. e.g. token streaming uses SSE
- **geohash** {tech; H3, S2} — turns a location into a key you can index. e.g. nearby search
- **HyperLogLog** {tech; count-min sketch} — small structures that estimate counts. e.g. unique visitors
- **rate limit** {tech; rate limiter, rate limiting} — cap requests per user per time. e.g. 60 a minute
- **canary** {tech} — release to a little traffic first. e.g. 5% of users
- **rollback** {tech; roll back} — return to the previous version. e.g. after a bad release
- **RPO** {tech; RTO} — how much data you may lose, and how long you may be down. e.g. 5 minutes, 1 hour
- **trace** {tech; traces; scope=SRI} — the path of one request through all parts. e.g. retrieval then model

---

# Appendix A: Course index (every lesson and where it is covered)


## AI Engineering (43 lessons)


### 01 Start here: the AI engineering map

- 01.01 What AI engineering is → E-01
- 01.02 The AI engineering stack → E-01
- 01.03 One model call, end to end → E-01

### 02 Embeddings and retrieval

- 02.01 From data to vectors → E-02
- 02.02 Vector embeddings and semantic space → E-02
- 02.03 Matching storage to your workload → E-03
- 02.04 Vector compression → E-03
- 02.05 Compression and quantization → E-03
- 02.06 Vector search → E-04
- 02.07 Indexing techniques that make vector search scale → E-04
- 02.08 Search execution from query to result → E-05
- 02.09 Inside a vector database → E-05

### 03 LLM foundations

- 03.01 What a large language model does → E-06
- 03.02 How LLMs learn and generate text → E-06
- 03.03 LLM text generation → E-07
- 03.04 Making a model useful → E-07
- 03.05 Retrieval-augmented generation → E-08

### 04 LLM internals

- 04.01 Positional embeddings → E-10
- 04.02 Attention → E-09
- 04.03 Transformer architecture → E-10
- 04.04 KV Cache → E-12
- 04.05 What attention changes → E-09

### 05 Transformer walkthrough

- 05.01 Masked attention → E-09
- 05.02 Multi-head attention → E-09
- 05.03 Trace the shapes through a transformer → E-11

### 06 LLM optimizations

- 06.01 Paged attention → E-13
- 06.02 Mixture of experts → E-14
- 06.03 FlashAttention → E-13
- 06.04 Work through a KV-cache allocation → E-12

### 07 Model tradeoffs

- 07.01 Quantization → E-15
- 07.02 Sparse attention → E-15
- 07.03 Teaching a smaller model → E-15
- 07.04 Speculative decoding → E-16
- 07.05 Match the optimization to the bottleneck → E-16

### 08 Reasoning and verification

- 08.01 Reasoning models with human feedback → E-17
- 08.02 Chain of thought → E-17
- 08.03 Tool usage in LLMs → E-18
- 08.04 Tree of thought → E-17
- 08.05 Diagnose four reasoning failures → E-18

### 09 MCP and agents

- 09.01 Context engineering → E-19
- 09.02 The agent loop → E-19
- 09.03 Model Context Protocol → E-19
- 09.04 Build an agent plan you can check → E-19

## AI Research (108 lessons)


### 01 Math Fundamentals

- 01.01 Functions → R-01
- 01.02 Derivatives → R-01
- 01.03 Vectors → R-04
- 01.04 Gradients → R-01
- 01.05 Matrices → R-04
- 01.06 Derivation Rules & Examples → R-01
- 01.07 The Chain Rule → R-01
- 01.08 Backprop in Python → R-02
- 01.09 The Jacobian Matrix → R-02
- 01.10 Hadamard Product (Element-wise Op) → R-02
- 01.11 Entropy & Information Theory → R-03
- 01.12 KL Divergence → R-03
- 01.13 Singular Value Decomposition (SVD) → R-04
- 01.14 Moving Averages (EMA) → R-04
- 01.15 More Math Lessons → R-04

### 02 Core AI Intuitions

- 02.01 Similarity With Dot Product → R-05
- 02.02 Softmax Probabilities → R-05
- 02.03 Tensor Broadcasting → R-05
- 02.04 L1 vs L2 Norms → R-05

### 03 PyTorch Fundamentals

- 03.01 Creating Tensors → R-06
- 03.02 Matrix Multiplication → R-06
- 03.03 Transposing Tensors → R-06
- 03.04 flatten, reshape, view, squeeze, unsqueeze → R-07
- 03.05 Indexing and Slicing → R-07
- 03.06 cat, stack → R-07
- 03.07 Special Tensors (eye, rand, arange, linspace) → R-06
- 03.08 A complete tensor workflow → R-07
- 03.09 7 PyTorch Tasks (Advanced) → R-07

### 04 TensorFlow Fundamentals

- 04.01 Simple Linear Model → R-08
- 04.02 Convolutional Neural Network → R-08
- 04.03 Pretty Tensor → R-08
- 04.04 Layers API → R-08
- 04.05 Keras API → R-08
- 04.06 Save & Restore → R-08
- 04.07 Ensemble Learning → R-08
- 04.08 CIFAR-10 → R-08
- 04.09 Inception Model → R-09
- 04.10 Transfer Learning → R-09
- 04.11 Video Data → R-09
- 04.12 Fine-Tuning → R-09
- 04.13 Adversarial Examples → R-10
- 04.14 Adversarial Noise for MNIST → R-10
- 04.15 Visual Analysis → R-10
- 04.16 Visual Analysis for MNIST → R-10
- 04.17 Deep Dream → R-10
- 04.18 Style Transfer → R-10
- 04.19 TensorFlow GPU vs CPU → R-11
- 04.20 Reinforcement Learning → R-11
- 04.21 Estimator API → R-11
- 04.22 TFRecords & Dataset API → R-11
- 04.23 Hyper-Parameter Optimization → R-11
- 04.24 Natural Language Processing → R-11
- 04.25 Machine Translation → R-11
- 04.26 Image Captioning → R-11
- 04.27 Time-Series Prediction → R-11

### 05 Neural Network from Scratch

- 05.01 Single Neuron From Scratch → R-12
- 05.02 Building a Layer → R-12
- 05.03 Implementing a Network → R-12
- 05.04 RMSNorm → R-13
- 05.05 Learning Rate, Decay → R-13
- 05.06 Adam Optimizer → R-13
- 05.07 Neural Network From Scratch → R-12

### 06 Transformers

- 06.01 Attention Mechanism Explained → R-14
- 06.02 Self Attention from Scratch → R-14
- 06.03 GPT From Scratch → R-14

### 07 Reinforcement Learning

- 07.01 Agents & Environments → R-15
- 07.02 Policy Gradients (REINFORCE) → R-15
- 07.03 Deep Q-Learning (DQN) → R-16
- 07.04 PPO, LLM Reasoning, Importance Ratio, Advantage → R-16
- 07.05 Qwen 3 GSPO & DeepSeek GRPO — LLM Reasoning → R-16

### 08 LLM From Scratch

- 08.01 Llama 4 From Scratch → R-17
- 08.02 DeepSeek V3 From Scratch → R-17
- 08.03 Qwen 3 From Scratch → R-17
- 08.04 Self-Study LLM → R-17

### 09 Write Research Paper

- 09.01 Code, Write & Publish AI Research Paper → R-28

### 10 How to Fine-Tune Models

- 10.01 Why Fine-Tune? → R-19
- 10.02 LoRA & QLoRA → R-20
- 10.03 Data Preparation → R-21
- 10.04 Training & Hyperparameters → R-21
- 10.05 Evaluation & Deployment → R-22

### 11 MLOps

- 11.01 Introduction to MLOps → R-23
- 11.02 Git & GitHub → R-23
- 11.03 Python OOP for MLOps → R-23
- 11.04 Data Versioning with DVC → R-24
- 11.05 ML Pipeline with DVC & AWS S3 → R-24
- 11.06 MLflow | Experiment Tracking → R-24
- 11.07 Continuous Integration → R-25
- 11.08 Docker → R-25
- 11.09 Project: Vehicle Insurance Domain → R-23
- 11.10 MongoDB Setup & Notebook Experiment → R-23
- 11.11 Data Ingestion Component → R-26
- 11.12 Data Validation & Transformation → R-26
- 11.13 Model Evaluation & AWS S3 → R-26
- 11.14 Building ML App with FastAPI → R-25
- 11.15 Complete CI/CD on AWS → R-25
- 11.16 Kubernetes Part 1 → R-27
- 11.17 Project: First Kubernetes Deployment → R-27
- 11.18 Prometheus & Grafana → R-27
- 11.19 Project: Prometheus-Grafana on Kubernetes → R-27
- 11.20 Capstone Project: End-to-End MLOps → R-27
- 11.21 Experiment Tracking with MLflow & DagsHub → R-24
- 11.22 App Building & Automation with DVC → R-24
- 11.23 CI/CD Implementation (Capstone) → R-25
- 11.24 EKS Cluster Deployment → R-27
- 11.25 Prometheus-Grafana on EKS → R-27

### 12 Bonus

- 12.01 Train LLM — Sequence Length vs Batch Size → R-18
- 12.02 SwiGLU: two projections and a gate → R-18
- 12.03 Tiny Recursive Model: repeated updates → R-18

## Inference Engineering (55 lessons)


### IN Introduction

- IN-01 What Is Inference & Inference Engineering? → I-01
- IN-03 The Inference Stack — Model to GPU to Production → I-01
- IN-04 Levels of Inference Engineering → I-01

### 00 Foundations

- 00-01 Math for Memory, Throughput & Speedups → I-02
- 00-02 Vectors, Matrices & Tensor Shapes → I-02
- 00-03 Dot Products, Softmax & Attention Math → I-02
- 00-04 Probability, Sampling & Benchmark Statistics → I-03
- 00-05 Python & PyTorch for Inference → I-04
- 00-06 Transformer Architecture Refresher → I-02
- 00-07 Linux, SSH & Remote GPU Machines → I-04
- 00-08 CUDA, Drivers, PyTorch & GPU Compatibility → I-04
- 00-09 Lab — Build Your Inference Engineering Setup → I-04

### 01 First model

- 01-01 Choose & Download an Open Model → I-05
- 01-02 Load, Tokenize & Inspect the Model → I-05
- 01-03 Generate & Stream Your First Tokens → I-05
- 01-04 Watch GPU Memory, Utilization & Power → I-05
- 01-05 Serve the Model Over HTTP → I-06
- 01-06 Lab — Build a Reproducible GPU Inference Server → I-06

### Section 02

- 02-01 Trace the Transformer Forward Pass → I-07
- 02-02 Q, K, V & Causal Attention During Inference → I-07
- 02-05 Build a Tiny Autoregressive Generation Loop → I-07

### Section 03

- 03-01 Why Autoregressive Generation Recomputes Work → I-08
- 03-04 Build a KV Cache → I-08

### Section 04

- 04-01 TTFT, TPOT, ITL, E2E & Throughput → I-09
- 04-05 P50, P95, P99 & Variance → I-03
- 04-06 Goodput, SLOs & Failure Rates → I-09

### Section 05

- 05-05 Find Saturation, SLO Failure & OOM Boundaries → I-10

### Section 07

- 07-03 Continuous Batching → I-11

### Section 08

- 08-03 PagedAttention → I-11

### Section 10

- 10-02 Chunked Prefill & Choosing the Chunk Size → I-12
- 10-05 Automatic Prefix Caching → I-12
- 10-07 RadixAttention, Eviction & Cache Churn → I-12

### Section 11

- 11-02 BF16, FP8, INT8 & 4-Bit Inference → I-13
- 11-03 AWQ, GPTQ & SmoothQuant → I-13
- 11-05 KV Cache Quantization → I-13

### Section 12

- 12-03 Nsight Systems → I-14
- 12-04 Nsight Compute → I-14
- 12-07 Compute-Bound vs Memory-Bound & the Roofline Model → I-14

### Section 13

- 13-02 Triton Programming Model → I-15

### Section 14

- 14-02 Tiled Attention & Online Softmax → I-15
- 14-03 FlashAttention → I-15

### Section 15

- 15-02 torch.compile & Kernel Fusion → I-16
- 15-04 CUDA Graph Capture & Replay → I-16

### Section 16

- 16-02 Draft Models, Target Models & Parallel Verification → I-17
- 16-06 Medusa, EAGLE & Multi-Token Prediction → I-17

### Section 17

- 17-02 vLLM vs SGLang Architecture → I-18
- 17-03 TensorRT-LLM & Hardware-Specific Optimization → I-18
- 17-04 llama.cpp & Edge-Oriented Runtimes → I-18

### Section 18

- 18-03 Tensor Parallelism → I-19
- 18-06 Pipeline Parallelism → I-19
- 18-08 Context Parallelism → I-19

### Section 19

- 19-01 How MoE Inference Differs From Dense Models → I-20
- 19-03 Expert Parallelism & Expert Placement → I-20

### Section 21

- 21-01 Why Separate Prefill and Decode → I-21

### Section 26

- 26-02 Multi-LoRA Serving → I-22

## System Design (200 lessons)


### 01 Foundations

- 01.01 Requirements clarification → S-01
- 01.02 Logical system design → S-01
- 01.03 Non-functional requirements → S-01
- 01.04 System design tradeoffs → S-01
- 01.05 Availability, durability, consistency, cost → S-01
- 01.06 Back-of-the-envelope capacity planning → S-01
- 01.07 How a server handles many requests → S-02
- 01.08 Horizontal vs vertical scaling → S-02
- 01.09 Monolith vs microservices → S-02
- 01.10 Repository pattern → S-02
- 01.11 Extensible data modeling → S-02
- 01.12 Cost-aware architecture → S-02
- 01.13 When not to add infrastructure → S-02

### 02 APIs

- 02.01 API design contracts → S-03
- 02.02 Service-to-service communication → S-03
- 02.03 HTTP, REST, and gRPC → S-03
- 02.04 TCP vs UDP → S-03
- 02.05 API gateway vs load balancer → S-04
- 02.06 Load balancers → S-04
- 02.07 Consistent-hashing load balancing → S-04
- 02.08 Event contracts → S-03
- 02.09 Retries, timeouts, and idempotency → S-04
- 02.10 Batching → S-04
- 02.11 Backpressure → S-04
- 02.12 Tail latency → S-04
- 02.13 Load shedding → S-04

### 03 Data modeling and SQL

- 03.01 Relational database design → S-05
- 03.02 a key-value store on SQL → S-05
- 03.03 Database indexing → S-05
- 03.04 B-tree → S-05
- 03.05 Query planning → S-05
- 03.06 Database locking and isolation → S-06
- 03.07 MVCC → S-06
- 03.08 Database WAL and recovery → S-06
- 03.09 Database ticket servers → S-06
- 03.10 Relational database scaling → S-06
- 03.11 Online indexing → S-06
- 03.12 Schema evolution → S-06
- 03.13 Soft delete → S-06

### 04 NoSQL, partitioning and IDs

- 04.01 NoSQL decision boundaries → S-07
- 04.02 Document vs key-value stores → S-07
- 04.03 Columnar vs wide-column stores → S-07
- 04.04 Graph database decision boundary → S-07
- 04.05 Sharding and partitioning → S-07
- 04.06 Hot partitions → S-07
- 04.07 Consistent hashing → S-07
- 04.08 Distributed ID generation → S-08
- 04.09 UUID, ObjectId, and Snowflake → S-08
- 04.10 Snowflake ID design → S-08
- 04.11 Clock skew and ID ordering → S-08
- 04.12 Keyset pagination → S-08
- 04.13 Bloom filters → S-08
- 04.14 Hot and cold storage, archival → S-08

### 05 Caching

- 05.01 Caching layers → S-09
- 05.02 Distributed cache design → S-09
- 05.03 Cache eviction policies → S-09
- 05.04 TTL expiration and cache reapers → S-09
- 05.05 Cache concurrency control → S-09
- 05.06 Cache availability and database fallback → S-09

### 06 Distributed coordination

- 06.01 Distributed systems foundations → S-10
- 06.02 Consistency models → S-10
- 06.03 Replication → S-10
- 06.04 CAP and PACELC → S-10
- 06.05 Clocks and ordering → S-10
- 06.06 Consensus → S-11
- 06.07 Leader election → S-11
- 06.08 Distributed locks and leases → S-11
- 06.09 Redis Redlock and fencing tokens → S-11
- 06.10 Circuit breakers and timeouts → S-11
- 06.11 Gossip protocol → S-11
- 06.12 Metadata service and node discovery → S-11
- 06.13 Distributed hash tables → S-11

### 07 Storage engines

- 07.01 Storage engine design constraints → S-12
- 07.02 Storage engine tradeoffs → S-12
- 07.03 A file-backed dictionary → S-12
- 07.04 Custom binary file format → S-12
- 07.05 Byte-range indexed object storage → S-12
- 07.06 Immutable versioned data files → S-12
- 07.07 Log-structured storage → S-12
- 07.08 Bitcask storage engine → S-12
- 07.09 LSM-tree storage engine → S-13
- 07.10 Memtable, WAL, and SSTable → S-13
- 07.11 LSM read path: Bloom filters and sparse index → S-13
- 07.12 Compaction and amplification → S-13
- 07.13 Object storage vs database → S-14
- 07.14 S3 object storage architecture → S-14
- 07.15 Range partitioning vs consistent hashing for storage → S-14
- 07.16 Partition manager and map table → S-14
- 07.17 Metadata database for object storage → S-14
- 07.18 Append-only stream layer → S-14
- 07.19 Durability and replication → S-14
- 07.20 End-to-end checksums → S-14

### 08 Async and streams

- 08.01 Delegation and async work → S-15
- 08.02 Task queue vs event stream → S-15
- 08.03 Event bus for product events → S-15
- 08.04 Queue lag → S-15
- 08.05 Distributed task scheduler → S-15
- 08.06 Postgres SKIP LOCKED work queue → S-15
- 08.07 DAG workflow orchestration → S-16
- 08.08 Rule engine and trigger framework → S-16
- 08.09 Fanout patterns → S-16
- 08.10 Flash sale inventory locking → S-16

### 09 Search and retrieval

- 09.01 Information retrieval system design → S-17
- 09.02 Inverted index and posting lists → S-17
- 09.03 Boolean and tiered search → S-17
- 09.04 TF-IDF relevance scoring → S-17
- 09.05 BM25 production ranking → S-17
- 09.06 Stop words and champion lists → S-17
- 09.07 Query understanding pipeline → S-18
- 09.08 Search feedback and relevance signals → S-18
- 09.09 Search evaluation metrics → S-18
- 09.10 Search index synchronization → S-18
- 09.11 Search index sharding → S-18
- 09.12 Crawler and indexing pipeline → S-18
- 09.13 Vector search and hybrid retrieval → S-17
- 09.14 autocomplete → S-18
- 09.15 did-you-mean and spell correction → S-18
- 09.16 related searches → S-18
- 09.17 recent searches → S-18

### 10 Analytics and sketches

- 10.01 Counting at scale → S-19
- 10.02 View counting at scale → S-19
- 10.03 Impression counting → S-19
- 10.04 HyperLogLog cardinality estimation → S-19
- 10.05 Mergeable sketches for analytics → S-19
- 10.06 Bucketed time-window aggregation → S-20
- 10.07 Raw events vs derived analytics → S-20
- 10.08 Count-min sketch → S-19
- 10.09 Top-k heavy hitters → S-19
- 10.10 Reservoir sampling → S-19
- 10.11 t-digest quantile sketch → S-20
- 10.12 Streaming percentile analytics → S-20
- 10.13 live reactions at high throughput → S-20

### 11 Realtime, social and feeds

- 11.01 Realtime database and WebSocket scaling → S-21
- 11.02 WebSockets vs SSE vs long polling → S-21
- 11.03 Social network database modeling → S-21
- 11.04 Social graph: follows and FlockDB → S-21
- 11.05 Feed generation: push, pull, hybrid → S-21
- 11.06 a newly-unread indicator → S-21
- 11.07 Hashtag extraction and tag store → S-21
- 11.08 Reaction modeling → S-21
- 11.09 photo tagging coordinates → S-21
- 11.10 live commentary → S-21

### 12 Geo, matching and recommendations

- 12.01 Nearby geospatial search → S-22
- 12.02 Geohash prefix spatial index → S-22
- 12.03 Grid systems: H3, S2, geohash → S-22
- 12.04 Redis GEO hot path → S-22
- 12.05 Geofencing: point in polygon → S-22
- 12.06 Ray casting point in polygon → S-22
- 12.07 Seen filtering: Bloom vs exact sets → S-22
- 12.08 Matching and recommendation algorithms → S-22

### 13 Media, files and CDN

- 13.01 Direct-to-object-storage upload → S-23
- 13.02 Image CDN and resizing → S-23
- 13.03 An avatar service → S-23
- 13.04 Video upload: signed URLs and multipart → S-23
- 13.05 Video transcoding pipeline → S-23
- 13.06 Adaptive bitrate and the CDN decider → S-23
- 13.07 Signed URLs, DRM, and video security → S-23
- 13.08 Live streaming, WebRTC, and latency → S-23
- 13.09 Remote file sync design → S-23
- 13.10 Fixed-block chunking and content addressing → S-23
- 13.11 Blocklist versioned file metadata → S-23

### 14 Reliability and operations

- 14.01 Observability for distributed systems → S-24
- 14.02 SLOs and error budgets → S-24
- 14.03 Incident response → S-24
- 14.04 Deployment and migration safety → S-25
- 14.05 Database migration safety → S-25
- 14.06 Parallel monolith read drain → S-25
- 14.07 Backups and restore → S-25
- 14.08 Disaster recovery → S-25
- 14.09 Data retention, deletion, and privacy → S-25
- 14.10 Security and abuse prevention → S-25
- 14.11 Rate limiter placement and keys → S-25
- 14.12 Sliding window rate limiter → S-25
- 14.13 Multi-tenant design → S-25

### 15 Service and data designs

- 15.01 a URL shortener, one machine → S-26
- 15.02 rate limiting and abuse prevention → S-26
- 15.03 a URL shortener at scale → S-26
- 15.04 a product listing → S-26
- 15.05 a collaborative editor → S-26
- 15.06 an object store (S3) → S-26
- 15.07 a Kafka-style log → S-26

### 16 Product designs

- 16.01 a notification system → S-27
- 16.02 a ticket booking system → S-27
- 16.03 a payment system → S-27
- 16.04 a search service → S-27
- 16.05 a recommendation system → S-27
- 16.06 chat and messaging → S-27
- 16.07 a social feed → S-27
- 16.08 nearby search → S-27

### 17 Media and operations designs

- 17.01 ride matching → S-28
- 17.02 a video platform → S-28
- 17.03 a file sync service → S-28
- 17.04 observability and SLOs → S-28
- 17.05 a database migration → S-28
- 17.06 a photo-sharing interview → S-28

### 18 Case studies

- 18.01 Instagram's first architecture → S-29
- 18.02 Stripe's idempotency keys → S-29
- 18.03 how Discord stores trillions of messages → S-29
- 18.04 Amazon Dynamo, the paper → S-29
- 18.05 GitLab's database incident → S-29

## ML Math (47 lessons)


### 01 Sets

- 01.01 Introduction to set theory → M-01
- 01.02 Set operations → M-01
- 01.03 Properties of sets → M-01

### 02 Logic

- 02.01 Statements, predicates and truth → M-02
- 02.02 Conditional logic → M-02
- 02.03 Boolean algebra → M-02

### 03 Linear systems

- 03.01 Lines, planes and geometric constraints → M-03
- 03.02 Determinants and singularity → M-03
- 03.03 Solving linear systems by row reduction → M-03
- 03.04 Matrix invertibility → M-03
- 03.05 Affine transformations → M-03

### 04 Spaces

- 04.01 Vectors, spans and dependence → M-04
- 04.02 Subspaces, columns and null spaces → M-04
- 04.03 Bases as coordinate systems → M-04
- 04.04 Dimension, rank and nullity → M-04

### 05 Spectral

- 05.01 Invariant directions and spectra → M-05
- 05.02 Spectral decomposition → M-05

### 06 Projection

- 06.01 Geometry from inner products → M-06
- 06.02 Orthogonal structure → M-06
- 06.03 Projection and orthonormalization → M-06

### 07 Low rank

- 07.01 Curvature and quadratic objectives → M-07
- 07.02 Singular value decomposition → M-07

### 08 Applications

- 08.01 Residual minimization → M-08
- 08.02 Linear regression → M-08
- 08.03 Principal component analysis → M-08

### 09 Calculus

- 09.01 Geometry of multivariable surfaces → M-09
- 09.02 Local change in many variables → M-09
- 09.03 Gradients and vector-valued maps → M-09
- 09.04 Jacobians and local approximation → M-10
- 09.05 Matrix calculus → M-10
- 09.06 From partitions to volume → M-11
- 09.07 Integration over two variables → M-11
- 09.08 Constrained and unconstrained optimization → M-11

### 10 Probability

- 10.01 Probability rules and Bayesian updating → M-12
- 10.02 Continuous random variables → M-13
- 10.03 Transforming random variables → M-13
- 10.04 Moments, means and variability → M-13
- 10.05 Discrete probability distributions → M-13
- 10.06 Continuous probability distributions → M-13

### 11 Joint random variables

- 11.01 Two discrete variables → M-14
- 11.02 Two continuous variables → M-14
- 11.03 Moments of joint distributions → M-14
- 11.04 Covariance and correlation → M-14
- 11.05 Gaussian combinations → M-14

### 12 Inference

- 12.01 Sampling behavior and estimators → M-15
- 12.02 Likelihood-based estimation → M-15
- 12.03 Interval estimation → M-15
## Other materials seen on the site

- **Interactive labs (16):** Math Decoder, Agent Control Room, Latency Numbers, Tokenizer and Context, RAG Chunking and Retrieval, Inference Memory and KV Cache, Fanout Scale, Eval Confidence, Gradient Descent, Sampling Playground, Timeout Architect, How AI remembers, Daily Planner, Model Router and Pareto Explorer, PDF-to-RAG Readiness Scan, Memory workbench.
- **Math Decoder:** a course and notation library for reading equations aloud.
- **Inference reference sections:** glossary (about 270 terms), tools and repositories (40 tools), papers and systems (35 papers), books (11), articles, community, handwritten notes, labs and capstones, interview questions, production systems, hardware guide, research radar, careers, people.
- **Inference papers, in the site's reading order:** Attention Is All You Need; Scaling Laws for Neural Language Models; RMSNorm; FlashAttention; GQA; Orca; Speculative Decoding (Leviathan); ZeRO; DeepSeek-V2; PagedAttention; FlashAttention-2; Ring Attention; EAGLE-3; SuffixDecoding; Defeating Nondeterminism in LLM Inference; Scaling LLM Test-Time Compute; From Tensor Buffer to Distributed Memory Hierarchy; vAttention; MInference; Native Sparse Attention; Hardware-Efficient Attention for Fast Decoding; MegaScale-Infer; Arctic Inference; On Evaluating Performance of LLM Inference Serving Systems; Inference economics of language models; MoBA; DeepSeek-V3.2; Gated Delta Networks; Prefill-as-a-Service; FP4 quantization; DeepSeek-V4; Kimi Linear; Mamba-3; DeepSeek-V4.1-Flash; Morphing into Hybrid Attention Models.
- **Inference books:** Inference Engineering (Kiely); The Physics of LLM Inference (Arledge); Programming Massively Parallel Processors; Machine Learning Systems I and II (Reddi); Efficient Processing of Deep Neural Networks (Sze); Systems Performance (Gregg); Computer Architecture: A Quantitative Approach; Deep Learning Systems (Rodriguez); ML Systems: Design and Implementation (OpenMLSys); AI Engineering (Huyen); LLM Engineer's Handbook.
- **Free books and courses the site points to:** How To Scale Your Model (jax-ml); Modern GPU Programming for MLSys (mlc.ai); MIT 6.5940 TinyML (hanlab.mit.edu).
- **AI Engineering library:** books; who to follow; papers (21); blogs (45); articles (35); newsletters (41); communities (31); tools and practice (34); media and video (40).
- **Other areas:** open robotics, daily papers, papers, roadmaps, blog, knowledge graph, startups, ideas, jobs, communities.
- **Listed as launching next (not yet open):** robot arm, reinforcement learning, LLM training, diffusion, LLM finetuning, open robotics, agents and harness, FDE for AI, AI hacking and safety.
- **Not covered here:** the individual items inside the site's library, labs and reference pages; pages for paid lessons were not read. Only lesson titles and listings were used.

---

# Appendix B: All free sources

"repository confirmed" = the GitHub repository answered a request. "seen" = the address appeared in a web search while writing (16 December 2026). "check" = a well-known address written from prior knowledge and not opened; run the link checker in the build spec.

| Source | Address | Status |
|---|---|---|
| Book of Proof | https://richardhammack.github.io/BookOfProof/ | check |
| Mathematics for Machine Learning | https://mml-book.github.io/ | seen |
| Immersive Linear Algebra | https://immersivemath.com/ila/index.html | check |
| 3Blue1Brown linear algebra | https://www.3blue1brown.com/?topic=linear-algebra | check |
| Setosa: eigenvectors | https://setosa.io/ev/eigenvectors-and-eigenvalues/ | check |
| d2l.ai | https://d2l.ai | seen |
| Setosa: PCA | https://setosa.io/ev/principal-component-analysis/ | check |
| 3Blue1Brown calculus | https://www.3blue1brown.com/?topic=calculus | check |
| Paul's Online Math Notes | https://tutorial.math.lamar.edu/ | check |
| The Matrix Calculus You Need for Deep Learning | https://explained.ai/matrix-calculus/ | seen |
| Seeing Theory | https://seeing-theory.brown.edu/ | seen |
| OpenIntro Statistics | https://www.openintro.org/book/os/ | check |
| Hugging Face LLM course | https://huggingface.co/learn/llm-course | check |
| LLM Visualization | https://bbycroft.net/llm | check |
| Sentence-Transformers | https://www.sbert.net | check |
| Pinecone Learn | https://www.pinecone.io/learn/ | check |
| FAISS wiki | https://github.com/facebookresearch/faiss/wiki | repository confirmed |
| Qdrant documentation | https://qdrant.tech/documentation/ | check |
| DeepLearning.AI: retrieval optimization | https://deeplearning.ai/short-courses/retrieval-optimization-from-tokenization-to-vector-quantization | seen |
| HNSW paper | https://arxiv.org/abs/1603.09320 | check |
| pgvector | https://github.com/pgvector/pgvector | repository confirmed |
| Stanford IR book | https://nlp.stanford.edu/IR-book/ | check |
| Karpathy, Neural Networks: Zero to Hero | https://karpathy.ai/zero-to-hero.html | check |
| Stanford CS336 | https://cs336.stanford.edu | seen |
| RLHF Book | https://rlhfbook.com/ | seen |
| Ragas documentation | https://docs.ragas.io | check |
| The Illustrated Transformer | https://jalammar.github.io/illustrated-transformer/ | seen |
| Transformer Explainer | https://poloclub.github.io/transformer-explainer/ | check |
| Attention Is All You Need | https://arxiv.org/abs/1706.03762 | check |
| RoPE paper | https://arxiv.org/abs/2104.09864 | check |
| nanoGPT | https://github.com/karpathy/nanoGPT | repository confirmed |
| LLM Inference Handbook | https://handbook.modular.com/ | seen |
| BentoML LLM handbook | https://bentoml.com/llm | seen |
| PagedAttention paper | https://arxiv.org/abs/2309.06180 | check |
| FlashAttention paper | https://arxiv.org/abs/2205.14135 | check |
| vLLM documentation | https://docs.vllm.ai/en/latest/ | check |
| Switch Transformers paper | https://arxiv.org/abs/2101.03961 | check |
| Distillation paper | https://arxiv.org/abs/1503.02531 | check |
| Longformer (sparse attention) | https://arxiv.org/abs/2004.05150 | check |
| Speculative decoding paper | https://arxiv.org/abs/2211.17192 | check |
| Chain-of-thought paper | https://arxiv.org/abs/2201.11903 | check |
| Tree of Thoughts paper | https://arxiv.org/abs/2305.10601 | check |
| Hugging Face agents course | https://huggingface.co/learn/agents-course | seen |
| ReAct paper | https://arxiv.org/abs/2210.03629 | check |
| Anthropic: building effective agents | https://www.anthropic.com/research/building-effective-agents | check |
| Hugging Face MCP course | https://huggingface.co/learn/mcp-course | seen |
| Model Context Protocol | https://modelcontextprotocol.io | check |
| Hugging Face context course | https://huggingface.co/learn/context-course/unit0/introduction | seen |
| micrograd | https://github.com/karpathy/micrograd | repository confirmed |
| 3Blue1Brown neural networks | https://www.3blue1brown.com/?topic=neural-networks | check |
| Learn PyTorch | https://www.learnpytorch.io | seen |
| PyTorch tutorials | https://docs.pytorch.org/tutorials/ | check |
| TensorFlow tutorials | https://www.tensorflow.org/tutorials | check |
| Hvass Labs tutorials (older code) | https://github.com/Hvass-Labs/TensorFlow-Tutorials | repository confirmed |
| fast.ai course | https://course.fast.ai/ | seen |
| RMSNorm paper | https://arxiv.org/abs/1910.07467 | check |
| Adam paper | https://arxiv.org/abs/1412.6980 | check |
| minbpe | https://github.com/karpathy/minbpe | repository confirmed |
| Hugging Face deep RL course | https://huggingface.co/learn/deep-rl-course | check |
| OpenAI Spinning Up | https://spinningup.openai.com | check |
| PPO paper | https://arxiv.org/abs/1707.06347 | check |
| GRPO (DeepSeekMath) | https://arxiv.org/abs/2402.03300 | check |
| GSPO paper | https://arxiv.org/abs/2507.18071 | check |
| DeepSeek-V3 report | https://arxiv.org/abs/2412.19437 | check |
| GLU variants paper | https://arxiv.org/abs/2002.05202 | check |
| Tiny Recursive Model paper | https://arxiv.org/abs/2510.04871 | check |
| Unsloth fine-tuning guide | https://unsloth.ai/docs/get-started/fine-tuning-llms-guide | seen |
| LoRA paper | https://arxiv.org/abs/2106.09685 | check |
| QLoRA paper | https://arxiv.org/abs/2305.14314 | check |
| Hugging Face PEFT | https://huggingface.co/docs/peft | check |
| Hugging Face TRL | https://huggingface.co/docs/trl | check |
| Hamel Husain and Shreya Shankar: evals FAQ | https://hamel.dev/blog/posts/evals-faq/ | seen |
| llama.cpp | https://github.com/ggml-org/llama.cpp | repository confirmed |
| Made With ML | https://madewithml.com | check |
| Pro Git book | https://git-scm.com/book | check |
| MLOps Zoomcamp | https://github.com/DataTalksClub/mlops-zoomcamp | repository confirmed |
| DVC documentation | https://doc.dvc.org/ | check |
| MLflow documentation | https://mlflow.org/docs/latest/ | check |
| Docker get started | https://docs.docker.com/learn/ | check |
| GitHub Actions | https://docs.github.com/en/actions | check |
| FastAPI tutorial | https://fastapi.tiangolo.com/tutorial/ | check |
| Kubernetes tutorials | https://kubernetes.io/docs/tutorials/ | check |
| Prometheus overview | https://prometheus.io/docs/introduction/overview/ | check |
| Grafana tutorials | https://grafana.com/tutorials/ | check |
| How to write a great research paper (Simon Peyton Jones) | https://www.microsoft.com/en-us/research/academic-program/write-great-research-paper/ | check |
| arXiv | https://arxiv.org | check |
| How To Scale Your Model: rooflines | https://jax-ml.github.io/scaling-book/roofline | seen |
| Google SRE books | https://sre.google/books/ | check |
| PyTorch install guide | https://pytorch.org/get-started/locally/ | check |
| CUDA documentation | https://docs.nvidia.com/cuda/ | check |
| Ollama library | https://ollama.com/library | check |
| Ollama | https://ollama.com | check |
| Orca (OSDI 2022) | https://www.usenix.org/conference/osdi22/presentation/yu | check |
| SGLang paper | https://arxiv.org/abs/2312.07104 | check |
| Sarathi-Serve (chunked prefill) | https://arxiv.org/abs/2403.02310 | check |
| GPTQ paper | https://arxiv.org/abs/2210.17323 | check |
| AWQ paper | https://arxiv.org/abs/2306.00978 | check |
| SmoothQuant paper | https://arxiv.org/abs/2211.10438 | check |
| KVQuant paper | https://arxiv.org/abs/2401.18079 | check |
| PyTorch profiling tutorial | https://github.com/Quentin-Anthony/torch-profiling-tutorial | repository confirmed |
| Nsight Systems | https://developer.nvidia.com/nsight-systems | check |
| Triton tutorials | https://triton-lang.org/main/getting-started/tutorials/ | check |
| GPU MODE lectures | https://github.com/gpu-mode/lectures | repository confirmed |
| torch.compile tutorial | https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html | check |
| Medusa paper | https://arxiv.org/abs/2401.10774 | check |
| EAGLE paper | https://arxiv.org/abs/2401.15077 | check |
| SGLang documentation | https://docs.sglang.io/ | check |
| How To Scale Your Model | https://jax-ml.github.io/scaling-book | seen |
| Ring Attention paper | https://arxiv.org/abs/2310.01889 | check |
| GPipe paper | https://arxiv.org/abs/1811.06965 | check |
| DistServe paper | https://arxiv.org/abs/2401.09670 | check |
| System Design Primer | https://github.com/donnemartin/system-design-primer | repository confirmed |
| MDN: HTTP | https://developer.mozilla.org/en-US/docs/Web/HTTP | check |
| gRPC documentation | https://grpc.io/docs/ | check |
| AWS Builders' Library | https://builder.aws.com/learn/topics/builders-library | check |
| Use The Index, Luke | https://use-the-index-luke.com | check |
| CMU 15-445 database course | https://15445.courses.cs.cmu.edu | seen |
| PostgreSQL documentation | https://www.postgresql.org/docs/current/ | check |
| Amazon Dynamo paper | https://www.allthingsdistributed.com/files/amazon-dynamo-sosp2007.pdf | check |
| Redis documentation | https://redis.io/docs/ | check |
| Jepsen consistency models | https://jepsen.io/consistency | check |
| MIT 6.5840 distributed systems | https://pdos.csail.mit.edu/6.824/ | check |
| Raft visualisation | https://raft.github.io | check |
| Apache Kafka documentation | https://kafka.apache.org/documentation/ | check |
| MDN: server-sent events and WebSockets | https://developer.mozilla.org/en-US/docs/Web/API | check |
| H3 | https://h3geo.org | check |
| S2 Geometry | https://s2geometry.io | check |
| WebRTC | https://webrtc.org | check |
| OWASP Top 10 for LLM applications | https://genai.owasp.org | check |
| Instagram engineering | https://instagram-engineering.com/what-powers-instagram-hundreds-of-instances-dozens-of-technologies-adf2e22da2ad | check |
| Stripe on idempotency | https://stripe.com/blog/idempotency | check |
| Discord: trillions of messages | https://discord.com/blog/how-discord-stores-trillions-of-messages | check |
| GitLab postmortem | https://about.gitlab.com/blog/2017/02/10/postmortem-of-database-outage-of-january-31/ | check |
