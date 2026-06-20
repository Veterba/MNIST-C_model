# MNIST Digit Classifier in Pure C

A neural network that learns to recognize handwritten digits (0–9), written
from scratch in C using **only the standard library** — no GPU, no TensorFlow,
no PyTorch, no external math libraries. About 250 lines of code that train to
**~97% accuracy in ~11 seconds** on a CPU.

This document explains *everything*: what the code does line by line, what is
happening underneath mathematically, and how each piece maps to the Python
tutorials most people learn this from. If you've never seen a neural network
before, you can read this top to bottom and understand the whole thing.

---

## Table of Contents

1. [What this program does](#1-what-this-program-does)
2. [The big picture: what *is* a neural network here?](#2-the-big-picture-what-is-a-neural-network-here)
3. [The dataset (MNIST)](#3-the-dataset-mnist)
4. [Building and running](#4-building-and-running)
5. [Code walkthrough, part by part](#5-code-walkthrough-part-by-part)
6. [Under the hood: the math](#6-under-the-hood-the-math)
7. [The training loop, start to finish](#7-the-training-loop-start-to-finish)
8. [Side-by-side with Python](#8-side-by-side-with-python)
9. [Why the results look the way they do](#9-why-the-results-look-the-way-they-do)
10. [Glossary](#10-glossary)
11. [Where to go next](#11-where-to-go-next)

---

## 1. What this program does

You give it 70,000 small grayscale pictures of handwritten digits. It looks at
60,000 of them *with* the answers (training), adjusting itself to get better.
Then it's tested on the other 10,000 it has **never seen**, and we measure how
many it gets right.

Sample run:

```
Loading MNIST...
Loaded 60000 training, 10000 test images.
Epoch 1/3  test accuracy: 96.58%
Epoch 2/3  test accuracy: 96.67%
Epoch 3/3  test accuracy: 97.26%
```

The key thing: **nobody told it the rules for what a "7" looks like.** It
figured those rules out by itself, purely from examples, by adjusting ~100,000
numbers (its "weights") a tiny bit at a time.

---

## 2. The big picture: what *is* a neural network here?

Strip away the mystique and a neural network is just a **big math function** with
lots of tunable knobs:

```
guess = f(image, knobs)
```

- `image` is 784 numbers (a 28×28 picture flattened into a list).
- `knobs` are the ~100,000 weights and biases we get to adjust.
- `guess` is 10 numbers — how confident the network is about each digit 0–9.

"Training" means: **find knob settings that make the guesses match the answers.**
That's the entire game. Everything below is just *how* we search for good knobs
efficiently.

Our specific network has three layers:

```
  INPUT            HIDDEN            OUTPUT
  784 numbers  →   128 numbers   →   10 numbers
 (the pixels)    (learned features) (digit scores)

       \____ W1, b1 ____/   \____ W2, b2 ____/
          + ReLU                + softmax
```

- **W1, b1** transform 784 pixels into 128 intermediate values.
- **ReLU** adds a "bend" so the network can learn non-straight-line patterns.
- **W2, b2** transform those 128 values into 10 digit scores.
- **softmax** turns those 10 scores into probabilities that add up to 100%.

---

## 3. The dataset (MNIST)

MNIST is *the* beginner dataset — the "hello world" of machine learning. It's
70,000 handwritten digits collected from US Census workers and high schoolers,
each a 28×28 grayscale image.

### The IDX file format

MNIST ships in a simple binary format called **IDX**. There are four files:

| File | Contents |
|------|----------|
| `train-images-idx3-ubyte` | 60,000 training images |
| `train-labels-idx1-ubyte` | 60,000 training answers |
| `t10k-images-idx3-ubyte`  | 10,000 test images |
| `t10k-labels-idx1-ubyte`  | 10,000 test answers |

An image file's layout is:

```
[ 4 bytes: magic number ]
[ 4 bytes: number of images   = 60000 ]
[ 4 bytes: rows               = 28 ]
[ 4 bytes: columns            = 28 ]
[ 1 byte per pixel, 0..255, 60000 * 784 of them ]
```

**The big-endian gotcha.** Those 4-byte header numbers are stored
*big-endian* (most significant byte first). Most CPUs today (x86, ARM) are
*little-endian*. So we can't just read 4 bytes as an `int` — we read them as
individual bytes and reassemble them by hand. That's what `read_be_int` does:

```c
return (b[0] << 24) | (b[1] << 16) | (b[2] << 8) | b[3];
```

This shifts the first byte up to the top and ORs the rest in below it —
correct on *any* machine, regardless of its native byte order.

---

## 4. Building and running

You need a C compiler (`gcc` or `clang`) and the four MNIST files in the same
directory.

```bash
# Compile. -O2 = optimize for speed, -lm = link the math library (for exp/sqrt)
gcc -O2 -Wall main.c -o mnist -lm

# Run
./mnist
```

If you don't have the dataset:

```bash
for f in train-images-idx3-ubyte train-labels-idx1-ubyte \
         t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -fsSL -o "$f.gz" "https://ossci-datasets.s3.amazonaws.com/mnist/$f.gz"
  gunzip -f "$f.gz"
done
```

> **Note on `-lm`:** functions like `exp()` and `sqrt()` live in a separate math
> library on Linux. C makes you explicitly ask to link it with `-lm`. Forget it
> and you'll get "undefined reference to `exp`" — a classic beginner stumble.

---

## 5. Code walkthrough, part by part

### 5.1 The parameters (the knobs)

```c
static double W1[HIDDEN][INPUT], b1[HIDDEN];   // layer 1: 128x784 weights + 128 biases
static double W2[OUTPUT][HIDDEN], b2[OUTPUT];   // layer 2: 10x128 weights + 10 biases
```

These four arrays **are** the network. Everything the network "knows" lives in
these numbers. Count them up:

- `W1`: 128 × 784 = 100,352
- `b1`: 128
- `W2`: 10 × 128 = 1,280
- `b2`: 10
- **Total: 101,770 numbers to learn.**

They're `static` (global, allocated once) and `double` (64-bit float — overkill
for accuracy but keeps the math simple and stable for learning purposes).

### 5.2 Loading the data (`load_mnist`)

Reads the header with `read_be_int`, allocates buffers, then reads every pixel:

```c
(*images)[i * pixels + p] = px / 255.0;   // scale 0..255  ->  0..1
```

**Why divide by 255?** Pixels come in as 0–255. Neural networks train far more
smoothly when inputs are small (roughly 0–1). Big input values make the weight
updates wild and unstable. This step is called **normalization** and it's not
optional — skip it and training gets much worse. Labels stay as plain ints 0–9.

### 5.3 Initialization (`init_network`)

```c
static double rand_weight(int fan_in) {
    double r = (double)rand() / RAND_MAX * 2.0 - 1.0;  // random in [-1, 1]
    return r / sqrt((double)fan_in);
}
```

Two important ideas here:

1. **Weights start random, biases start at zero.** If every weight started at
   the same value, every neuron would compute the same thing and receive the
   same update forever — they'd never *differentiate*. Randomness breaks that
   symmetry so neurons can specialize.

2. **The `/ sqrt(fan_in)` scaling.** Each hidden neuron sums 784 inputs. If the
   weights were just in [-1, 1], that sum could be huge, pushing the network
   into a bad regime before it even starts. Dividing by `sqrt(number of inputs)`
   keeps the initial signal at a sane scale. This is a simplified version of
   **Xavier/He initialization** — the same idea Keras uses by default.

### 5.4 Forward pass (`forward`) — making a guess

This runs an image through the network. Three steps.

**Step 1 — hidden layer with ReLU:**

```c
for (int j = 0; j < HIDDEN; j++) {
    double s = b1[j];
    for (int i = 0; i < INPUT; i++) s += W1[j][i] * x[i];   // weighted sum
    z1[j] = s;
    a1[j] = s > 0 ? s : 0.0;                                 // ReLU
}
```

Each hidden neuron computes a **weighted sum** of all 784 pixels (plus its
bias), then applies **ReLU** — "Rectified Linear Unit", which is just
`max(0, x)`. ReLU throws away negatives. Its job is to introduce
**non-linearity**: without something like it, stacking layers would collapse
into a single straight-line function that could never learn curvy patterns like
digit shapes.

**Step 2 — output layer (raw scores):**

```c
for (int k = 0; k < OUTPUT; k++) {
    double s = b2[k];
    for (int j = 0; j < HIDDEN; j++) s += W2[k][j] * a1[j];
    z2[k] = s;
}
```

Same weighted-sum idea, producing 10 raw scores (one per digit). These are
called **logits** — they can be any value, positive or negative.

**Step 3 — softmax (scores → probabilities):**

```c
double max = z2[0];
for (int k = 1; k < OUTPUT; k++) if (z2[k] > max) max = z2[k];
double sum = 0.0;
for (int k = 0; k < OUTPUT; k++) { a2[k] = exp(z2[k] - max); sum += a2[k]; }
for (int k = 0; k < OUTPUT; k++) a2[k] /= sum;
```

Softmax turns 10 arbitrary scores into 10 probabilities that are all positive
and sum to exactly 1.0 — e.g. `[0.01, 0.02, ..., 0.91, ...]` meaning "91% sure
it's a 7". The `- max` trick is purely for **numerical safety**: `exp()` of a
large number overflows to infinity, and subtracting the max before exponentiating
gives mathematically identical results while keeping every input ≤ 0. (See §6.2
for the formula.)

### 5.5 Backward pass (`backward`) — learning from the mistake

This is **backpropagation**, the algorithm that makes learning possible. After a
guess, it computes *how each of the 101,770 knobs should change* to make the
guess a little better, and applies that change.

**Output error:**

```c
for (int k = 0; k < OUTPUT; k++)
    dz2[k] = a2[k] - (k == label ? 1.0 : 0.0);
```

`a2` is what we predicted; the target is `1.0` for the correct digit and `0.0`
for the rest (a "one-hot" target). So `dz2 = prediction − truth` is literally
**how wrong each output was**, and in which direction. Predicted 0.7 for the
true digit? Error −0.3, so push it up. Predicted 0.2 for a wrong digit? Error
+0.2, push it down.

> That this gradient is just `prediction − truth` is not a coincidence — it's the
> beautiful result of pairing **softmax with cross-entropy loss**. The calculus
> works out so cleanly that a whole layer of messy derivatives cancels. See §6.3.

**Propagate the error back to the hidden layer:**

```c
for (int j = 0; j < HIDDEN; j++) {
    double s = 0.0;
    for (int k = 0; k < OUTPUT; k++) s += W2[k][j] * dz2[k];
    dz1[j] = (z1[j] > 0) ? s : 0.0;          // ReLU's derivative
}
```

Each hidden neuron's share of the blame = the output errors it fed into,
weighted by how strongly it was connected (`W2`). The `(z1[j] > 0)` is **ReLU's
derivative**: ReLU passes gradient through where it was active (input > 0) and
blocks it where it output zero. "If you didn't contribute, you don't get
updated."

**Apply the updates (gradient descent):**

```c
for (int k = 0; k < OUTPUT; k++) {
    for (int j = 0; j < HIDDEN; j++) W2[k][j] -= LR * dz2[k] * a1[j];
    b2[k] -= LR * dz2[k];
}
for (int j = 0; j < HIDDEN; j++) {
    for (int i = 0; i < INPUT; i++) W1[j][i] -= LR * dz1[j] * x[i];
    b1[j] -= LR * dz1[j];
}
```

Every weight moves a *tiny* step (`LR` = 0.01, the **learning rate**) in the
direction that reduces the error. The gradient for a weight is
`error_of_its_output × value_of_its_input` — big inputs and big errors cause big
corrections. Repeat this 180,000 times (60,000 images × 3 epochs) and random
noise slowly sculpts itself into a digit recognizer.

### 5.6 Prediction and evaluation

```c
static int predict(const double *x) {
    forward(x);
    int best = 0;
    for (int k = 1; k < OUTPUT; k++) if (a2[k] > a2[best]) best = k;
    return best;          // index of highest probability = the guessed digit
}
```

`evaluate` just runs `predict` over all 10,000 test images and reports the
fraction it got right. Crucially, these are images the network **never trained
on** — that's what makes the accuracy number honest.

---

## 6. Under the hood: the math

You don't need this section to use the code, but it's where the "why" lives.

### 6.1 A single neuron

Every neuron does the same two-step dance:

```
z = (w1*x1 + w2*x2 + ... + wn*xn) + b      # weighted sum
a = activation(z)                          # squash/bend it
```

The weighted sum is a **dot product**. The bias `b` shifts the threshold. The
activation (`ReLU` or `softmax` here) adds the non-linearity. A neural network
is just thousands of these wired in layers.

### 6.2 Softmax

For 10 logits `z₀…z₉`:

```
softmax(zₖ) = exp(zₖ) / Σⱼ exp(zⱼ)
```

`exp` makes everything positive and exaggerates differences (bigger scores get
disproportionately more probability); dividing by the sum normalizes to 1.0.

### 6.3 Cross-entropy loss and the magic gradient

We measure "how wrong" with **cross-entropy loss**:

```
Loss = −Σₖ yₖ · log(aₖ)
```

Since the target `y` is one-hot, this collapses to `−log(probability assigned to
the correct digit)`. Assign 0.9 to the right answer → small loss. Assign 0.01 →
huge loss. The network is punished hardest for being *confidently wrong*.

Now the payoff. If you grind through the calculus of differentiating
cross-entropy through softmax, almost everything cancels and you're left with:

```
∂Loss/∂zₖ = aₖ − yₖ        (prediction − truth)
```

That's why §5.5 is a one-liner instead of a page of derivatives. This clean
cancellation is *the* reason softmax and cross-entropy are always paired.

### 6.4 Gradient descent

The loss is a function of 101,770 weights — imagine a landscape in
101,770-dimensional space where height = error. We want the lowest valley.

The **gradient** is the direction of steepest *uphill*. So we step the opposite
way:

```
weight  ←  weight − learning_rate × gradient
```

- Too big a `learning_rate`: you overshoot the valley and bounce around.
- Too small: training crawls.
- 0.01 is a safe middle for this network.

Because we update after **every single image** (not after averaging over all of
them), this is **Stochastic** Gradient Descent — "stochastic" = noisy/random.
The noise is actually helpful: it jostles the network out of bad spots.

### 6.5 Backpropagation = the chain rule

To update `W1` (the first layer) we need to know how it affected the final loss
— but it's two layers away. **Backpropagation** is just the calculus *chain
rule* applied layer by layer, from the output backward to the input. Each layer
takes the error handed to it from above, uses it to compute its own weight
updates, then passes a transformed error further back. That's literally the
top-to-bottom order of the code in `backward()`.

---

## 7. The training loop, start to finish

```c
for (int e = 0; e < EPOCHS; e++) {
    shuffle(order);                       // randomize image order
    for (int s = 0; s < n_train; s++) {
        forward(x);                       // 1. guess
        backward(x, label);               // 2. measure error + nudge weights
    }
    evaluate(test_x, test_y, n_test);     // 3. check progress on unseen data
}
```

- **Epoch** = one full pass over all 60,000 training images.
- **Shuffling** each epoch (Fisher–Yates) stops the network from learning the
  *order* of the data instead of the digits. Without it, accuracy suffers.
- We `evaluate` on the **test set** after each epoch to watch real progress.

That's the whole loop: guess, correct, repeat — 180,000 times.

---

## 8. Side-by-side with Python

Here's the *exact same network* in Keras, the way most beginners first meet it:

```python
import tensorflow as tf
from tensorflow.keras import layers, models

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0          # normalize

model = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),                  # 784 inputs
    layers.Dense(128, activation='relu'),                  # W1, b1 + ReLU
    layers.Dense(10,  activation='softmax'),               # W2, b2 + softmax
])

model.compile(optimizer=tf.keras.optimizers.SGD(0.01),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(x_train, y_train, epochs=3, batch_size=1)        # train
model.evaluate(x_test, y_test)                             # test
```

That's ~15 lines and produces the *same kind of result* as our 250 lines of C.
The difference is **what's hidden**:

| Concept | Python (Keras) | This C program |
|---|---|---|
| Network definition | `Sequential([...])` | global arrays `W1,b1,W2,b2` |
| Pixel scaling | `x / 255.0` | `px / 255.0` in `load_mnist` |
| Hidden layer + ReLU | `Dense(128, 'relu')` | the loop in `forward()` |
| Output + softmax | `Dense(10, 'softmax')` | softmax block in `forward()` |
| Loss function | `'...crossentropy'` | implied by `dz2 = a2 - y` |
| The gradient math | **hidden** (autograd) | **you wrote it** in `backward()` |
| Weight update rule | `SGD(0.01)` | `W -= LR * grad` |
| Training loop | `model.fit(...)` | the epoch loop in `main()` |
| Data loading | `mnist.load_data()` | `load_mnist` + IDX parsing |

**The single biggest difference is autograd.** In Python, you describe the
forward pass and the framework *automatically* figures out all the derivatives
for backprop. In C, **you** had to derive and hand-code `backward()`. That's the
hardest part of doing it yourself — and the most educational, because now you
actually know what `model.fit()` is doing under the hood.

### Trade-offs

| | Pure C (this) | Python + framework |
|---|---|---|
| Lines of code | ~250 | ~15 |
| Speed (this tiny net, CPU) | ~11 s | comparable, sometimes slower (Python overhead) |
| Speed (big nets, GPU) | impractical | **massively** faster (CUDA, optimized BLAS) |
| Learning value | **very high** — nothing hidden | low — it's a black box |
| Real projects | rarely | almost always |

The lesson: frameworks exist so you never have to write `backward()` again — but
writing it *once* is how you truly understand neural networks.

---

## 9. Why the results look the way they do

```
Epoch 1/3  test accuracy: 96.58%
Epoch 2/3  test accuracy: 96.67%
Epoch 3/3  test accuracy: 97.26%
```

- **96.6% after just one epoch** — MNIST is "easy", and even one pass over
  60,000 examples teaches a lot. The biggest jump always happens first.
- **Diminishing returns** — each later epoch helps less. The network is mopping
  up harder, messier digits.
- **The ~98% ceiling** — a single-hidden-layer network tops out around 98%. To
  push past that you need a **convolutional** network (CNN), which understands
  the 2D *shape* of the image instead of treating it as a flat list of 784
  unrelated numbers.
- **Numbers vary slightly per run** — weights start random (seeded from the
  clock), so you won't get identical accuracy twice. That's expected.

---

## 10. Glossary

| Term | Plain-English meaning |
|------|----------------------|
| **Weight** | A tunable number; how strongly one neuron's output feeds the next. |
| **Bias** | A per-neuron offset; shifts when the neuron "activates". |
| **Layer** | A group of neurons processed together. |
| **Activation** | The output of a neuron after its squashing function. |
| **ReLU** | `max(0, x)`. Cheap non-linearity; throws away negatives. |
| **Softmax** | Turns raw scores into probabilities that sum to 1. |
| **Logits** | The raw scores *before* softmax. |
| **Loss** | A single number measuring how wrong the network is. |
| **Cross-entropy** | The loss function for classification; punishes confident mistakes. |
| **Gradient** | The direction/amount each weight should change to cut the loss. |
| **Backpropagation** | The algorithm (chain rule) that computes those gradients. |
| **Gradient descent** | Repeatedly stepping weights downhill to reduce loss. |
| **Learning rate** | Step size for each update. Here, 0.01. |
| **Epoch** | One full pass through all training data. |
| **SGD** | Stochastic Gradient Descent — updating after each example. |
| **Normalization** | Scaling inputs to a small range (here 0–1) for stable training. |
| **One-hot** | Representing label `7` as `[0,0,0,0,0,0,0,1,0,0]`. |

---

## 11. Where to go next

Each of these is a small, self-contained next step that teaches one new idea:

1. **Tune it.** Bump `HIDDEN` to 256 or `EPOCHS` to 10 and watch accuracy creep
   toward ~98% — then plateau. You've just met **overfitting**.
2. **Swap ReLU for sigmoid.** Training gets noticeably slower. Now you *feel*
   why ReLU took over the field.
3. **Visualize mistakes.** Print a misclassified digit as ASCII art and see what
   fooled the network. Demystifying and genuinely fun.
4. **Add mini-batches.** Average the gradient over, say, 32 images before
   updating. Smoother, faster training — and how real frameworks do it.
5. **Go convolutional.** Replace the first `Dense` layer with a convolution (a
   small filter slid across the image). *Everything else — softmax,
   cross-entropy, backprop — stays the same.* This is the doorway to real image
   models, all the way up to YOLO.

You now understand, end to end, what a neural network is and how it learns —
not as a black box, but as ~250 lines of arithmetic you could write yourself.
```
