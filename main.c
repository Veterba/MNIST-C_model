/*
 * Minimal MNIST digit classifier in pure C (standard library only).
 *
 * Architecture (the classic beginner network):
 *   input  784  (28x28 pixels, flattened, scaled to 0..1)
 *     |  W1, b1   then ReLU
 *   hidden 128
 *     |  W2, b2   then softmax
 *   output  10   (one score per digit 0..9; highest wins)
 *
 * Trained with plain stochastic gradient descent (one image at a time)
 * and cross-entropy loss. No GPU, no libraries beyond stdio/stdlib/math.
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

#define INPUT   784      // 28 * 28
#define HIDDEN  128
#define OUTPUT  10
#define EPOCHS  3
#define LR      0.01     // learning rate

/* ----- network parameters (the "knobs" we learn) ----- */
static double W1[HIDDEN][INPUT], b1[HIDDEN];
static double W2[OUTPUT][HIDDEN], b2[OUTPUT];

/* ----- buffers reused on every forward/backward pass ----- */
static double z1[HIDDEN], a1[HIDDEN];   // hidden layer pre/post activation
static double z2[OUTPUT], a2[OUTPUT];   // output layer pre/post activation

/* =====================================================================
 * MNIST loading
 *
 * The official MNIST files use the "IDX" format. Numbers in the header
 * are stored big-endian (most significant byte first), so we read 4
 * bytes and assemble them by hand. Works regardless of your CPU.
 * ===================================================================== */
static int read_be_int(FILE *f) {
    unsigned char b[4];
    fread(b, 1, 4, f);
    return (b[0] << 24) | (b[1] << 16) | (b[2] << 8) | b[3];
}

// Returns count of images. Fills `images` (count*784 doubles, 0..1)
// and `labels` (count ints 0..9). Caller frees them.
static int load_mnist(const char *img_path, const char *lbl_path,
                      double **images, int **labels) {
    FILE *fi = fopen(img_path, "rb");
    FILE *fl = fopen(lbl_path, "rb");
    if (!fi || !fl) {
        fprintf(stderr, "Cannot open %s or %s\n", img_path, lbl_path);
        exit(1);
    }

    read_be_int(fi);                 // image magic number (skip)
    int n      = read_be_int(fi);    // number of images
    int rows   = read_be_int(fi);    // 28
    int cols   = read_be_int(fi);    // 28
    int pixels = rows * cols;        // 784

    read_be_int(fl);                 // label magic number (skip)
    read_be_int(fl);                 // label count (same n, skip)

    *images = malloc((size_t)n * pixels * sizeof(double));
    *labels = malloc((size_t)n * sizeof(int));

    for (int i = 0; i < n; i++) {
        for (int p = 0; p < pixels; p++) {
            unsigned char px;
            fread(&px, 1, 1, fi);
            (*images)[i * pixels + p] = px / 255.0;   // scale to 0..1
        }
        unsigned char lb;
        fread(&lb, 1, 1, fl);
        (*labels)[i] = lb;
    }

    fclose(fi);
    fclose(fl);
    return n;
}

/* =====================================================================
 * Initialization
 *
 * Weights start as small random numbers (so neurons aren't identical),
 * biases start at zero. The 1/sqrt(fan_in) scaling keeps the early
 * signals from blowing up or vanishing.
 * ===================================================================== */
static double rand_weight(int fan_in) {
    double r = (double)rand() / RAND_MAX * 2.0 - 1.0;  // in [-1, 1]
    return r / sqrt((double)fan_in);
}

static void init_network(void) {
    for (int j = 0; j < HIDDEN; j++) {
        for (int i = 0; i < INPUT; i++) W1[j][i] = rand_weight(INPUT);
        b1[j] = 0.0;
    }
    for (int k = 0; k < OUTPUT; k++) {
        for (int j = 0; j < HIDDEN; j++) W2[k][j] = rand_weight(HIDDEN);
        b2[k] = 0.0;
    }
}

/* =====================================================================
 * Forward pass: turn one image into 10 probabilities.
 * ===================================================================== */
static void forward(const double *x) {
    // Hidden layer: z1 = W1*x + b1, then ReLU (negatives -> 0)
    for (int j = 0; j < HIDDEN; j++) {
        double s = b1[j];
        for (int i = 0; i < INPUT; i++) s += W1[j][i] * x[i];
        z1[j] = s;
        a1[j] = s > 0 ? s : 0.0;          // ReLU
    }

    // Output layer: z2 = W2*a1 + b2
    for (int k = 0; k < OUTPUT; k++) {
        double s = b2[k];
        for (int j = 0; j < HIDDEN; j++) s += W2[k][j] * a1[j];
        z2[k] = s;
    }

    // Softmax: turn the 10 scores into probabilities that sum to 1.
    // Subtract the max first for numerical stability (avoids exp overflow).
    double max = z2[0];
    for (int k = 1; k < OUTPUT; k++) if (z2[k] > max) max = z2[k];
    double sum = 0.0;
    for (int k = 0; k < OUTPUT; k++) { a2[k] = exp(z2[k] - max); sum += a2[k]; }
    for (int k = 0; k < OUTPUT; k++) a2[k] /= sum;
}

/* =====================================================================
 * Backward pass: compute how each weight should change, and nudge it.
 *
 * This is backpropagation. With softmax + cross-entropy the output
 * gradient simplifies beautifully to (prediction - target).
 * ===================================================================== */
static void backward(const double *x, int label) {
    double dz2[OUTPUT], dz1[HIDDEN];

    // Output gradient: dz2 = a2 - y  (y is one-hot for the true label)
    for (int k = 0; k < OUTPUT; k++)
        dz2[k] = a2[k] - (k == label ? 1.0 : 0.0);

    // Backprop into the hidden layer, applying ReLU's derivative
    // (gradient passes through where z1 > 0, blocked otherwise).
    for (int j = 0; j < HIDDEN; j++) {
        double s = 0.0;
        for (int k = 0; k < OUTPUT; k++) s += W2[k][j] * dz2[k];
        dz1[j] = (z1[j] > 0) ? s : 0.0;
    }

    // Update output weights/biases: param -= LR * gradient
    for (int k = 0; k < OUTPUT; k++) {
        for (int j = 0; j < HIDDEN; j++) W2[k][j] -= LR * dz2[k] * a1[j];
        b2[k] -= LR * dz2[k];
    }
    // Update hidden weights/biases
    for (int j = 0; j < HIDDEN; j++) {
        for (int i = 0; i < INPUT; i++) W1[j][i] -= LR * dz1[j] * x[i];
        b1[j] -= LR * dz1[j];
    }
}

/* Index of the highest output = the network's guessed digit. */
static int predict(const double *x) {
    forward(x);
    int best = 0;
    for (int k = 1; k < OUTPUT; k++) if (a2[k] > a2[best]) best = k;
    return best;
}

/* Fraction of test images classified correctly. */
static double evaluate(double *imgs, int *lbls, int n) {
    int correct = 0;
    for (int i = 0; i < n; i++)
        if (predict(&imgs[i * INPUT]) == lbls[i]) correct++;
    return (double)correct / n;
}

int main(void) {
    srand((unsigned)time(NULL));

    double *train_x, *test_x;
    int    *train_y, *test_y;

    printf("Loading MNIST...\n");
    int n_train = load_mnist("train-images-idx3-ubyte",
                             "train-labels-idx1-ubyte", &train_x, &train_y);
    int n_test  = load_mnist("t10k-images-idx3-ubyte",
                             "t10k-labels-idx1-ubyte", &test_x, &test_y);
    printf("Loaded %d training, %d test images.\n", n_train, n_test);

    init_network();

    // Shuffle order each epoch so the network doesn't memorize sequence.
    int *order = malloc(n_train * sizeof(int));
    for (int i = 0; i < n_train; i++) order[i] = i;

    for (int e = 0; e < EPOCHS; e++) {
        for (int i = n_train - 1; i > 0; i--) {   // Fisher-Yates shuffle
            int j = rand() % (i + 1);
            int t = order[i]; order[i] = order[j]; order[j] = t;
        }

        for (int s = 0; s < n_train; s++) {
            int idx = order[s];
            double *x = &train_x[idx * INPUT];
            forward(x);
            backward(x, train_y[idx]);
        }

        printf("Epoch %d/%d  test accuracy: %.2f%%\n",
               e + 1, EPOCHS, 100.0 * evaluate(test_x, test_y, n_test));
    }

    free(order);
    free(train_x); free(train_y);
    free(test_x);  free(test_y);
    return 0;
}
