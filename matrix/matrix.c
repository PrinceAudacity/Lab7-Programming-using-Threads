#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <time.h>

/*
 * Thread argument structure:
 * Each worker thread receives:
 *   - Its assigned row range   (startRow → endRow)
 *   - Matrix dimension         (size)
 *   - Pointers to all matrices (A, B, Sum, Diff, Product)
 *
 * Because matrices are flat 1D arrays, workers use row-major indexing.
 */
typedef struct {
    int thread_id;
    int startRow;
    int endRow;
    int size;
    int *matA;
    int *matB;
    int *matSum;
    int *matDiff;
    int *matProduct;
} thread_arg_t;


/*
 * fillMatrix()
 * Populates a matrix with random values 1–10.
 * Matrix is treated as size*size contiguous integers.
 */
void fillMatrix(int *matrix, int size) {
    int total = size * size;
    for (int i = 0; i < total; i++) {
        matrix[i] = rand() % 10 + 1;
    }
}

/*
 * printMatrix()
 * Pretty-prints a row-major square matrix.
 */
void printMatrix(int *matrix, int size) {
    for (int i = 0; i < size; i++) {
        int rowBase = i * size;   // optimization: compute base index once
        for (int j = 0; j < size; j++) {
            printf("%5d", matrix[rowBase + j]);
        }
        printf("\n");
    }
    printf("\n");
}


/*
 * computeOperations()
 *
 * Each worker thread:
 *   - Performs elementwise addition and subtraction on its rows.
 *   - Computes the dot-product rows for matrix multiplication.
 *
 * Optimization:
 *   - Some repeated multiplications (i * size) are hoisted into locals.
 *   - Loops remain the same for correctness and readability.
 */
void* computeOperations(void* args) {
    thread_arg_t* data = (thread_arg_t*)args;
    int start = data->startRow;
    int end   = data->endRow;
    int size  = data->size;

    // --- Elementwise ADD & SUBTRACT ---
    for (int i = start; i < end; i++) {
        int rowOffset = i * size;
        for (int j = 0; j < size; j++) {
            int idx = rowOffset + j;
            data->matSum[idx]  = data->matA[idx] + data->matB[idx];
            data->matDiff[idx] = data->matA[idx] - data->matB[idx];
        }
    }

    // --- MATRIX MULTIPLICATION ---
    for (int i = start; i < end; i++) {
        int rowOffsetA = i * size;
        int rowOffsetOutput = rowOffsetA;  // same since output is same shape
        for (int j = 0; j < size; j++) {

            int sum = 0;
            int colOffsetB = j;  // B[k * size + j], j constant in inner loop

            for (int k = 0; k < size; k++) {
                sum += data->matA[rowOffsetA + k] * data->matB[k * size + j];
            }

            data->matProduct[rowOffsetOutput + j] = sum;
        }
    }

    /*
     * Each thread owns its argument block,
     * so it is safe for the thread to free it.
     */
    free(data);
    pthread_exit(NULL);
}


/*
 * main()
 * Controls:
 *   - Matrix allocation
 *   - Thread creation / joining
 *   - Final printing
 *   - Cleanup
 *
 * Thread count is fixed to 10; workload is evenly distributed.
 */
int main(int argc, char* argv[]) {
    srand(time(0));

    int MAX_SIZE = 20;   // default matrix dimension

    // Accept optional command-line dimension.
    if (argc == 2) {
        MAX_SIZE = atoi(argv[1]);
        if (MAX_SIZE <= 0) {
            fprintf(stderr, "Invalid matrix size. Defaulting to 20.\n");
            MAX_SIZE = 20;
        }
    }
    else if (argc > 2) {
        fprintf(stderr, "Usage: %s [matrix_size]\n", argv[0]);
        exit(EXIT_FAILURE);
    }

    // Allocate all required matrices.
    int totalBytes = MAX_SIZE * MAX_SIZE * sizeof(int);
    int *matA       = malloc(totalBytes);
    int *matB       = malloc(totalBytes);
    int *matSum     = malloc(totalBytes);
    int *matDiff    = malloc(totalBytes);
    int *matProduct = malloc(totalBytes);

    if (!matA || !matB || !matSum || !matDiff || !matProduct) {
        fprintf(stderr, "Memory allocation failed.\n");
        exit(EXIT_FAILURE);
    }

    // Populate A and B with random values.
    fillMatrix(matA, MAX_SIZE);
    fillMatrix(matB, MAX_SIZE);

    // Display input matrices.
    printf("Matrix A (%dx%d):\n", MAX_SIZE, MAX_SIZE);
    printMatrix(matA, MAX_SIZE);

    printf("Matrix B (%dx%d):\n", MAX_SIZE, MAX_SIZE);
    printMatrix(matB, MAX_SIZE);

    // Create worker threads.
    const int NUM_THREADS = 10;
    pthread_t threads[NUM_THREADS];

    /*
     * rowsPerThread ensures coverage even if MAX_SIZE is not divisible
     * by NUM_THREADS.
     */
    int rowsPerThread = (MAX_SIZE + NUM_THREADS - 1) / NUM_THREADS;

    for (int t = 0; t < NUM_THREADS; t++) {

        // Allocate per-thread argument block.
        thread_arg_t* arg = malloc(sizeof(thread_arg_t));
        if (!arg) {
            fprintf(stderr, "Thread argument allocation failed.\n");
            exit(EXIT_FAILURE);
        }

        arg->thread_id   = t;
        arg->size        = MAX_SIZE;
        arg->matA        = matA;
        arg->matB        = matB;
        arg->matSum      = matSum;
        arg->matDiff     = matDiff;
        arg->matProduct  = matProduct;

        // Assign row ranges.
        arg->startRow = t * rowsPerThread;
        arg->endRow   = (t + 1) * rowsPerThread;

        if (arg->endRow > MAX_SIZE)
            arg->endRow = MAX_SIZE;

        // Threads exceeding MAX_SIZE do nothing.
        if (arg->startRow >= MAX_SIZE) {
            arg->startRow = MAX_SIZE;
            arg->endRow   = MAX_SIZE;
        }

        // Launch thread.
        int rc = pthread_create(&threads[t], NULL, computeOperations, arg);
        if (rc) {
            fprintf(stderr, "Thread %d failed to start (code %d)\n", t, rc);
            exit(EXIT_FAILURE);
        }
    }

    // Wait for all threads to complete.
    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(threads[t], NULL);
    }

    // Display computed results.
    printf("Results:\n");

    printf("Sum (%dx%d):\n", MAX_SIZE, MAX_SIZE);
    printMatrix(matSum, MAX_SIZE);

    printf("Difference (%dx%d):\n", MAX_SIZE, MAX_SIZE);
    printMatrix(matDiff, MAX_SIZE);

    printf("Product (%dx%d):\n", MAX_SIZE, MAX_SIZE);
    printMatrix(matProduct, MAX_SIZE);

    // Release heap storage.
    free(matA);
    free(matB);
    free(matSum);
    free(matDiff);
    free(matProduct);

    return 0;
}
