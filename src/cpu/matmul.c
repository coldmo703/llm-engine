// matrix multiplication. A(M,K)*B(K,N)=C(M,N)
// store with malloc, float * 1dim row-major array  
// A(M, K) * B(K, N) = C(M, N), row-major

//실험 결과, naive에서 컴파일러 버전을 O0->O3, 그리고 알고리즘을
// 아예 ikj로(공간 지역성 극대화) 바꾸어 GFLOPS를 측정한 결과
/*
-O0 (i-j-k): 4.802 s |  0.447 GFLOPS  (1.0x)
-O3 (i-j-k): 1.073 s |  2.001 GFLOPS  (4.5x)
-O3 (i-k-j): 0.105 s | 20.512 GFLOPS  (45.9x)
*/
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

void matmul_naive(const float *A, const float *B, float *C, int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

void matmul_ikj(const float *A, const float *B, float *C, int M, int N, int K) {
    // 1. C를 먼저 0으로 초기화 (누적해서 더해야 하니까 필수)
    for (size_t i = 0; i < (size_t)M * N; i++) {
        C[i] = 0.0f;
    }

    // 2. i -> k -> j 순서
    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            float a_ik = A[i * K + k]; // j 루프 동안 고정되는 값
            for (int j = 0; j < N; j++) {
                C[i * N + j] += a_ik * B[k * N + j];
            }
        }
    }
}
void matmul_ikj_omp(const float *restrict A, const float *restrict B,
                    float *restrict C, int M, int N, int K) {
    // 1. C 초기화 (병렬화 가능)
    #pragma omp parallel for
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            C[(size_t)i * N + j] = 0.0f;
        }
    }

    // 2. 행(i) 단위로 스레드 분할 -> C의 같은 행을 다른 스레드가 안 건드림(경합/False Sharing 최소화)
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            float a_ik = A[(size_t)i * K + k];
            for (int j = 0; j < N; j++) {
                C[(size_t)i * N + j] += a_ik * B[(size_t)k * N + j];
            }
        }
    }
}
void matmul_tiled(const float *A, const float *B, float *C, int M, int N, int K, int BS){
    for (size_t i = 0; i < (size_t)M * N; i++) C[i] = 0.0f;

    for (int ii = 0; ii < M; ii += BS) {
        int i_end = (ii + BS < M) ? ii + BS : M;
        for (int kk = 0; kk < K; kk += BS) {
            int k_end = (kk + BS < K) ? kk + BS : K;
            for (int jj = 0; jj < N; jj += BS) {
                int j_end = (jj + BS < N) ? jj + BS : N;

                for (int i = ii; i < i_end; i++) {
                    for (int k = kk; k < k_end; k++) {
                        float a_ik = A[i * K + k];
                        for (int j = jj; j < j_end; j++) {
                            C[i * N + j] += a_ik * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
}
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(void) {
    int M = 2048, N = 2048, K = 2048;
    size_t size_A = (size_t)M * K;
    size_t size_B = (size_t)K * N;
    size_t size_C = (size_t)M * N;

    float *A = malloc(size_A * sizeof(float));
    float *B = malloc(size_B * sizeof(float));
    float *C = malloc(size_C * sizeof(float));
    if (!A || !B || !C) {
        fprintf(stderr, "malloc failed\n");
        free(A); free(B); free(C);
        return 1;
    }

    // 초기화 (측정 구간 밖)
    for (size_t i = 0; i < size_A; i++) A[i] = (float)(i % 100) * 0.01f;
    for (size_t i = 0; i < size_B; i++) B[i] = (float)((i + 7) % 100) * 0.01f;

    // 1. 워밍업
    //matmul_tiled(A, B, C, M, N, K, 128);
    matmul_ikj_omp(A,B,C,M,N,K);

    // 2. 반복 측정 (최솟값 기록)
    const int runs = 5;
    double best_sec = 1e30;
    double checksum = 0.0;
    for (int r = 0; r < runs; r++) {
        double t0 = now_sec();
        //matmul_tiled(A, B, C, M, N, K, 128);
        matmul_ikj_omp(A,B,C,M,N,K);
        double t1 = now_sec();

        double elapsed = t1 - t0;
        if (elapsed < best_sec) best_sec = elapsed;

        // -O3 최적화 제거 방지용 (측정 구간 밖)
        double s = 0.0;
        for (size_t i = 0; i < size_C; i++) s += C[i];
        checksum += s;
    }

    // 3. GFLOPS 계산
    double flops = 2.0 * (double)M * (double)N * (double)K;
    double gflops = flops / (best_sec * 1e9);

    printf("best: %.6f s | %.3f GFLOPS | checksum: %.6f\n",
           best_sec, gflops, checksum);

    free(A);
    free(B);
    free(C);
    return 0;
}