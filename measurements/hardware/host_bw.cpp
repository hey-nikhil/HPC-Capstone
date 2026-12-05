// host_bw.cpp: host memory bandwidth vs thread count (the CPU half of a KV reload).
//
//   g++ -O3 -march=native -fopenmp measurements/hardware/host_bw.cpp -o measurements/hardware/host_bw
//   OMP_PLACES=cores OMP_PROC_BIND=close measurements/hardware/host_bw stream > results/<tag>/omp/stream.csv
//   OMP_PLACES=cores OMP_PROC_BIND=close measurements/hardware/host_bw gather > results/<tag>/omp/gather.csv
//
// stream: a[i] = b[i] + s*c[i] over 3 x 512 MiB. GB/s counts 24 bytes/element (2 reads + 1 write, no write-allocate).
// gather: copy random blocks of `block` bytes out of a 1 GiB pool into one contiguous 256 MiB buffer, as a CPU tier
//         would before the PCIe copy. GB/s counts bytes copied. Block sizes: 4 KiB, 64 KiB, 1.5 MiB (a 16-token MHA block).
// Threads 1..16 (8 cores, 2 SMT threads each; with OMP_PLACES=cores threads 9-16 share cores). 1 warm-up + 5 trials.
#include <omp.h>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>

static const int TRIALS = 5;
static int MAX_THREADS = 16;                         // argv[2], config.yaml machine.omp_max_threads

static void stream() {
    const size_t n = 64u << 20;                       // 64M doubles = 512 MiB per array
    double *a = (double*)aligned_alloc(64, n * 8), *b = (double*)aligned_alloc(64, n * 8), *c = (double*)aligned_alloc(64, n * 8);
    #pragma omp parallel for
    for (size_t i = 0; i < n; i++) { a[i] = 0; b[i] = 1; c[i] = 2; }     // first touch
    printf("kind,threads,block_bytes,trial,gb_s\n");
    for (int th = 1; th <= MAX_THREADS; th++) {
        omp_set_num_threads(th);
        for (int t = -1; t < TRIALS; t++) {           // t = -1 is the warm-up
            double t0 = omp_get_wtime();
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; i++) a[i] = b[i] + 3.0 * c[i];
            double s = omp_get_wtime() - t0;
            if (t >= 0) printf("stream,%d,0,%d,%.3f\n", th, t, 24.0 * n / s / 1e9);
        }
    }
    printf("# check %f\n", a[n / 2]);                 // keeps the compiler from dropping the loop
}

static void gather() {
    const size_t pool = 1ull << 30, dst_bytes = 256ull << 20;
    uint8_t *src = (uint8_t*)aligned_alloc(4096, pool), *dst = (uint8_t*)aligned_alloc(4096, dst_bytes);
    #pragma omp parallel for
    for (size_t i = 0; i < pool; i += 4096) memset(src + i, (int)(i >> 12), 4096);
    memset(dst, 0, dst_bytes);
    printf("kind,threads,block_bytes,trial,gb_s\n");
    for (size_t block : {4096ul, 65536ul, 1572864ul}) {
        size_t nb = dst_bytes / block, npool = pool / block;
        std::vector<size_t> idx(nb);                  // fixed pseudo-random block order (same for every thread count)
        uint64_t x = 88172645463325252ull;
        for (size_t i = 0; i < nb; i++) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; idx[i] = x % npool; }
        for (int th = 1; th <= MAX_THREADS; th++) {
            omp_set_num_threads(th);
            for (int t = -1; t < TRIALS; t++) {
                double t0 = omp_get_wtime();
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < nb; i++) memcpy(dst + i * block, src + idx[i] * block, block);
                double s = omp_get_wtime() - t0;
                if (t >= 0) printf("gather,%d,%zu,%d,%.3f\n", th, block, t, nb * block / s / 1e9);
            }
        }
    }
    printf("# check %d\n", dst[12345]);
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: host_bw stream|gather [max_threads]\n"); return 1; }
    if (argc > 2) MAX_THREADS = atoi(argv[2]);
    if (!strcmp(argv[1], "stream")) stream(); else if (!strcmp(argv[1], "gather")) gather(); else return 1;
    return 0;
}
