// pipeline.c
// Compile: gcc pipeline.c -o pipeline -lOpenCL
// On Windows you may need to point include/lib paths for OpenCL SDK.

#define _CRT_SECURE_NO_WARNINGS
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include "blocking_sim.h"


#define MAX_LINE 32768
#define MAX_COLS 1024
#define MAX_LABEL_LEN 64

#ifdef _WIN32
#include <windows.h>
static long long epoch_ms_now() {
    FILETIME ft; GetSystemTimeAsFileTime(&ft);
    unsigned long long v = (((unsigned long long)ft.dwHighDateTime) << 32) | ft.dwLowDateTime;
    // FILETIME is 100-ns intervals since Jan 1 1601. Convert to ms since 1970.
    return (long long)((v / 10000ULL) - 11644473600000ULL);
}
#else
#include <sys/time.h>
static long long epoch_ms_now() {
    struct timeval tv; gettimeofday(&tv, NULL);
    return (long long)tv.tv_sec * 1000LL + tv.tv_usec / 1000;
}
#endif




// CRC32 table (polynomial 0xEDB88320) for stable hashing
static uint32_t crc_table[256];
static void init_crc32() {
    uint32_t c;
    for (int i = 0; i < 256; ++i) {
        c = (uint32_t)i;
        for (int j = 0; j < 8; ++j)
            c = (c & 1) ? (0xEDB88320L ^ (c >> 1)) : (c >> 1);
        crc_table[i] = c;
    }
}
static uint32_t crc32_buf(const unsigned char *buf, size_t len) {
    uint32_t c = 0xFFFFFFFF;
    for (size_t i = 0; i < len; ++i) {
        c = crc_table[(c ^ buf[i]) & 0xff] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFF;
}

// helpers: trim
static void trim_newline(char *s) {
    size_t n = strlen(s);
    while (n && (s[n-1] == '\n' || s[n-1] == '\r')) { s[n-1] = 0; --n; }
}

static double parse_timestamp(const char *s) {
    struct tm t;
    memset(&t, 0, sizeof(t));

    // Format: MM/DD/YYYY hh:mm:ss AM or PM
    int MM, DD, YYYY, hh, mm, ss;
    char ampm[3];

    if (sscanf(s, "%d/%d/%d %d:%d:%d %2s",
               &MM, &DD, &YYYY, &hh, &mm, &ss, ampm) == 7) {

        // Normalize AM/PM case
        if (ampm[0] >= 'a' && ampm[0] <= 'z') ampm[0] -= 32;
        if (ampm[1] >= 'a' && ampm[1] <= 'z') ampm[1] -= 32;

        // Convert 12-hour clock → 24-hour
        if (strcmp(ampm, "PM") == 0 && hh != 12) hh += 12;
        if (strcmp(ampm, "AM") == 0 && hh == 12) hh = 0;

        t.tm_year = YYYY - 1900;
        t.tm_mon  = MM - 1;
        t.tm_mday = DD;
        t.tm_hour = hh;
        t.tm_min  = mm;
        t.tm_sec  = ss;

        return (double)mktime(&t);
    }

    // Fallback: try "YYYY-MM-DD HH:MM:SS"
    if (sscanf(s, "%d-%d-%d %d:%d:%d",
               &YYYY, &MM, &DD, &hh, &mm, &ss) == 6) {

        t.tm_year = YYYY - 1900;
        t.tm_mon  = MM - 1;
        t.tm_mday = DD;
        t.tm_hour = hh;
        t.tm_min  = mm;
        t.tm_sec  = ss;

        return (double)mktime(&t);
    }

    // Fallback numeric
    char *end;
    double v = strtod(s, &end);
    if (end != s) return v;

    // Unknown format
    return NAN;
}


// Windows-safe simple CSV splitter (no quoted commas support)
static int split_csv_simple(char *line, char **out_fields, int max_fields) {
    int count = 0;
    char *p = line;

    while (count < max_fields) {
        out_fields[count++] = p;
        char *comma = strchr(p, ',');
        if (!comma) break;
        *comma = '\0';
        p = comma + 1;
    }
    return count;
}


static int find_col_index(char *header, const char **candidates, int candidates_n) {
    char *cols[MAX_COLS];
    char header_copy[MAX_LINE];
    strncpy(header_copy, header, sizeof(header_copy)-1);
    header_copy[sizeof(header_copy)-1] = 0;

    int colc = split_csv_simple(header_copy, cols, MAX_COLS);

    for (int i = 0; i < candidates_n; ++i) {
        for (int j = 0; j < colc; ++j) {
            // lowercase compare
            char a[256], b[256];
            strncpy(a, cols[j], 255); a[255]=0;
            strncpy(b, candidates[i], 255); b[255]=0;

            for (char *t=a; *t; ++t) if (*t >= 'A' && *t <= 'Z') *t += 32;
            for (char *t=b; *t; ++t) if (*t >= 'A' && *t <= 'Z') *t += 32;

            if (strstr(a, b)) return j;
        }
    }
    return -1;
}

static char *get_csv_field(char *line, int field_index) {
    char *fields[MAX_COLS];
    char tmp[MAX_LINE];

    strncpy(tmp, line, MAX_LINE-1);
    tmp[MAX_LINE-1] = 0;

    int n = split_csv_simple(tmp, fields, MAX_COLS);
    if (field_index < 0 || field_index >= n) return NULL;

    // trim spaces and quotes
    char *f = fields[field_index];
    while (*f == ' ' || *f == '"') f++;

    char *end = f + strlen(f) - 1;
    while (end > f && (*end==' ' || *end=='"' || *end=='\r' || *end=='\n'))
        *end-- = 0;

    return f;
}

int compare_float(const void *a, const void *b) {
    float fa = *(const float*)a;
    float fb = *(const float*)b;
    return (fa > fb) - (fa < fb);
}


static char *get_csv_field_by_index(char *line, int field_index) {
    static char tmp[MAX_LINE];
    char *fields[MAX_COLS];
    strncpy(tmp, line, MAX_LINE-1); tmp[MAX_LINE-1]=0;
    int n = split_csv_simple(tmp, fields, MAX_COLS);
    if (field_index < 0 || field_index >= n) return NULL;
    char *f = fields[field_index];
    while (*f == ' ' || *f == '"') f++;
    char *end = f + strlen(f) - 1;
    while (end > f && (*end == ' ' || *end == '"' || *end == '\r' || *end == '\n')) *end-- = 0;
    return f;
}

// ======== Load helpers for numeric data ========
double* load_vector(const char *path, int size) {
    double *v = (double*)malloc(size * sizeof(double));
    if (!v) { perror("malloc"); exit(1); }
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    for (int i = 0; i < size; i++) {
        if (fscanf(f, "%lf", &v[i]) != 1) { fprintf(stderr, "Error reading %s at element %d\n", path, i); exit(1); }
    }
    fclose(f);
    return v;
}
double** load_matrix(const char *path, int rows, int cols) {
    double **m = (double**)malloc(rows * sizeof(double*));
    if (!m) { perror("malloc"); exit(1); }
    for (int i = 0; i < rows; i++) {
        m[i] = (double*)malloc(cols * sizeof(double));
        if (!m[i]) { perror("malloc"); exit(1); }
    }
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            if (fscanf(f, "%lf", &m[i][j]) != 1) { fprintf(stderr, "Error reading %s at %d,%d\n", path, i, j); exit(1); }
        }
    }
    fclose(f);
    return m;
}

// ======== Activation & softmax ========
static inline double relu(double x) { return x > 0.0 ? x : 0.0; }
void softmax(double *x, int n) {
    double maxv = x[0];
    for (int i = 1; i < n; ++i) if (x[i] > maxv) maxv = x[i];
    double s = 0.0;
    for (int i = 0; i < n; ++i) { x[i] = exp(x[i] - maxv); s += x[i]; }
    if (s == 0.0) s = 1.0;
    for (int i = 0; i < n; ++i) x[i] /= s;
}

// ======== Network shapes (set for your model) ========
enum { N_FEATURES = 82 };
enum { N_H1 = 64 };
enum { N_H2 = 32 };
enum { N_OUT = 8 };

// ======== Model storage pointers ========
double *scaler_mean = NULL;
double *scaler_scale = NULL;

double **W0 = NULL; // N_FEATURES x N_H1
double *B0 = NULL;  // N_H1

double **W1 = NULL; // N_H1 x N_H2
double *B1 = NULL;  // N_H2

double **W2 = NULL; // N_H2 x N_OUT
double *B2 = NULL;  // N_OUT

char labels[N_OUT][MAX_LABEL_LEN];

// ======== Load label strings ========
void load_labels(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "Cannot open labels file %s\n", path); exit(1); }
    char buf[256];
    for (int i = 0; i < N_OUT; ++i) {
        if (!fgets(buf, sizeof(buf), f)) { fprintf(stderr, "labels.txt has fewer than %d lines\n", N_OUT); exit(1); }
        trim_newline(buf);
        strncpy(labels[i], buf, MAX_LABEL_LEN-1);
        labels[i][MAX_LABEL_LEN-1] = 0;
    }
    fclose(f);
}

// ======== NN forward (fills probs array of size N_OUT) ========
void nn_forward(double *input, double *probs) {
    static double h1[N_H1];
    static double h2[N_H2];
    // Layer 0: input (N_FEATURES) -> N_H1 (ReLU)
    for (int j = 0; j < N_H1; ++j) {
        double s = B0[j];
        for (int i = 0; i < N_FEATURES; ++i) s += input[i] * W0[i][j];
        h1[j] = relu(s);
    }
    // Layer 1: N_H1 -> N_H2 (ReLU)
    for (int j = 0; j < N_H2; ++j) {
        double s = B1[j];
        for (int i = 0; i < N_H1; ++i) s += h1[i] * W1[i][j];
        h2[j] = relu(s);
    }
    // Output layer: N_H2 -> N_OUT (linear -> softmax)
    for (int j = 0; j < N_OUT; ++j) {
        double s = B2[j];
        for (int i = 0; i < N_H2; ++i) s += h2[i] * W2[i][j];
        probs[j] = s;
    }
    softmax(probs, N_OUT);
}

// ======== Helper to parse header and select features ========
int is_drop_column(const char *colname) {
    // case-insensitive check for common ID fields
    char tmp[256]; strncpy(tmp, colname, 255); tmp[255] = 0;
    for (char *p = tmp; *p; ++p) if (*p >= 'A' && *p <= 'Z') *p += 32;
    if (strstr(tmp, "flow id") || strstr(tmp, "source ip") || strstr(tmp, "destination ip") ||
        strstr(tmp, "timestamp") || strstr(tmp, "label")) return 1;
    return 0;
}



int main(int argc, char **argv) {



    if (argc < 3) {
        printf("Usage: %s <input_combined_csv> <window_seconds>\nExample: %s cic_combined.csv 1.0\n", argv[0], argv[0]);
        return 1;
    }
    blocking_init("run_log.jsonl");

    const char *csv_path = argv[1];
    double window_seconds = atof(argv[2]);
    if (window_seconds <= 0.0) window_seconds = 1.0;

    FILE *runlog = fopen("run_log.jsonl","a");
    fprintf(runlog, "{\"evt\":\"run_start\",\"time_ms\":%lld,\"window_s\":%.3f}\n",
        epoch_ms_now(), window_seconds);
    fflush(runlog);

    init_crc32();

    // candidate column names
    const char *time_cands[] = {"Timestamp","time","flow start","starttime","ts","unix time","epoch"};
    const char *ip_cands[] = {"src ip","Source IP","src_ip","srcip","sip","sourceip"};
    const char *label_cands[] = {"Label","class","attack","attack_type"};

    FILE *f = fopen(csv_path, "r");
    if (!f) { perror("open input csv"); return 1; }

    char line[MAX_LINE];
    // read header
    if (!fgets(line, sizeof(line), f)) { printf("Empty file?\n"); fclose(f); return 1; }
    trim_newline(line);
    char header_copy[MAX_LINE];
    strncpy(header_copy, line, sizeof(header_copy)-1); header_copy[sizeof(header_copy)-1]=0;

    int time_col = find_col_index(header_copy, time_cands, sizeof(time_cands)/sizeof(time_cands[0]));
    int ip_col = find_col_index(header_copy, ip_cands, sizeof(ip_cands)/sizeof(ip_cands[0]));
    int label_col = find_col_index(header_copy, label_cands, sizeof(label_cands)/sizeof(label_cands[0]));

    printf("Detected columns: time_col=%d, ip_col=%d, label_col=%d\n", time_col, ip_col, label_col);
    if (ip_col < 0) { printf("Cannot find source IP column. Edit ip_cands in code if necessary.\n"); fclose(f); return 1; }

    // First pass: count lines, collect timestamps & IP buckets
    size_t flow_count = 0;
    double tmin = 1e300, tmax = -1e300;
    // We'll store timestamps in dynamic arrays
    double *timestamps = NULL;
    uint8_t *buckets = NULL;
    size_t alloc = 0;

    while (fgets(line, sizeof(line), f)) {
        trim_newline(line);
        if (line[0] == 0) continue;
        // enlarge arrays if needed
        if (flow_count + 1 > alloc) {
            size_t new_alloc = alloc == 0 ? 1<<20 : alloc * 2; // start at ~1M entries
            double *nt = realloc(timestamps, new_alloc * sizeof(double));
            uint8_t *nb = realloc(buckets, new_alloc * sizeof(uint8_t));
            if (!nt || !nb) { printf("Out of memory allocating arrays\n"); return 1; }
            timestamps = nt; buckets = nb; alloc = new_alloc;
        }
        // if no time column detected, we will create pseudo-time by row index later
        double ts = NAN;
        if (time_col >= 0) {
            char *time_field = get_csv_field(line, time_col);
            if (time_field) ts = parse_timestamp(time_field);
        }
        if (isnan(ts)) ts = (double)flow_count; // fallback: monotonic pseudo-time

        // parse IP field
        char *ip_field = get_csv_field(line, ip_col);
        if (!ip_field) ip_field = "0.0.0.0";

        uint32_t crc = crc32_buf((const unsigned char*)ip_field, strlen(ip_field));
        uint8_t b = (uint8_t)(crc & 0xff);

        timestamps[flow_count] = ts;
        buckets[flow_count] = b;

        if (ts < tmin) tmin = ts;
        if (ts > tmax) tmax = ts;
        flow_count++;
    }
    fclose(f);

    printf("Flows read: %zu; tmin=%f tmax=%f\n", flow_count, tmin, tmax);

    // compute window indices
    int window_count = (int)(floor((tmax - tmin) / window_seconds) + 1);
    if (window_count <= 0) window_count = 1;
    printf("Window seconds=%.3f => window_count=%d\n", window_seconds, window_count);

    int *window_idx = (int*)malloc(flow_count * sizeof(int));
    if (!window_idx) { printf("Out of mem for window_idx\n"); return 1; }

    for (size_t i = 0; i < flow_count; ++i) {
        window_idx[i] = (int)floor((timestamps[i] - tmin) / window_seconds);
        if (window_idx[i] < 0) window_idx[i] = 0;
        if (window_idx[i] >= window_count) window_idx[i] = window_count - 1;
    }

    // Free timestamps if you want to save memory (we don't need them after window_idx computed)
    free(timestamps);

    // --- OpenCL setup ---
    // Load kernel source
    FILE *kf = fopen("entropy.cl", "rb");
    if (!kf) { printf("Cannot open entropy.cl\n"); return 1; }

    fseek(kf, 0, SEEK_END);
    size_t ksz = ftell(kf);
    fseek(kf, 0, SEEK_SET);

    if (ksz == 0) { printf("Kernel file is empty\n"); fclose(kf); return 1; }

    char *ksrc = malloc(ksz + 1);
    if (!ksrc) { printf("Out of memory for kernel source\n"); fclose(kf); return 1; }

    if (fread(ksrc, 1, ksz, kf) != ksz) {
        printf("Failed to read kernel file\n");
        free(ksrc);
        fclose(kf);
        return 1;
    }

    ksrc[ksz] = 0;  // null-terminate
    fclose(kf);


    cl_int ret;
    cl_platform_id platform_id = NULL;
    cl_device_id device_id = NULL;
    cl_uint num_platforms;
    ret = clGetPlatformIDs(1, &platform_id, &num_platforms);
    if (ret != CL_SUCCESS) { printf("clGetPlatformIDs failed: %d\n", ret); return 1; }
    ret = clGetDeviceIDs(platform_id, CL_DEVICE_TYPE_GPU, 1, &device_id, NULL);
    if (ret != CL_SUCCESS) {
        printf("No GPU device found (ret=%d). Trying CPU device.\n", ret);
        ret = clGetDeviceIDs(platform_id, CL_DEVICE_TYPE_CPU, 1, &device_id, NULL);
        if (ret != CL_SUCCESS) { printf("No CPU device found either.\n"); return 1; }
    }

    cl_context context = clCreateContext(NULL, 1, &device_id, NULL, NULL, &ret);
    cl_command_queue queue = clCreateCommandQueue(context, device_id, 0, &ret);

    // Create device buffers
    cl_mem buf_win = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                (size_t)flow_count * sizeof(int), window_idx, &ret);
    cl_mem buf_bucket = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                (size_t)flow_count * sizeof(uint8_t), buckets, &ret);
    cl_mem buf_out = clCreateBuffer(context, CL_MEM_WRITE_ONLY,
                (size_t)window_count * sizeof(float), NULL, &ret);

    // Build program
    cl_program program = clCreateProgramWithSource(context, 1, (const char**)&ksrc, &ksz, &ret);
    ret = clBuildProgram(program, 1, &device_id, NULL, NULL, NULL);
    if (ret != CL_SUCCESS) {
        // get build log
        size_t log_size;
        clGetProgramBuildInfo(program, device_id, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
        char *log = malloc(log_size+1);
        clGetProgramBuildInfo(program, device_id, CL_PROGRAM_BUILD_LOG, log_size, log, NULL);
        log[log_size]=0;
        printf("Build failed:\n%s\n", log);
        free(log);
        return 1;
    }
    cl_kernel kernel = clCreateKernel(program, "entropy_per_window", &ret);

    // set args
    ret = clSetKernelArg(kernel, 0, sizeof(cl_mem), &buf_win);
    ret |= clSetKernelArg(kernel, 1, sizeof(cl_mem), &buf_bucket);
    int fcount_i = (int)flow_count;
    ret |= clSetKernelArg(kernel, 2, sizeof(int), &fcount_i);
    ret |= clSetKernelArg(kernel, 3, sizeof(int), &window_count);
    ret |= clSetKernelArg(kernel, 4, sizeof(cl_mem), &buf_out);
    if (ret != CL_SUCCESS) { printf("clSetKernelArg failed %d\n", ret); return 1; }

    // run kernel
    size_t global_work = (size_t)window_count;
    ret = clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &global_work, NULL, 0, NULL, NULL);
    clFinish(queue);

    // read results
    float *entropy = (float*)malloc(window_count * sizeof(float));
    ret = clEnqueueReadBuffer(queue, buf_out, CL_TRUE, 0, window_count * sizeof(float), entropy, 0, NULL, NULL);
    if (ret != CL_SUCCESS) { printf("clEnqueueReadBuffer fail %d\n", ret); return 1; }

    for (int i=0;i<window_count;i++){
        fprintf(runlog, "{\"evt\":\"entropy_window\",\"time_ms\":%lld,\"window_id\":%d,\"entropy\":%.6f}\n",
        epoch_ms_now(), i, entropy[i]); 
    }
    fflush(runlog);

    // compute mean/std
    double mean = 0.0;
    for (int i = 0; i < window_count; ++i) mean += entropy[i];
    mean /= window_count;
    double var = 0.0;
    for (int i = 0; i < window_count; ++i) {
        double d = entropy[i] - mean; var += d*d;
    }
    var /= window_count;
    double std = sqrt(var);
    
    // ---- Robust thresholding using Median + MAD ----

    // Step 1: compute median
    float *tmp = (float*)malloc(window_count * sizeof(float));
    memcpy(tmp, entropy, window_count * sizeof(float));
    qsort(tmp, window_count, sizeof(float), compare_float);
    double median = tmp[window_count/2];

    // Step 2: compute MAD (Median Absolute Deviation)
    for (int i = 0; i < window_count; i++)
        tmp[i] = fabs(entropy[i] - median);

    qsort(tmp, window_count, sizeof(float), compare_float);
    double mad = tmp[window_count/2];
    free(tmp);

    // Scale MAD to approximate standard deviation (1.4826 is a known factor)
    double scaled_mad = 1.4826 * mad;

    // Only low-entropy detection (DDoS signature)
    double low_th = median - 1.0 * scaled_mad;

    printf("Median=%.6f MAD=%.6f ScaledMAD=%.6f\n", median, mad, scaled_mad);
    printf("low_th=%.6f\n", low_th);

    // mark suspect windows
    int *is_suspect = (int*)calloc(window_count, sizeof(int));
    int suspect_count = 0;

    for (int i = 0; i < window_count; ++i) {
        if (entropy[i] < low_th) {
            is_suspect[i] = 1;
            suspect_count++;
            fprintf(runlog, "{\"evt\":\"suspect_window\",\"time_ms\":%lld,\"window_id\":%d,\"entropy\":%.6f}\n",
            epoch_ms_now(), i, entropy[i]);
        }
    }

    printf("Suspect windows: %d / %d\n", suspect_count, window_count);








    // Pass 2: re-open CSV and write suspect flows
    FILE *fin = fopen(csv_path, "r");
    if (!fin) { perror("open csv pass2"); return 1; }
    FILE *fout = fopen("suspect_flows_for_svm.csv", "w");
    if (!fout) { perror("open suspect output"); return 1; }

    // copy header
    if (!fgets(line, sizeof(line), fin)) { printf("unexpected EOF\n"); return 1; }
    fputs(line, fout); // header

    size_t idx = 0;
    while (fgets(line, sizeof(line), fin)) {
        trim_newline(line);
        if (idx >= flow_count) break;
        int w = window_idx[idx];
        if (w >=0 && w < window_count && is_suspect[w]) {
            fputs(line, fout);
            fputc('\n', fout);
        }
        idx++;
    }
    fclose(fin); fclose(fout);

    printf("Suspect flows written to suspect_flows_for_svm.csv\n");


    const char *in_csv = argv[1];
    const char *out_csv = "classifiedFlows.csv";


    // Load model files
    scaler_mean = load_vector("scaler_mean.txt", N_FEATURES);
    scaler_scale = load_vector("scaler_scale.txt", N_FEATURES);

    W0 = load_matrix("layer_0_weights.txt", N_FEATURES, N_H1);
    B0 = load_vector("layer_0_biases.txt", N_H1);

    W1 = load_matrix("layer_1_weights.txt", N_H1, N_H2);
    B1 = load_vector("layer_1_biases.txt", N_H2);

    W2 = load_matrix("layer_2_weights.txt", N_H2, N_OUT);
    B2 = load_vector("layer_2_biases.txt", N_OUT);

    load_labels("labels.txt");

    // === Reopen files for classifier ===
    fin = fopen(in_csv, "r");
    if (!fin) { perror("open input csv"); return 1; }

    fout = fopen(out_csv, "w");
    if (!fout) { perror("open output csv"); fclose(fin); return 1; }

    //char line[MAX_LINE];
    if (!fgets(line, sizeof(line), fin)) { fprintf(stderr, "empty input\n"); return 1; }
    trim_newline(line);

    // Parse header and determine which columns are feature cols
    char *cols[MAX_COLS];
    //char header_copy[MAX_LINE];
    strncpy(header_copy, line, sizeof(header_copy)-1); header_copy[sizeof(header_copy)-1]=0;
    int ncols = split_csv_simple(header_copy, cols, MAX_COLS);

    int feature_cols[N_FEATURES];
    int feature_count = 0;
    int label_col_index = -1;

    // Determine columns: keep all numeric columns except drop-list
    // We assume the original CSV columns order is same as training (features in same order)
    // We'll pick columns that are not dropped; keep the first N_FEATURES of them.
    for (int i = 0; i < ncols && feature_count < N_FEATURES; ++i) {
        char namebuf[256];
        strncpy(namebuf, cols[i], 255); namebuf[255]=0;
        // trim spaces/quotes
        char *s = namebuf;
        while (*s == ' ' || *s == '"') s++;
        char *end = s + strlen(s) - 1;
        while (end > s && (*end==' ' || *end=='"')) *end-- = 0;
        if (is_drop_column(s)) {
            // detect label col explicitly
            char lower[256]; strncpy(lower, s, 255); lower[255]=0;
            for (char *p = lower; *p; ++p) if (*p >= 'A' && *p <= 'Z') *p += 32;
            if (strstr(lower, "label")) label_col_index = i;
            continue;
        }
        // accept this column as feature
        feature_cols[feature_count++] = i;
    }

    if (feature_count != N_FEATURES) {
        fprintf(stderr, "Warning: detected feature_count=%d but expected %d. Adjust feature selection.\n", feature_count, N_FEATURES);
        // If fewer, try to include more columns until we reach N_FEATURES
        for (int i = 0; i < ncols && feature_count < N_FEATURES; ++i) {
            int already = 0;
            for (int k = 0; k < feature_count; ++k) if (feature_cols[k] == i) { already = 1; break; }
            if (already) continue;
            if (i == label_col_index) continue;
            feature_cols[feature_count++] = i;
        }
        if (feature_count != N_FEATURES) {
            fprintf(stderr, "Fatal: cannot locate %d feature columns (found %d). Check CSV header.\n", N_FEATURES, feature_count);
            return 1;
        }
    }

    // Write output header: original header + predicted_label + predicted_prob
    fprintf(fout, "%s,pred_label,pred_prob\n", line);

    // Read each line, extract features, normalize, predict
    long processed = 0;
    while (fgets(line, sizeof(line), fin)) {
        trim_newline(line);
        if (line[0] == 0) continue;

        // Copy original line for output before splitting
        char original_line[MAX_LINE];
        strncpy(original_line, line, MAX_LINE - 1);
        original_line[MAX_LINE - 1] = 0;

        // --- Extract CSV fields ---
        double input[N_FEATURES];
        char tmp[MAX_LINE];
        strncpy(tmp, line, MAX_LINE - 1); tmp[MAX_LINE - 1] = 0;

        char *fields[MAX_COLS];
        int fcount = split_csv_simple(tmp, fields, MAX_COLS);

        // ==== GET SOURCE IP (for blocking) ====
        char *src_ip_str = fields[2];

        if (!src_ip_str) src_ip_str = "0.0.0.0";
        uint32_t sip = parse_ipv4(src_ip_str);

        long long now = epoch_ms_now();

        // ====== 1) BLOCKING CHECK BEFORE INFERENCE ======
        if (rtbh_is_blocked(sip) ||
            ipt_check_block(sip, now, 0 /*bytes*/, "UNKNOWN")) 
        {
            // Log & skip processing
            FILE *nnlog = fopen("nn_log.jsonl", "a");
            fprintf(nnlog,
                "{\"evt\":\"packet_skipped_blocked\",\"time_ms\":%lld,"
                "\"flow_index\":%ld,\"src_ip\":\"%s\"}\n",
                now, processed, src_ip_str
            );
            fclose(nnlog);
            continue;
        }

        // ===== Extract features (same code as before) =====
        for (int fi = 0; fi < N_FEATURES; ++fi) {
            int colidx = feature_cols[fi];
            double val = 0.0;
            if (colidx < fcount) {
                char *fld = fields[colidx];
                while (*fld == ' ' || *fld == '"') fld++;
                char *endp = fld + strlen(fld) - 1;
                while (endp > fld && (*endp==' ' || *endp=='"')) *endp-- = 0;

                if (fld[0] == 0) val = 0.0;
                else {
                    char *e;
                    val = strtod(fld, &e);
                    if (e == fld) val = 0.0;
                }
            }
            double s = scaler_scale[fi];
            if (s == 0.0) s = 1.0;
            input[fi] = (val - scaler_mean[fi]) / s;
        }

        // ====== 2) NEURAL NETWORK INFERENCE ======
        double probs[N_OUT];
        long long t_before = epoch_ms_now();
        nn_forward(input, probs);
        long long t_after = epoch_ms_now();
        double infer_ms = (double)(t_after - t_before);

        // get best prediction
        int best = 0;
        for (int k = 1; k < N_OUT; ++k)
            if (probs[k] > probs[best]) best = k;

        char *pred_label = labels[best];
        double confidence = probs[best];

        // ===== 3) LOG FLOW CLASSIFIED =====
        FILE *nnlog = fopen("nn_log.jsonl", "a");
        fprintf(nnlog,
            "{\"evt\":\"flow_classified\",\"time_ms\":%lld,"
            "\"flow_index\":%ld,\"src_ip\":\"%s\","
            "\"pred_label\":\"%s\",\"pred_prob\":%.6f,"
            "\"infer_ms\":%.3f}\n",
            t_after, processed, src_ip_str, pred_label, confidence, infer_ms
        );
        fclose(nnlog);

        // ===== 4) APPLY BLOCKING POLICY AFTER INFERENCE =====
        if (strcmp(pred_label, "BENIGN") != 0) {

            if (confidence > 0.90) {
                char cidr[64];
                snprintf(cidr, sizeof(cidr), "%s/32", src_ip_str);
                rtbh_add_cidr(cidr, 5 * 60 * 1000);

                FILE *nnlog = fopen("nn_log.jsonl", "a");
                fprintf(nnlog,
                    "{\"evt\":\"block_action\",\"action\":\"RTBH_ADD\","
                    "\"src_ip\":\"%s\",\"ttl_ms\":300000,\"time_ms\":%lld}\n",
                    src_ip_str, t_after
                );
                fclose(nnlog);
            }
            else if (confidence > 0.75) {
                ipt_add_drop(sip, 60 * 1000);

                FILE *nnlog = fopen("nn_log.jsonl", "a");
                fprintf(nnlog,
                    "{\"evt\":\"block_action\",\"action\":\"IPT_DROP\","
                    "\"src_ip\":\"%s\",\"ttl_ms\":60000,\"time_ms\":%lld}\n",
                    src_ip_str, t_after
                );
                fclose(nnlog);
            }
            else {
                ipt_add_rate_limit(sip, 2000.0, 60 * 1000);
                FILE *nnlog = fopen("nn_log.jsonl", "a");
                fprintf(nnlog,
                    "{\"evt\":\"block_action\",\"action\":\"IPT_RATE_LIMIT\","
                    "\"src_ip\":\"%s\",\"rate\":2000,"
                    "\"ttl_ms\":60000,\"time_ms\":%lld}\n",
                    src_ip_str, t_after
                );
                fclose(nnlog);
            }
        }

        // ====== 5) WRITE OUTPUT CSV ======
        fprintf(fout, "%s,%s,%.6f\n", original_line, pred_label, confidence);

        processed++;
        if ((processed & 0x3FFF) == 0) fflush(fout);
    

    }

    printf("Processed %ld lines. Output saved to %s\n", processed, out_csv);

    // free memory (not strictly necessary at exit)
    free(scaler_mean); free(scaler_scale);
    for (int i = 0; i < N_FEATURES; ++i) free(W0[i]); free(W0);
    free(B0);
    for (int i = 0; i < N_H1; ++i) free(W1[i]); free(W1);
    free(B1);
    for (int i = 0; i < N_H2; ++i) free(W2[i]); free(W2);
    free(B2);

    fclose(fin);
    fclose(fout);

    fprintf(runlog, "{\"evt\":\"run_end\",\"time_ms\":%lld,\"processed_flows\":%ld}\n", epoch_ms_now(), processed);
    fclose(runlog);

    blocking_shutdown();


   
    // cleanup
    free(buckets); free(window_idx); free(ksrc); free(entropy); free(is_suspect);
    clReleaseMemObject(buf_win); clReleaseMemObject(buf_bucket); clReleaseMemObject(buf_out);
    clReleaseKernel(kernel); clReleaseProgram(program); clReleaseCommandQueue(queue); clReleaseContext(context);
    return 0;
}
