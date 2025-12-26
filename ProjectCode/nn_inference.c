// nn_inference.c
// Usage: nn_inference.exe suspect_flows_for_svm.csv classified_flows.csv
// Compile: gcc nn_inference.c -o nn_inference.exe -lm

#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <ctype.h>
#include <stdint.h>

#define MAX_LINE 32768
#define MAX_COLS 1024
#define MAX_LABEL_LEN 64

// ======== CSV helpers (simple splitter, no RFC quoted fields) ========
static void trim_newline(char *s) {
    size_t n = strlen(s);
    while (n && (s[n-1] == '\n' || s[n-1] == '\r')) { s[n-1] = 0; --n; }
}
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

// ======== Main ========
int main(int argc, char **argv) {
    if (argc < 3) {
        printf("Usage: %s suspect_flows_for_svm.csv classified_flows.csv\n", argv[0]);
        return 1;
    }
    const char *in_csv = argv[1];
    const char *out_csv = argv[2];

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

    // Open input CSV
    FILE *fin = fopen(in_csv, "r");
    if (!fin) { perror("open input csv"); return 1; }
    FILE *fout = fopen(out_csv, "w");
    if (!fout) { perror("open output csv"); return 1; }

    char line[MAX_LINE];
    if (!fgets(line, sizeof(line), fin)) { fprintf(stderr, "empty input\n"); return 1; }
    trim_newline(line);

    // Parse header and determine which columns are feature cols
    char *cols[MAX_COLS];
    char header_copy[MAX_LINE];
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

        // split into fields (we will re-use get_csv_field_by_index approach)
        // But we need to preserve original line for output; we already have it.

        // Extract features
        double input[N_FEATURES];
        char tmp[MAX_LINE];
        strncpy(tmp, line, MAX_LINE-1); tmp[MAX_LINE-1]=0;
        char *fields[MAX_COLS];
        int fcount = split_csv_simple(tmp, fields, MAX_COLS);
        // If fields < max, missing values will be treated as 0
        for (int fi = 0; fi < N_FEATURES; ++fi) {
            int colidx = feature_cols[fi];
            double val = 0.0;
            if (colidx < fcount) {
                // parse numeric; if not numeric, try to strip non-digit
                char *fld = fields[colidx];
                // remove surrounding quotes/spaces
                while (*fld == ' ' || *fld == '"') fld++;
                char *endp = fld + strlen(fld) - 1;
                while (endp > fld && (*endp == ' ' || *endp == '"')) *endp-- = 0;
                if (fld[0] == 0) val = 0.0;
                else {
                    char *e;
                    val = strtod(fld, &e);
                    if (e == fld) {
                        // not a straight number; attempt to extract digits (fallback)
                        val = 0.0;
                    }
                }
            } else {
                val = 0.0;
            }
            // normalize with scaler (avoid divide by zero)
            double s = scaler_scale[fi];
            if (s == 0.0) s = 1.0;
            input[fi] = (val - scaler_mean[fi]) / s;
        }

        // predict
        double probs[N_OUT];
        nn_forward(input, probs);

        // get best
        int best = 0;
        for (int k = 1; k < N_OUT; ++k) if (probs[k] > probs[best]) best = k;

        // write original CSV line + predicted label + prob
        fprintf(fout, "%s,%s,%.6f\n", line, labels[best], probs[best]);

        processed++;
        if ((processed & 0x3FFF) == 0) {
            // periodic flush
            fflush(fout);
        }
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
    return 0;
}
