// entropy.cl
__kernel void entropy_per_window(
    __global const int *window_idx,
    __global const uchar *bucket,
    const int flow_count,
    const int window_count,
    __global float *out_entropy)
{
    int w = get_global_id(0);
    if (w >= window_count) return;

    uint hist[256];
    for (int i = 0; i < 256; i++)
        hist[i] = 0;

    // build histogram for window w
    for (int i = 0; i < flow_count; i++) {
        if (window_idx[i] == w) {
            uchar b = bucket[i];
            hist[b]++;
        }
    }

    // compute entropy
    uint total = 0;
    for (int i = 0; i < 256; i++)
        total += hist[i];

    float H = 0.0f;
    if (total > 0) {
        for (int i = 0; i < 256; i++) {
            uint c = hist[i];
            if (c > 0) {
                float p = (float)c / (float)total;
                H += -p * (log(p) / log(2.0f));
            }
        }
    }

    out_entropy[w] = H;
}
