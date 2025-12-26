// blocking_sim.c
#include "blocking_sim.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "Ws2_32.lib")
#else
#include <arpa/inet.h>
#include <sys/time.h>
#endif

#define MAX_RTBH 1024
#define MAX_IPT  8192

static rtbh_entry_t rtbh_table[MAX_RTBH];
static int rtbh_count = 0;

static ipt_rule_t ipt_table[MAX_IPT];
static int ipt_count = 0;

static FILE *runlog_f = NULL;

// --- TIME FUNCTION ---------------------------------------------------------
static long long epoch_ms_now_local() {
#ifdef _WIN32
    FILETIME ft; GetSystemTimeAsFileTime(&ft);
    unsigned long long v = (((unsigned long long)ft.dwHighDateTime) << 32) | ft.dwLowDateTime;
    return (long long)((v / 10000ULL) - 11644473600000ULL);
#else
    struct timeval tv; gettimeofday(&tv, NULL);
    return (long long)tv.tv_sec * 1000LL + tv.tv_usec / 1000;
#endif
}

// --- INIT / SHUTDOWN -------------------------------------------------------
void blocking_init(const char *runlog_path) {

#ifdef _WIN32
    WSADATA wsa;
    WSAStartup(MAKEWORD(2,2), &wsa);
#endif

    if (runlog_path) runlog_f = fopen(runlog_path, "a");
}

void blocking_shutdown(void) {
    if (runlog_f) { fclose(runlog_f); runlog_f = NULL; }

#ifdef _WIN32
    WSACleanup();
#endif
}

// parse "a.b.c.d/n" or "a.b.c.d"
static int parse_cidr(const char *cidr, uint32_t *ip_out, int *prefix_out) {
    if (!cidr) return 0;
    char copy[64]; strncpy(copy, cidr, sizeof(copy)-1); copy[sizeof(copy)-1]=0;
    char *slash = strchr(copy, '/');
    int prefix = 32;
    if (slash) {
        *slash = 0;
        prefix = atoi(slash+1);
        if (prefix < 0 || prefix > 32) return 0;
    }
    struct in_addr a;
    if (inet_pton(AF_INET, copy, &a) != 1) return 0;
    *ip_out = ntohl(a.s_addr);
    *prefix_out = prefix;
    return 1;
}

uint32_t parse_ipv4(const char *s) {
    if (!s) return 0;
    struct in_addr a;
    if (inet_pton(AF_INET, s, &a) != 1) return 0;
    return ntohl(a.s_addr);
}

static int cidr_match(uint32_t ip, uint32_t base, int prefix) {
    if (prefix == 0) return 1;
    uint32_t mask = prefix == 32 ? 0xFFFFFFFFu : (~0u << (32 - prefix));
    return (ip & mask) == (base & mask);
}

// RTBH
void rtbh_add_cidr(const char *cidr, long ttl_ms) {
    if (rtbh_count >= MAX_RTBH) return;
    uint32_t base; int prefix;
    if (!parse_cidr(cidr, &base, &prefix)) return;
    long long expire = 0;
    if (ttl_ms > 0) expire = epoch_ms_now_local() + ttl_ms;
    rtbh_entry_t e = { base, prefix, expire };
    rtbh_table[rtbh_count++] = e;
    if (runlog_f) {
        fprintf(runlog_f, "{\"evt\":\"block_action\",\"time_ms\":%lld,\"action\":\"RTBH_ADD\",\"target\":\"%s\",\"ttl_ms\":%ld}\n",
                epoch_ms_now_local(), cidr, ttl_ms);
        fflush(runlog_f);
    }
}

void rtbh_remove_cidr(const char *cidr) {
    uint32_t base; int prefix;
    if (!parse_cidr(cidr, &base, &prefix)) return;
    for (int i = 0; i < rtbh_count; ++i) {
        if (rtbh_table[i].ip == base && rtbh_table[i].mask == prefix) {
            rtbh_table[i] = rtbh_table[rtbh_count-1];
            rtbh_count--;
            if (runlog_f) {
                fprintf(runlog_f, "{\"evt\":\"block_action\",\"time_ms\":%lld,\"action\":\"RTBH_REMOVE\",\"target\":\"%s\"}\n",
                        epoch_ms_now_local(), cidr);
                fflush(runlog_f);
            }
            return;
        }
    }
}

int rtbh_is_blocked(uint32_t ip) {
    long long now = epoch_ms_now_local();
    for (int i = 0; i < rtbh_count; ++i) {
        if (rtbh_table[i].expire_ms && rtbh_table[i].expire_ms <= now) {
            rtbh_table[i] = rtbh_table[rtbh_count-1];
            rtbh_count--;
            i--; continue;
        }
        if (cidr_match(ip, rtbh_table[i].ip, rtbh_table[i].mask)) return 1;
    }
    return 0;
}

// IPTABLES simulation

static int ipt_find_idx(uint32_t ip) {
    for (int i = 0; i < ipt_count; ++i) if (ipt_table[i].ip == ip) return i;
    return -1;
}

void ipt_add_drop(uint32_t ip, long ttl_ms) {
    int idx = ipt_find_idx(ip);
    long long expire = (ttl_ms>0) ? epoch_ms_now_local() + ttl_ms : 0;
    if (idx >= 0) {
        ipt_table[idx].type = RULE_DROP;
        ipt_table[idx].expire_ms = expire;
        return;
    }
    if (ipt_count >= MAX_IPT) return;
    ipt_table[ipt_count].ip = ip;
    ipt_table[ipt_count].type = RULE_DROP;
    ipt_table[ipt_count].rate_bytes_per_sec = 0.0;
    ipt_table[ipt_count].last_check_ms = epoch_ms_now_local();
    ipt_table[ipt_count].tokens = 0.0;
    ipt_table[ipt_count].expire_ms = expire;
    ipt_table[ipt_count].blocked_bytes = 0;
    ipt_table[ipt_count].blocked_pkts = 0;
    ipt_count++;
    if (runlog_f) {
        struct in_addr a; a.s_addr = htonl(ip);
        char buf[64]; inet_ntop(AF_INET, &a, buf, sizeof(buf));
        fprintf(runlog_f, "{\"evt\":\"block_action\",\"time_ms\":%lld,\"action\":\"IPT_ADD_DROP\",\"target\":\"%s\",\"ttl_ms\":%ld}\n",
                epoch_ms_now_local(), buf, ttl_ms);
        fflush(runlog_f);
    }
}

void ipt_add_rate_limit(uint32_t ip, double bytes_per_sec, long ttl_ms) {
    int idx = ipt_find_idx(ip);
    long long expire = (ttl_ms>0) ? epoch_ms_now_local() + ttl_ms : 0;
    if (idx >= 0) {
        ipt_table[idx].type = RULE_RATE_LIMIT;
        ipt_table[idx].rate_bytes_per_sec = bytes_per_sec;
        ipt_table[idx].expire_ms = expire;
        return;
    }
    if (ipt_count >= MAX_IPT) return;
    ipt_table[ipt_count].ip = ip;
    ipt_table[ipt_count].type = RULE_RATE_LIMIT;
    ipt_table[ipt_count].rate_bytes_per_sec = bytes_per_sec;
    ipt_table[ipt_count].last_check_ms = epoch_ms_now_local();
    ipt_table[ipt_count].tokens = bytes_per_sec;
    ipt_table[ipt_count].expire_ms = expire;
    ipt_table[ipt_count].blocked_bytes = 0;
    ipt_table[ipt_count].blocked_pkts = 0;
    ipt_count++;
    if (runlog_f) {
        struct in_addr a; a.s_addr = htonl(ip);
        char buf[64]; inet_ntop(AF_INET, &a, buf, sizeof(buf));
        fprintf(runlog_f, "{\"evt\":\"block_action\",\"time_ms\":%lld,\"action\":\"IPT_ADD_RATELIMIT\",\"target\":\"%s\",\"rate_bps\":%.1f,\"ttl_ms\":%ld}\n",
                epoch_ms_now_local(), buf, bytes_per_sec, ttl_ms);
        fflush(runlog_f);
    }
}

void ipt_remove(uint32_t ip) {
    int idx = ipt_find_idx(ip);
    if (idx >= 0) {
        struct in_addr a; a.s_addr = htonl(ip);
        char buf[64]; inet_ntop(AF_INET, &a, buf, sizeof(buf));
        if (runlog_f) fprintf(runlog_f, "{\"evt\":\"block_action\",\"time_ms\":%lld,\"action\":\"IPT_REMOVE\",\"target\":\"%s\"}\n",
                              epoch_ms_now_local(), buf);
        ipt_table[idx] = ipt_table[ipt_count-1];
        ipt_count--;
    }
}

int ipt_check_block(uint32_t ip, long long now_ms, size_t pkt_bytes, const char *orig_label) {
    for (int i = 0; i < ipt_count; ++i) {
        if (ipt_table[i].expire_ms && ipt_table[i].expire_ms <= now_ms) {
            ipt_table[i] = ipt_table[ipt_count-1];
            ipt_count--; i--;
        }
    }
    int idx = ipt_find_idx(ip);
    if (idx < 0) return 0;
    ipt_rule_t *r = &ipt_table[idx];
    if (r->type == RULE_DROP) {
        r->blocked_bytes += pkt_bytes;
        r->blocked_pkts += 1;
        if (runlog_f) {
            struct in_addr a; a.s_addr = htonl(ip);
            char buf[64]; inet_ntop(AF_INET, &a, buf, sizeof(buf));
            fprintf(runlog_f, "{\"evt\":\"packet_blocked\",\"time_ms\":%lld,\"action\":\"IPT_DROP\",\"target\":\"%s\",\"orig_label\":\"%s\",\"bytes\":%zu}\n",
                    now_ms, buf, orig_label?orig_label:"UNK", pkt_bytes);
            fflush(runlog_f);
        }
        return 1;
    } else if (r->type == RULE_RATE_LIMIT) {
        double elapsed_s = (now_ms - r->last_check_ms) / 1000.0;
        if (elapsed_s < 0) elapsed_s = 0;
        r->tokens += elapsed_s * r->rate_bytes_per_sec;
        if (r->tokens > r->rate_bytes_per_sec) r->tokens = r->rate_bytes_per_sec * 2;
        r->last_check_ms = now_ms;
        if (r->tokens >= (double)pkt_bytes) {
            r->tokens -= (double)pkt_bytes;
            return 0;
        } else {
            r->blocked_bytes += pkt_bytes;
            r->blocked_pkts += 1;
            if (runlog_f) {
                struct in_addr a; a.s_addr = htonl(ip);
                char buf[64]; inet_ntop(AF_INET, &a, buf, sizeof(buf));
                fprintf(runlog_f, "{\"evt\":\"packet_blocked\",\"time_ms\":%lld,\"action\":\"IPT_RATELIMIT\",\"target\":\"%s\",\"orig_label\":\"%s\",\"bytes\":%zu}\n",
                        now_ms, buf, orig_label?orig_label:"UNK", pkt_bytes);
                fflush(runlog_f);
            }
            return 1;
        }
    }
    return 0;
}

unsigned long long ipt_get_blocked_bytes(uint32_t ip) {
    int idx = ipt_find_idx(ip);
    if (idx < 0) return 0;
    return ipt_table[idx].blocked_bytes;
}

unsigned long long ipt_get_blocked_pkts(uint32_t ip) {
    int idx = ipt_find_idx(ip);
    if (idx < 0) return 0;
    return ipt_table[idx].blocked_pkts;
}
