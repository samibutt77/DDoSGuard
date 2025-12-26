// blocking_sim.h
#pragma once
#include <stdint.h>
#include <time.h>

typedef struct {
    uint32_t ip;      // IPv4 in host byte order
    uint32_t mask;    // number of bits (CIDR) e.g., 32 or 24
    long long expire_ms; // 0 = permanent, else epoch ms TTL
} rtbh_entry_t;

typedef enum { RULE_DROP, RULE_RATE_LIMIT } ipt_rule_type_t;

typedef struct {
    uint32_t ip;         // exact IP (host order) for iptables rule
    ipt_rule_type_t type;
    double rate_bytes_per_sec; // for rate limit
    long long last_check_ms; // for token bucket refill
    double tokens;           // token-bucket tokens in bytes
    long long expire_ms;     // 0 for permanent
    // stats
    unsigned long long blocked_bytes;
    unsigned long long blocked_pkts;
} ipt_rule_t;

// Initialize modules
void blocking_init(const char *runlog_path);
void blocking_shutdown(void);

// RTBH API
void rtbh_add_cidr(const char *cidr, long ttl_ms); // e.g. "1.2.3.4/32" ttl_ms=0 => permanent
void rtbh_remove_cidr(const char *cidr);
int rtbh_is_blocked(uint32_t ip); // returns 1 if blocked, 0 otherwise

// iptables simulation API
void ipt_add_drop(uint32_t ip, long ttl_ms);
void ipt_add_rate_limit(uint32_t ip, double bytes_per_sec, long ttl_ms);
void ipt_remove(uint32_t ip);
int ipt_check_block(uint32_t ip, long long now_ms, size_t pkt_bytes, const char *orig_label); 
// returns 1 => packet should be blocked, 0 => allowed
// It also updates stats inside the rule

// Stats export
unsigned long long ipt_get_blocked_bytes(uint32_t ip);
unsigned long long ipt_get_blocked_pkts(uint32_t ip);

// Utility conversion
uint32_t parse_ipv4(const char *s); // returns 0 on error, but 0.0.0.0 valid; prefer checking string presence
