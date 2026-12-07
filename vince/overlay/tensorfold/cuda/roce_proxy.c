// Adapted from b12x (https://github.com/local-inference-lab/b12x), b12x/comm/roce/_roce_proxy.c
// Vince GLM5.3 Flash v3.0 (ABI 7):
//   - 3-slot flow control (ROCE_SLOTS=3): post_op(s) only needs relays of s-2 drained (zero stall on critical path)
//   - Relay-first stripe posting on 4-rank ring (relayed stripes leave first on distinct NIC domains)
//   - Batched direct-write CQ signaling (1 CQE per 16 direct posts; every relay write signaled for relay_done[])
//   - 256-byte inline RDMA writes for small payloads
//   - Dedicated fast CPU core pinning (TF_ROCE_PROXY_CPU, default 19) + PR_SET_TIMERSLACK=1 (sparknet 0.6.0 / pico)
//   - ARM64 dmb oshld after NIC flag observation before reading length / forwarding

#define _GNU_SOURCE
#include <errno.h>
#include <infiniband/verbs.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <time.h>
#include <unistd.h>

#define ROCE_MAX_PEERS 16
#define ROCE_MAX_HCAS 4
#define ROCE_SLOTS 3
#define ROCE_FLAG_STRIDE 128
#define ROCE_PORT 1
#define ROCE_SEND_DEPTH 1024
#define ROCE_ABI_VERSION 7
#define ROCE_LEN_OFFSET 64
#define ROCE_FWD_BIT ((uint64_t)1 << 63)
#define ROCE_MAX_RELAY ROCE_MAX_HCAS
#define ROCE_SIG_BATCH 16
#define ROCE_IDLE_SPINS 20000000

typedef struct {
    uint64_t region_addr;
    uint32_t rkey[ROCE_MAX_HCAS];
    uint16_t lid[ROCE_MAX_HCAS];
    uint8_t gid[ROCE_MAX_HCAS][16];
    uint32_t mtu[ROCE_MAX_HCAS];
    uint32_t qp_num[ROCE_MAX_HCAS][ROCE_MAX_PEERS];
} roce_blob_t;

typedef struct {
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_mr *mr;
    struct ibv_cq *cq;
    struct ibv_qp *qp[ROCE_MAX_PEERS];
    uint32_t outstanding[ROCE_MAX_PEERS];
    uint32_t unsignaled[ROCE_MAX_PEERS];
    uint32_t max_inline;
    uint64_t writes_completed;
    uint64_t bytes_posted;
    union ibv_gid gid;
    uint16_t lid;
    enum ibv_mtu mtu;
} roce_hca_t;

typedef struct {
    int world;
    int rank;
    int n_hca;
    int gid_index[ROCE_MAX_HCAS];
    int traffic_class;
    int n_stripe[ROCE_MAX_PEERS];
    int stripe_hca[ROCE_MAX_PEERS][ROCE_MAX_HCAS];
    int stripe_remote[ROCE_MAX_PEERS][ROCE_MAX_HCAS];
    int n_flag;
    int ring;
    int relayed[ROCE_MAX_PEERS];
    int n_relay;
    int relay_src[ROCE_MAX_RELAY], relay_stripe[ROCE_MAX_RELAY], relay_dst[ROCE_MAX_RELAY];
    uint32_t relay_last[ROCE_MAX_RELAY];
    uint32_t relay_done[ROCE_MAX_RELAY];
    uint64_t fwd_posted;
    uint8_t *region;
    uint64_t region_bytes;
    uint64_t slot_bytes;
    uint64_t recv_off;
    uint64_t flag_off;
    uint64_t send_off;
    uint64_t ctrl_off;
    roce_hca_t hca[ROCE_MAX_HCAS];
    uint64_t peer_addr[ROCE_MAX_PEERS];
    uint32_t peer_rkey[ROCE_MAX_HCAS][ROCE_MAX_PEERS];
    pthread_t thread;
    int started;
    atomic_int running;
    atomic_int failed;
    uint32_t last_seq;
    uint64_t ops_posted;
    uint64_t writes_completed;
    char err[512];
} roce_ctx_t;

static void set_err(roce_ctx_t *c, const char *what, int e) {
    snprintf(c->err, sizeof(c->err), "%s: %s (%d)", what, strerror(e), e);
}

int roce_abi_version(void) { return ROCE_ABI_VERSION; }

int roce_layout(int world, uint64_t slot_bytes, uint64_t out[7]) {
    if (world < 2 || world > ROCE_MAX_PEERS || slot_bytes == 0 || (slot_bytes & 4095u) != 0) {
        return -1;
    }
    uint64_t recv_bytes = 0, flag_bytes = 0, send_bytes = 0, send_off = 0, ctrl_off = 0, total = 0;
    if (__builtin_mul_overflow((uint64_t)world * ROCE_SLOTS, slot_bytes, &recv_bytes) ||
        __builtin_mul_overflow((uint64_t)world * ROCE_SLOTS * ROCE_MAX_HCAS, (uint64_t)ROCE_FLAG_STRIDE, &flag_bytes) ||
        __builtin_mul_overflow((uint64_t)ROCE_SLOTS, slot_bytes, &send_bytes) ||
        __builtin_add_overflow(recv_bytes, flag_bytes, &send_off) ||
        __builtin_add_overflow(send_off, send_bytes, &ctrl_off) ||
        __builtin_add_overflow(ctrl_off, (uint64_t)ROCE_FLAG_STRIDE, &total)) {
        return -1;
    }
    out[0] = 0;
    out[1] = recv_bytes;
    out[2] = send_off;
    out[3] = ctrl_off;
    out[4] = total;
    out[5] = ROCE_FLAG_STRIDE;
    out[6] = ROCE_SLOTS;
    return 0;
}

uint64_t roce_blob_bytes(void) { return sizeof(roce_blob_t); }

static int open_hca(roce_ctx_t *c, int h, const char *name) {
    int num = 0;
    struct ibv_device **list = ibv_get_device_list(&num);
    if (list == NULL) { set_err(c, "ibv_get_device_list", errno); return -1; }
    struct ibv_device *dev = NULL;
    for (int i = 0; i < num; i++) {
        if (strcmp(ibv_get_device_name(list[i]), name) == 0) { dev = list[i]; break; }
    }
    if (dev == NULL) {
        ibv_free_device_list(list);
        snprintf(c->err, sizeof(c->err), "RDMA device %s not found", name);
        return -1;
    }
    roce_hca_t *hca = &c->hca[h];
    hca->ctx = ibv_open_device(dev);
    ibv_free_device_list(list);
    if (hca->ctx == NULL) { set_err(c, "ibv_open_device", errno); return -1; }
    struct ibv_port_attr port;
    if (ibv_query_port(hca->ctx, ROCE_PORT, &port) != 0) { set_err(c, "ibv_query_port", errno); return -1; }
    if (port.state != IBV_PORT_ACTIVE) {
        snprintf(c->err, sizeof(c->err), "RDMA device %s port %d is not active", name, ROCE_PORT);
        return -1;
    }
    hca->lid = port.lid;
    hca->mtu = port.active_mtu;
    if (ibv_query_gid(hca->ctx, ROCE_PORT, c->gid_index[h], &hca->gid) != 0) { set_err(c, "ibv_query_gid", errno); return -1; }
    hca->pd = ibv_alloc_pd(hca->ctx);
    if (hca->pd == NULL) { set_err(c, "ibv_alloc_pd", errno); return -1; }
    hca->mr = ibv_reg_mr(hca->pd, c->region, c->region_bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (hca->mr == NULL) { set_err(c, "ibv_reg_mr(pinned region)", errno); return -1; }
    hca->cq = ibv_create_cq(hca->ctx, ROCE_SEND_DEPTH * ROCE_MAX_PEERS, NULL, NULL, 0);
    if (hca->cq == NULL) { set_err(c, "ibv_create_cq", errno); return -1; }
    hca->max_inline = 256;
    for (int p = 0; p < c->world; p++) {
        if (p == c->rank) continue;
        struct ibv_qp_init_attr attr;
        memset(&attr, 0, sizeof(attr));
        attr.send_cq = hca->cq;
        attr.recv_cq = hca->cq;
        attr.qp_type = IBV_QPT_RC;
        attr.sq_sig_all = 0;
        attr.cap.max_send_wr = ROCE_SEND_DEPTH;
        attr.cap.max_recv_wr = 1;
        attr.cap.max_send_sge = 1;
        attr.cap.max_recv_sge = 1;
        attr.cap.max_inline_data = 256;
        hca->qp[p] = ibv_create_qp(hca->pd, &attr);
        if (hca->qp[p] == NULL) {
            attr.cap.max_inline_data = 64;
            hca->qp[p] = ibv_create_qp(hca->pd, &attr);
            if (hca->qp[p] == NULL) { set_err(c, "ibv_create_qp", errno); return -1; }
        }
        if (attr.cap.max_inline_data < hca->max_inline) hca->max_inline = attr.cap.max_inline_data;
        struct ibv_qp_attr init;
        memset(&init, 0, sizeof(init));
        init.qp_state = IBV_QPS_INIT;
        init.pkey_index = 0;
        init.port_num = ROCE_PORT;
        init.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
        int rc = ibv_modify_qp(hca->qp[p], &init, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        if (rc != 0) { set_err(c, "ibv_modify_qp(INIT)", rc); return -1; }
    }
    return 0;
}

roce_ctx_t *roce_create(int world, int rank, const char *const *hca_names, int n_hca,
                        const int *gid_index, int traffic_class, void *region, uint64_t region_bytes,
                        uint64_t slot_bytes, char *err, uint64_t err_len) {
    uint64_t layout[7];
    if (roce_layout(world, slot_bytes, layout) != 0 || layout[4] > region_bytes ||
        rank < 0 || rank >= world || n_hca < 1 || n_hca > ROCE_MAX_HCAS || region == NULL) {
        if (err && err_len) snprintf(err, err_len, "invalid RoCE configuration");
        return NULL;
    }
    roce_ctx_t *c = calloc(1, sizeof(*c));
    if (c == NULL) {
        if (err && err_len) snprintf(err, err_len, "out of memory");
        return NULL;
    }
    c->world = world; c->rank = rank; c->n_hca = n_hca; c->traffic_class = traffic_class;
    c->region = (uint8_t *)region; c->region_bytes = region_bytes; c->slot_bytes = slot_bytes;
    c->recv_off = layout[0]; c->flag_off = layout[1]; c->send_off = layout[2]; c->ctrl_off = layout[3];
    c->n_flag = n_hca;
    for (int h = 0; h < n_hca; h++) c->gid_index[h] = gid_index[h];
    for (int p = 0; p < world; p++) {
        c->n_stripe[p] = n_hca;
        for (int h = 0; h < n_hca; h++) { c->stripe_hca[p][h] = h; c->stripe_remote[p][h] = h; }
    }
    for (int h = 0; h < n_hca; h++) {
        if (open_hca(c, h, hca_names[h]) != 0) {
            if (err && err_len) snprintf(err, err_len, "%s", c->err);
            goto fail;
        }
    }
    return c;
fail:
    for (int h = 0; h < n_hca; h++) {
        for (int p = 0; p < world; p++) if (c->hca[h].qp[p]) ibv_destroy_qp(c->hca[h].qp[p]);
        if (c->hca[h].cq) ibv_destroy_cq(c->hca[h].cq);
        if (c->hca[h].mr) ibv_dereg_mr(c->hca[h].mr);
        if (c->hca[h].pd) ibv_dealloc_pd(c->hca[h].pd);
        if (c->hca[h].ctx) ibv_close_device(c->hca[h].ctx);
    }
    free(c);
    return NULL;
}

int roce_set_routes(roce_ctx_t *c, int peer, int n_stripe, const int *local_hca, const int *remote_hca, int n_flag) {
    if (c == NULL || c->started || peer < 0 || peer >= c->world || peer == c->rank ||
        n_stripe < 1 || n_stripe > ROCE_MAX_HCAS || n_flag < 1 || n_flag > ROCE_MAX_HCAS) {
        if (c) snprintf(c->err, sizeof(c->err), "invalid RoCE route");
        return -1;
    }
    for (int s = 0; s < n_stripe; s++) {
        if (local_hca[s] < 0 || local_hca[s] >= c->n_hca || remote_hca[s] < 0 || remote_hca[s] >= ROCE_MAX_HCAS) {
            snprintf(c->err, sizeof(c->err), "RoCE route HCA out of range");
            return -1;
        }
        c->stripe_hca[peer][s] = local_hca[s];
        c->stripe_remote[peer][s] = remote_hca[s];
    }
    c->n_stripe[peer] = n_stripe;
    c->n_flag = n_flag;
    return 0;
}

int roce_set_ring(roce_ctx_t *c) {
    if (c == NULL || c->started || c->world != 4 || c->n_flag < 1 || c->n_flag > ROCE_MAX_RELAY) {
        if (c) snprintf(c->err, sizeof(c->err), "RoCE ring needs four ranks");
        return -1;
    }
    const int prev = (c->rank + 3) % 4, next = (c->rank + 1) % 4, across = (c->rank + 2) % 4;
    c->ring = 1;
    c->relayed[across] = 1;
    c->n_relay = c->n_flag;
    for (int s = 0; s < c->n_flag; s++) {
        c->relay_stripe[s] = s;
        c->relay_src[s] = (s % 2 == 0) ? prev : next;
        c->relay_dst[s] = (s % 2 == 0) ? next : prev;
    }
    return 0;
}

int roce_local_blob(roce_ctx_t *c, void *out, uint64_t out_len) {
    if (out_len < sizeof(roce_blob_t)) return -1;
    roce_blob_t blob;
    memset(&blob, 0, sizeof(blob));
    blob.region_addr = (uint64_t)(uintptr_t)c->region;
    for (int h = 0; h < c->n_hca; h++) {
        blob.rkey[h] = c->hca[h].mr->rkey;
        blob.lid[h] = c->hca[h].lid;
        blob.mtu[h] = (uint32_t)c->hca[h].mtu;
        memcpy(blob.gid[h], c->hca[h].gid.raw, 16);
        for (int p = 0; p < c->world; p++) blob.qp_num[h][p] = (p == c->rank) ? 0 : c->hca[h].qp[p]->qp_num;
    }
    memcpy(out, &blob, sizeof(blob));
    return 0;
}

static uint8_t roce_ib_timeout(void) {
    const char *v = getenv("TF_ROCE_IB_TIMEOUT");
    int t = (v && *v) ? atoi(v) : 20;
    return (uint8_t)((t >= 1 && t <= 31) ? t : 20);
}

static int connect_qp(roce_ctx_t *c, int h, int p, const roce_blob_t *peer, int rh) {
    roce_hca_t *hca = &c->hca[h];
    struct ibv_qp_attr rtr;
    memset(&rtr, 0, sizeof(rtr));
    rtr.qp_state = IBV_QPS_RTR;
    rtr.path_mtu = (enum ibv_mtu)(peer->mtu[rh] < (uint32_t)hca->mtu ? peer->mtu[rh] : (uint32_t)hca->mtu);
    rtr.dest_qp_num = peer->qp_num[rh][c->rank];
    rtr.rq_psn = 0;
    rtr.max_dest_rd_atomic = 1;
    rtr.min_rnr_timer = 12;
    rtr.ah_attr.is_global = 1;
    rtr.ah_attr.dlid = peer->lid[rh];
    rtr.ah_attr.port_num = ROCE_PORT;
    memcpy(rtr.ah_attr.grh.dgid.raw, peer->gid[rh], 16);
    rtr.ah_attr.grh.sgid_index = (uint8_t)c->gid_index[h];
    rtr.ah_attr.grh.hop_limit = 64;
    rtr.ah_attr.grh.traffic_class = (uint8_t)c->traffic_class;
    int rc = ibv_modify_qp(hca->qp[p], &rtr,
                           IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                               IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
    if (rc != 0) { set_err(c, "ibv_modify_qp(RTR)", rc); return -1; }
    struct ibv_qp_attr rts;
    memset(&rts, 0, sizeof(rts));
    rts.qp_state = IBV_QPS_RTS;
    rts.timeout = roce_ib_timeout();
    rts.retry_cnt = 7;
    rts.rnr_retry = 7;
    rts.sq_psn = 0;
    rts.max_rd_atomic = 1;
    rc = ibv_modify_qp(hca->qp[p], &rts,
                       IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                           IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
    if (rc != 0) { set_err(c, "ibv_modify_qp(RTS)", rc); return -1; }
    return 0;
}

int roce_connect(roce_ctx_t *c, const void *blobs, uint64_t blobs_len) {
    if (blobs_len < sizeof(roce_blob_t) * (uint64_t)c->world) {
        snprintf(c->err, sizeof(c->err), "peer blob buffer too small");
        return -1;
    }
    const roce_blob_t *all = (const roce_blob_t *)blobs;
    for (int p = 0; p < c->world; p++) {
        if (p == c->rank) continue;
        c->peer_addr[p] = all[p].region_addr;
        if (c->relayed[p]) continue;
        if (c->n_stripe[p] != c->n_flag) {
            snprintf(c->err, sizeof(c->err), "rank %d has %d stripes, every peer needs %d", p, c->n_stripe[p], c->n_flag);
            return -1;
        }
        for (int s = 0; s < c->n_stripe[p]; s++) {
            const int h = c->stripe_hca[p][s], rh = c->stripe_remote[p][s];
            c->peer_rkey[s][p] = all[p].rkey[rh];
            if (connect_qp(c, h, p, &all[p], rh) != 0) return -1;
        }
    }
    return 0;
}

// wr_id encoding:
//   direct: ((uint64_t)batch_wrs << 8) | (uint64_t)peer
//   relay:  ROCE_FWD_BIT | ((uint64_t)entry << 56) | ((uint64_t)peer << 48) | ((uint64_t)batch_wrs << 32) | (uint64_t)seq
static int drain_cq(roce_ctx_t *c, int h) {
    struct ibv_wc wc[32];
    int n = ibv_poll_cq(c->hca[h].cq, 32, wc);
    if (n < 0) { set_err(c, "ibv_poll_cq", errno); return -1; }
    for (int i = 0; i < n; i++) {
        if (wc[i].status != IBV_WC_SUCCESS) {
            unsigned peer = (wc[i].wr_id & ROCE_FWD_BIT) ? (unsigned)((wc[i].wr_id >> 48) & 0xffu)
                                                          : (unsigned)(wc[i].wr_id & 0xffu);
            snprintf(c->err, sizeof(c->err), "RDMA write to rank %u failed: %s (vendor_err 0x%x, seq %u)",
                     peer, ibv_wc_status_str(wc[i].status), wc[i].vendor_err, c->last_seq);
            return -1;
        }
        if (wc[i].wr_id & ROCE_FWD_BIT) {
            int e = (int)((wc[i].wr_id >> 56) & 0x7fu);
            int p = (int)((wc[i].wr_id >> 48) & 0xffu);
            uint32_t cnt = (uint32_t)((wc[i].wr_id >> 32) & 0xffffu);
            uint32_t seq = (uint32_t)(wc[i].wr_id & 0xffffffffu);
            c->hca[h].outstanding[p] -= cnt;
            if ((int32_t)(seq - c->relay_done[e]) > 0) c->relay_done[e] = seq;
            c->hca[h].writes_completed += cnt;
            c->writes_completed += cnt;
        } else {
            int p = (int)(wc[i].wr_id & 0xffu);
            uint32_t cnt = (uint32_t)((wc[i].wr_id >> 8) & 0xffffu);
            c->hca[h].outstanding[p] -= cnt;
            c->hca[h].writes_completed += cnt;
            c->writes_completed += cnt;
        }
    }
    return 0;
}

static void stripe_range(uint32_t nbytes, int n_stripe, int s, uint64_t *offset, uint32_t *bytes) {
    const uint32_t total = nbytes / 16, base = total / (uint32_t)n_stripe, extra = total % (uint32_t)n_stripe;
    uint32_t start = 0;
    for (int i = 0; i < s; i++) start += base + ((uint32_t)i < extra ? 1u : 0u);
    *offset = (uint64_t)start * 16;
    *bytes = (base + ((uint32_t)s < extra ? 1u : 0u)) * 16;
}

static int post_stripe(roce_ctx_t *c, int p, int s, uint8_t *send, uint32_t seq, uint32_t nbytes) {
    const int h = c->stripe_hca[p][s];
    roce_hca_t *hca = &c->hca[h];
    while (hca->outstanding[p] >= ROCE_SEND_DEPTH / 4) {
        if (drain_cq(c, h) != 0) return -1;
        if (!atomic_load_explicit(&c->running, memory_order_relaxed)) {
            snprintf(c->err, sizeof(c->err), "RoCE proxy stopped with %u writes outstanding to rank %d",
                     hca->outstanding[p], p);
            return -1;
        }
    }
    uint64_t byte_offset = 0;
    uint32_t stripe_bytes = 0;
    stripe_range(nbytes, c->n_stripe[p], s, &byte_offset, &stripe_bytes);
    uint32_t slot = seq % ROCE_SLOTS;
    uint32_t seq_copy = seq;
    uint32_t len_copy = nbytes;
    uint64_t remote = c->peer_addr[p];

    int n_wrs = 1 + (c->ring ? 1 : 0) + (stripe_bytes != 0 ? 1 : 0);
    hca->unsignaled[p] += (uint32_t)n_wrs;
    int sig = (hca->unsignaled[p] >= ROCE_SIG_BATCH * 3) ? 1 : 0;
    uint64_t wid = 0;
    if (sig) {
        wid = ((uint64_t)hca->unsignaled[p] << 8) | (uint64_t)p;
        hca->unsignaled[p] = 0;
    }

    struct ibv_sge flag_sge = {.addr = (uint64_t)(uintptr_t)&seq_copy, .length = 4, .lkey = 0};
    struct ibv_send_wr flag_wr;
    memset(&flag_wr, 0, sizeof(flag_wr));
    flag_wr.wr_id = wid;
    flag_wr.sg_list = &flag_sge;
    flag_wr.num_sge = 1;
    flag_wr.opcode = IBV_WR_RDMA_WRITE;
    flag_wr.send_flags = IBV_SEND_INLINE | (sig ? IBV_SEND_SIGNALED : 0);
    flag_wr.wr.rdma.remote_addr = remote + c->flag_off +
        (((uint64_t)c->rank * ROCE_SLOTS + slot) * (uint64_t)c->n_flag + (uint64_t)s) * ROCE_FLAG_STRIDE;
    flag_wr.wr.rdma.rkey = c->peer_rkey[s][p];

    struct ibv_send_wr len_wr, data_wr;
    struct ibv_sge len_sge, data_sge;
    struct ibv_send_wr *first_wr = &flag_wr;
    if (c->ring) {
        len_sge = (struct ibv_sge){.addr = (uint64_t)(uintptr_t)&len_copy, .length = 4, .lkey = 0};
        memset(&len_wr, 0, sizeof(len_wr));
        len_wr.next = &flag_wr;
        len_wr.sg_list = &len_sge;
        len_wr.num_sge = 1;
        len_wr.opcode = IBV_WR_RDMA_WRITE;
        len_wr.send_flags = IBV_SEND_INLINE;
        len_wr.wr.rdma.remote_addr = flag_wr.wr.rdma.remote_addr + ROCE_LEN_OFFSET;
        len_wr.wr.rdma.rkey = c->peer_rkey[s][p];
        first_wr = &len_wr;
    }
    if (stripe_bytes != 0) {
        data_sge = (struct ibv_sge){.addr = (uint64_t)(uintptr_t)(send + byte_offset),
                                    .length = stripe_bytes, .lkey = hca->mr->lkey};
        memset(&data_wr, 0, sizeof(data_wr));
        data_wr.next = first_wr;
        data_wr.sg_list = &data_sge;
        data_wr.num_sge = 1;
        data_wr.opcode = IBV_WR_RDMA_WRITE;
        data_wr.send_flags = (stripe_bytes <= hca->max_inline) ? IBV_SEND_INLINE : 0;
        data_wr.wr.rdma.remote_addr = remote + c->recv_off +
            ((uint64_t)c->rank * ROCE_SLOTS + slot) * c->slot_bytes + byte_offset;
        data_wr.wr.rdma.rkey = c->peer_rkey[s][p];
        first_wr = &data_wr;
    }
    struct ibv_send_wr *bad = NULL;
    int rc = ibv_post_send(hca->qp[p], first_wr, &bad);
    if (rc != 0) { set_err(c, "ibv_post_send", rc); return -1; }
    hca->outstanding[p] += (uint32_t)n_wrs;
    hca->bytes_posted += stripe_bytes;
    return 0;
}

static int post_op(roce_ctx_t *c, uint32_t seq, uint32_t nbytes) {
    if (nbytes == 0 || nbytes % 16 != 0) {
        snprintf(c->err, sizeof(c->err), "RoCE payload size must be a positive multiple of 16 bytes, got %u", nbytes);
        return -1;
    }
    uint32_t slot = seq % ROCE_SLOTS;
    uint8_t *send = c->region + c->send_off + (size_t)slot * c->slot_bytes;
    if (c->ring) {
        const int next = (c->rank + 1) % 4, prev = (c->rank + 3) % 4;
        // Phase 1: relayed stripes FIRST (even stripes -> next, odd stripes -> prev) so both neighbors
        // start forwarding to across immediately on separate NIC domains while direct-only stripes travel.
        for (int s = 0; s < c->n_flag; s++) {
            int p = (s % 2 == 0) ? next : prev;
            if (post_stripe(c, p, s, send, seq, nbytes) != 0) return -1;
        }
        // Phase 2: direct-only stripes (odd -> next, even -> prev)
        for (int s = 0; s < c->n_flag; s++) {
            int p = (s % 2 == 0) ? prev : next;
            if (post_stripe(c, p, s, send, seq, nbytes) != 0) return -1;
        }
    } else {
        for (int p = 0; p < c->world; p++) {
            if (p == c->rank || c->relayed[p]) continue;
            for (int s = 0; s < c->n_stripe[p]; s++) {
                if (post_stripe(c, p, s, send, seq, nbytes) != 0) return -1;
            }
        }
    }
    c->ops_posted += 1;
    return 0;
}

static int forward(roce_ctx_t *c, int e, uint32_t seq) {
    const int src = c->relay_src[e], s = c->relay_stripe[e], dst = c->relay_dst[e];
    const uint32_t slot = seq % ROCE_SLOTS;
    const uint64_t flag_index = (((uint64_t)src * ROCE_SLOTS + slot) * (uint64_t)c->n_flag + (uint64_t)s);
    const volatile uint32_t *len_word =
        (const volatile uint32_t *)(c->region + c->flag_off + flag_index * ROCE_FLAG_STRIDE + ROCE_LEN_OFFSET);
    const uint32_t nbytes = *len_word;
    if (nbytes == 0 || nbytes % 16 != 0 || nbytes > c->slot_bytes) {
        snprintf(c->err, sizeof(c->err), "RoCE relay: rank %d seq %u bad length %u", src, seq, nbytes);
        return -1;
    }
    uint64_t offset = 0;
    uint32_t bytes = 0;
    stripe_range(nbytes, c->n_flag, s, &offset, &bytes);
    const int h = c->stripe_hca[dst][s];
    roce_hca_t *hca = &c->hca[h];
    while (hca->outstanding[dst] >= ROCE_SEND_DEPTH / 4) {
        if (drain_cq(c, h) != 0) return -1;
        if (!atomic_load_explicit(&c->running, memory_order_relaxed)) {
            snprintf(c->err, sizeof(c->err), "RoCE proxy stopped while relaying to rank %d", dst);
            return -1;
        }
    }
    uint32_t seq_copy = seq;
    const uint64_t remote = c->peer_addr[dst];
    int n_wrs = 1 + (bytes != 0 ? 1 : 0);
    uint32_t batch = hca->unsignaled[dst] + (uint32_t)n_wrs;
    hca->unsignaled[dst] = 0;
    uint64_t wid = ROCE_FWD_BIT | ((uint64_t)e << 56) | ((uint64_t)dst << 48) | ((uint64_t)batch << 32) | (uint64_t)seq;

    struct ibv_sge flag_sge = {.addr = (uint64_t)(uintptr_t)&seq_copy, .length = 4, .lkey = 0};
    struct ibv_send_wr flag_wr;
    memset(&flag_wr, 0, sizeof(flag_wr));
    flag_wr.wr_id = wid;
    flag_wr.sg_list = &flag_sge;
    flag_wr.num_sge = 1;
    flag_wr.opcode = IBV_WR_RDMA_WRITE;
    flag_wr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
    flag_wr.wr.rdma.remote_addr = remote + c->flag_off + flag_index * ROCE_FLAG_STRIDE;
    flag_wr.wr.rdma.rkey = c->peer_rkey[s][dst];

    struct ibv_send_wr data_wr, *first_wr = &flag_wr;
    struct ibv_sge data_sge;
    if (bytes != 0) {
        const uint64_t at = c->recv_off + ((uint64_t)src * ROCE_SLOTS + slot) * c->slot_bytes + offset;
        data_sge = (struct ibv_sge){.addr = (uint64_t)(uintptr_t)(c->region + at),
                                    .length = bytes, .lkey = hca->mr->lkey};
        memset(&data_wr, 0, sizeof(data_wr));
        data_wr.next = &flag_wr;
        data_wr.sg_list = &data_sge;
        data_wr.num_sge = 1;
        data_wr.opcode = IBV_WR_RDMA_WRITE;
        data_wr.send_flags = (bytes <= hca->max_inline) ? IBV_SEND_INLINE : 0;
        data_wr.wr.rdma.remote_addr = remote + at;
        data_wr.wr.rdma.rkey = c->peer_rkey[s][dst];
        first_wr = &data_wr;
    }
    struct ibv_send_wr *bad = NULL;
    int rc = ibv_post_send(hca->qp[dst], first_wr, &bad);
    if (rc != 0) { set_err(c, "ibv_post_send(relay)", rc); return -1; }
    hca->outstanding[dst] += (uint32_t)n_wrs;
    hca->bytes_posted += bytes;
    c->fwd_posted += 1;
    return 0;
}

static int relay(roce_ctx_t *c, uint32_t until) {
    int done = 0;
    for (int e = 0; e < c->n_relay; e++) {
        for (;;) {
            const uint32_t seq = c->relay_last[e] + 1;
            if (until != 0 && (int32_t)(seq - until) > 0) break;
            const uint64_t flag_index = (((uint64_t)c->relay_src[e] * ROCE_SLOTS + (seq % ROCE_SLOTS)) *
                                         (uint64_t)c->n_flag + (uint64_t)c->relay_stripe[e]);
            volatile uint32_t *flag = (volatile uint32_t *)(c->region + c->flag_off + flag_index * ROCE_FLAG_STRIDE);
            if (__atomic_load_n(flag, __ATOMIC_ACQUIRE) != seq) {
                if (until == 0) break;
                if (!atomic_load_explicit(&c->running, memory_order_relaxed)) {
                    snprintf(c->err, sizeof(c->err), "RoCE proxy stopped waiting to relay rank %d seq %u",
                             c->relay_src[e], seq);
                    return -1;
                }
                continue;
            }
#if defined(__aarch64__)
            __asm__ volatile("dmb oshld" ::: "memory");
#else
            __sync_synchronize();
#endif
            if (forward(c, e, seq) != 0) return -1;
            c->relay_last[e] = seq;
            done++;
        }
    }
    return done;
}

// 3-slot flow control: before posting seq s, ensure relays up to target = s - 2 have completed on the NIC
// so slot (s + 1) % 3 = (s - 2) % 3 is free before any neighbor can finish s and overwrite it with s + 1.
static int relays_drained_until(roce_ctx_t *c, uint32_t target) {
    for (;;) {
        int all_done = 1;
        for (int e = 0; e < c->n_relay; e++) {
            if ((int32_t)(c->relay_done[e] - target) < 0) { all_done = 0; break; }
        }
        if (all_done) return 0;
        for (int h = 0; h < c->n_hca; h++) {
            if (drain_cq(c, h) != 0) return -1;
        }
        if (!atomic_load_explicit(&c->running, memory_order_relaxed)) {
            snprintf(c->err, sizeof(c->err), "RoCE proxy stopped waiting for relay drain up to %u", target);
            return -1;
        }
    }
}

static void pin_proxy_thread(void) {
    prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
    const char *env = getenv("TF_ROCE_PROXY_CPU");
    int cpu = (env && *env) ? atoi(env) : 19;
    if (cpu < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static void *proxy_main(void *arg) {
    roce_ctx_t *c = (roce_ctx_t *)arg;
    pin_proxy_thread();
    volatile uint32_t *ctrl = (volatile uint32_t *)(c->region + c->ctrl_off);
    uint64_t idle = 0;
    const struct timespec nap = {0, 20000};
    while (atomic_load_explicit(&c->running, memory_order_relaxed)) {
        if (c->ring) {
            int n = relay(c, 0);
            if (n < 0) { atomic_store(&c->failed, 1); return NULL; }
            if (n > 0) idle = 0;
        }
        uint32_t seq = __atomic_load_n(&ctrl[0], __ATOMIC_ACQUIRE);
        if (seq == c->last_seq) {
            idle++;
            if ((idle & 63u) == 0u) {
                for (int h = 0; h < c->n_hca; h++) {
                    if (drain_cq(c, h) != 0) { atomic_store(&c->failed, 1); return NULL; }
                }
            }
            if (idle >= ROCE_IDLE_SPINS) nanosleep(&nap, NULL);
            continue;
        }
        idle = 0;
        uint32_t pending = seq - c->last_seq;
        if (pending > ROCE_SLOTS) {
            snprintf(c->err, sizeof(c->err), "doorbell skipped %u ops (last %u, now %u)", pending, c->last_seq, seq);
            atomic_store(&c->failed, 1);
            return NULL;
        }
        for (uint32_t s = c->last_seq + 1; pending > 0; s++, pending--) {
            uint32_t nbytes = ctrl[4 + (s % ROCE_SLOTS)];
            if (c->ring && s >= 3) {
                uint32_t target = s - 2;
                if (relay(c, target) < 0 || relays_drained_until(c, target) != 0) {
                    atomic_store(&c->failed, 1);
                    return NULL;
                }
            }
            if (post_op(c, s, nbytes) != 0) { atomic_store(&c->failed, 1); return NULL; }
            c->last_seq = s;
            if (c->ring) {
                if (relay(c, 0) < 0) { atomic_store(&c->failed, 1); return NULL; }
            }
        }
    }
    return NULL;
}

int roce_start(roce_ctx_t *c) {
    if (atomic_load(&c->running)) return 0;
    if (!c->started) {
        volatile uint32_t *ctrl = (volatile uint32_t *)(c->region + c->ctrl_off);
        c->last_seq = ctrl[0];
        for (int e = 0; e < c->n_relay; e++) {
            c->relay_last[e] = c->last_seq;
            c->relay_done[e] = c->last_seq;
        }
        c->started = 1;
    }
    atomic_store(&c->failed, 0);
    atomic_store(&c->running, 1);
    int rc = pthread_create(&c->thread, NULL, proxy_main, c);
    if (rc != 0) { atomic_store(&c->running, 0); set_err(c, "pthread_create", rc); return -1; }
    return 0;
}

void roce_stop(roce_ctx_t *c) {
    if (atomic_exchange(&c->running, 0)) pthread_join(c->thread, NULL);
}

int roce_failed(roce_ctx_t *c) { return atomic_load(&c->failed); }
const char *roce_error(roce_ctx_t *c) { return c->err; }

uint64_t roce_stat(roce_ctx_t *c, int which) {
    switch (which) {
    case 0: return c->ops_posted;
    case 1: return c->writes_completed;
    case 2: return c->last_seq;
    case 3: return c->fwd_posted;
    default: return 0;
    }
}

uint64_t roce_hca_stat(roce_ctx_t *c, int hca, int which) {
    if (hca < 0 || hca >= c->n_hca) return (uint64_t)-1;
    switch (which) {
    case 0: return c->hca[hca].writes_completed;
    case 1: return c->hca[hca].bytes_posted;
    default: return 0;
    }
}

void roce_destroy(roce_ctx_t *c) {
    if (c == NULL) return;
    roce_stop(c);
    for (int h = 0; h < ROCE_MAX_HCAS; h++) {
        roce_hca_t *hca = &c->hca[h];
        for (int p = 0; p < ROCE_MAX_PEERS; p++) if (hca->qp[p]) ibv_destroy_qp(hca->qp[p]);
        if (hca->cq) ibv_destroy_cq(hca->cq);
        if (hca->mr) ibv_dereg_mr(hca->mr);
        if (hca->pd) ibv_dealloc_pd(hca->pd);
        if (hca->ctx) ibv_close_device(hca->ctx);
    }
    free(c);
}
