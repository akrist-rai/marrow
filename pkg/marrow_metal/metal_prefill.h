// Recognize the decoder by its data dependencies, after the common graph
// validator has checked shapes, constants, storage lifetimes and strides.
// Identity copies can vary with the exporter and arena layout. Track which
// operation produced each value instead of comparing physical addresses.
enum {
    MpQ,
    MpK,
    MpV,
    MpRotatedQ,
    MpRotatedK,
    MpHeadsV,
    MpScores,
    MpProb,
    MpGate,
    MpUp,
    MpActivated,
    MpAngles,
    MpNormalized
};

static BOOL mp_tiled_attention(MdShape s) {
    return s.seq == 128 && s.hd == 64;
}

enum { MpBlockOps = 40 };
typedef struct {
    MmgOp *op;
    int64_t left, right, third;
} MpNode;

typedef struct {
    uint64_t attentionNorm, q, k, v, cosine, sine, attentionOut, feedNorm, gate, up, down;
    float attentionEps, feedEps, scale;
} MpWeights;

static BOOL mp_collect(MarrowMetalGraph *g, size_t start, size_t end, NSMutableData *nodes) {
    NSMutableDictionary *values = [NSMutableDictionary dictionary];
    values[@(g->arena_handle)] = @(-1);
    for (size_t idx = start; idx < end; idx++) {
        MmgOp *op = g->ops + idx;
        NSNumber *left = values[@(op->p0)], *right = values[@(op->p1)], *third = values[@(op->p2)];
        if (!left) return NO;
        if (op->kind == MMG_OP_COPY) {
            values[@(op->p1)] = left;
            continue;
        }
        uint64_t output;
        switch (op->kind) {
        case MMG_OP_SDPA:
            if (!third || !right) return NO;
            output = op->p3;
            break;
        case MMG_OP_BIN:
            if (!right) return NO;
            output = op->p2;
            break;
        case MMG_OP_RMSNORM:
        case MMG_OP_BCAST_BIN:
        case MMG_OP_GEMM:
            output = op->p2;
            break;
        case MMG_OP_COPY_STRIDED3D:
        case MMG_OP_SLICE3D:
        case MMG_OP_EXPAND_GQA:
        case MMG_OP_PERMUTE4D:
        case MMG_OP_SILU:
            output = op->p1;
            break;
        default:
            return NO;
        }
        int64_t index = nodes.length / sizeof(MpNode), offset = index / MpBlockOps * MpBlockOps;
        MpNode node = {op, left.longLongValue - offset, right.longLongValue - offset,
                       third.longLongValue - offset};
        [nodes appendBytes:&node length:sizeof(node)];
        values[@(output)] = @(index);
    }
    return YES;
}

static BOOL mp_norm(MpNode n, int input, MdShape s) {
    return n.op->kind == MMG_OP_RMSNORM && n.left == input && n.op->u[0] == s.seq && n.op->u[1] == s.dim &&
           n.op->f[0] > 0;
}
static BOOL mp_gemm(MpNode n, int input, uint32_t rows, uint32_t inDim, uint32_t outDim) {
    MmgOp *op = n.op;
    return op->kind == MMG_OP_GEMM && n.left == input && !op->p4 && !op->trans_a && op->trans_b && !op->i[0] &&
           op->u[0] == rows && op->u[1] == outDim && op->u[2] == inDim;
}
static BOOL mp_binary(MpNode n, int a, int b, int kind) {
    return n.op->kind == MMG_OP_BIN && n.left == a && n.right == b && n.op->u[2] == kind;
}
static BOOL mp_heads(MpNode n, int input, uint32_t outer, uint32_t inner, uint32_t hd) {
    return n.op->kind == MMG_OP_PERMUTE4D && n.left == input && n.op->u[1] == 1 && n.op->u[2] == outer &&
           n.op->u[3] == inner && n.op->u[4] == hd;
}

// Match [a*cos - b*sin, a*sin + b*cos]. Take both tables from the model.
static BOOL mp_rotary(MpNode *block, int first, int input, MdShape s, uint32_t heads) {
    MpNode *n = block + first;
    uint32_t halfWidth = s.hd / 2;
    for (int i = 0; i < 2; i++) {
        MmgOp *slice = n[i].op, *join = n[8 + i].op;
        if (slice->kind != MMG_OP_SLICE3D || n[i].left != input || slice->u[0] != s.seq * heads ||
            slice->u[1] != s.hd || slice->u[3] != i * halfWidth || slice->u[5] != halfWidth ||
            join->kind != MMG_OP_COPY_STRIDED3D || n[8 + i].left != first + 4 + 3 * i ||
            join->u[0] != s.seq * heads || join->u[1] != halfWidth || join->u[2] != s.hd ||
            join->u[3] != i * halfWidth || join->p1 != n[8].op->p1)
            return NO;
        for (int j = 0; j < 2; j++) {
            MpNode term = n[2 + 3 * i + j];
            MmgOp *op = term.op;
            if (op->kind != MMG_OP_BCAST_BIN || term.left != first + j || op->p1 != block[9 + (i ^ j)].op->p1 ||
                op->u[2] != heads || op->u[3] != s.seq || op->u[4] != halfWidth)
                return NO;
        }
    }
    return mp_binary(n[4], first + 2, first + 3, 1) && mp_binary(n[7], first + 5, first + 6, 0);
}

static BOOL mp_match(MpNode *n, MdShape s, MpWeights *weights) {
    uint32_t kv = s.kv * s.hd;
    if (!mp_norm(n[0], -1, s)) return NO;
    for (int i = 0; i < 3; i++) {
        int index = 1 + 2 * i;
        if (!mp_gemm(n[index], 0, s.seq, s.dim, i ? kv : s.dim) ||
            !mp_heads(n[index + 1], index, i ? s.kv : s.heads, s.seq, s.hd))
            return NO;
    }
    if (!mp_rotary(n, 7, 2, s, s.heads) || !mp_rotary(n, 17, 4, s, s.kv)) return NO;
    for (int i = 0; i < 2; i++) {
        MpNode repeat = n[27 + i];
        uint64_t *u = repeat.op->u;
        if (repeat.op->kind != MMG_OP_EXPAND_GQA || repeat.left != (i ? 6 : 26) || u[0] != 1 || u[1] != s.kv ||
            u[2] != s.heads / s.kv || u[3] != s.seq || u[4] != s.hd)
            return NO;
    }
    MpNode att = n[29];
    uint64_t *shape = att.op->u;
    if (att.op->kind != MMG_OP_SDPA || att.left != 16 || att.right != 27 || att.third != 28 || !att.op->i[0] ||
        att.op->i[1] || !(att.op->f[0] > 0) || shape[0] != s.heads || shape[1] != s.heads || shape[2] != s.seq ||
        shape[3] != s.seq || shape[4] != s.hd || shape[5] != 1 || !mp_heads(n[30], 29, s.seq, s.heads, s.hd) ||
        !mp_gemm(n[31], 30, s.seq, s.dim, s.dim) || !mp_binary(n[32], -1, 31, 0) || !mp_norm(n[33], 32, s) ||
        !mp_gemm(n[34], 33, s.seq, s.dim, s.hidden) || n[35].op->kind != MMG_OP_SILU || n[35].left != 34 ||
        !mp_gemm(n[36], 33, s.seq, s.dim, s.hidden) || !mp_binary(n[37], 35, 36, 2) ||
        !mp_gemm(n[38], 37, s.seq, s.hidden, s.dim) || !mp_binary(n[39], 32, 38, 0))
        return NO;
    *weights = (MpWeights){n[0].op->p1,  n[1].op->p1,   n[3].op->p1,    n[5].op->p1,  n[9].op->p1,
                           n[10].op->p1, n[31].op->p1,  n[33].op->p1,   n[34].op->p1, n[36].op->p1,
                           n[38].op->p1, n[0].op->f[0], n[33].op->f[0], att.op->f[0]};
    return YES;
}

// The final vocabulary projection stays in the normal graph executor. The
// shortened stack must produce the same normalized activation for every row.
typedef struct {
    MdShape shape;
    uint64_t norm;
    float eps;
} MpLayout;

API_AVAILABLE(macos(26.0))
static BOOL mp_prepare(MarrowMetalGraph *g, size_t start, size_t end) {
    const char *enable = getenv("MARROW_METAL_MPP");
    const char *force_m3 = getenv("MARROW_METAL_FORCE_M3");
    if ((enable && !strcmp(enable, "0")) || (force_m3 && force_m3[0] == '1') || ![g_device supportsFamily:MTLGPUFamilyApple10] || end <= start ||
        g->ops[start].kind != MMG_OP_RMSNORM)
        return NO;
    NSMutableData *nodes = [NSMutableData data];
    if (!mp_collect(g, start, end, nodes)) return NO;
    MpNode *n = nodes.mutableBytes;
    NSUInteger count = nodes.length / sizeof(MpNode);
    if (count <= MpBlockOps || (count - 1) % MpBlockOps) return NO;
    uint64_t *att = n[29].op->u;
    uint64_t heads = att[0], seq = att[2], hd = att[4], kv = n[27].op->u[1], f = n[34].op->u[1];
    if (!seq || seq > 256 || !heads || heads > 128 || !hd || hd > 256 || hd % 16 || !kv || heads % kv || !f ||
        f % 16 || f > 32768)
        return NO;
    MdShape s = {1, seq, heads, kv, hd, heads * hd, f, 0, 0, 0, 0, 0};
    if (!mp_norm(n[count - 1], -1, s)) return NO;
    NSMutableData *layers = [NSMutableData data];
    for (NSUInteger i = 0; i < count - 1; i += MpBlockOps) {
        MpWeights layer;
        if (!mp_match(n + i, s, &layer)) return NO;
        [layers appendBytes:&layer length:sizeof(layer)];
    }
    if (!md_pipelines(g->dtype_mode == 1)) return NO;
    NSUInteger elt = g->dtype_mode == 1 ? 2 : 4, size = seq * s.dim, scores = seq * seq * heads;
    NSUInteger lengths[] = {elt * size,    elt * size,   elt * size,   elt * size,    elt * size,
                            elt * size,    4 * scores,   elt * scores, elt * seq * f, elt * seq * f,
                            elt * seq * f, 4 * seq * hd, elt * size};
    NSMutableArray *buffers = [NSMutableArray array];
    NSUInteger budget = 128u << 20;
    for (NSUInteger i = 0; i < sizeof(lengths) / sizeof(lengths[0]); i++) {
        if (mp_tiled_attention(s) && (i == MpScores || i == MpProb)) {
            [buffers addObject:[NSNull null]];
            continue;
        }
        if (lengths[i] > budget) return NO;
        budget -= lengths[i];
        MdBuffer buffer = [g_device newBufferWithLength:lengths[i] options:MTLResourceStorageModePrivate];
        if (!buffer) return NO;
        [buffers addObject:buffer];
    }
    MpLayout layout = {s, n[count - 1].op->p1, n[count - 1].op->f[0]};
    NSArray *plan = @[ [NSData dataWithBytes:&layout length:sizeof(layout)], layers, buffers ];
    mmg_keep_obj(g, plan);
    g->prefill_plan = (__bridge void *)plan;
    return YES;
}

API_AVAILABLE(macos(26.0))
static BOOL mp_encode(MarrowMetalGraph *g, id<MTLCommandBuffer> cb) {
    NSArray *plan = (__bridge NSArray *)g->prefill_plan;
    const MpLayout *layout = [plan[0] bytes];
    const MpWeights *layers = [plan[1] bytes];
    NSArray *buf = plan[2];
    MdShape s = layout->shape;
    uint32_t batch = s.batch, seq = s.seq, heads = s.heads, hd = s.hd, d = s.dim, rows = seq, f = s.hidden,
             kv = s.kv * hd, size = seq * d;
    NSDictionary *ps = md_pipelines(g->dtype_mode == 1);
    MdBuffer x = mmg_get_buf(g, g->arena_handle);
    MdEncoder e = [cb computeCommandEncoder];
    if (!e) return NO;
    uint64_t lastCos = 0, lastSin = 0;
    for (NSUInteger j = 0; j < [plan[1] length] / sizeof(MpWeights); j++) {
        const MpWeights t = layers[j];
        s.eps = t.attentionEps;
        s.scale = t.scale;
        if (t.cosine != lastCos || t.sine != lastSin) {
            MD_VEC(cs_load, seq * hd / 2, mmg_get_buf(g, t.cosine), mmg_get_buf(g, t.sine), buf[MpAngles]);
            lastCos = t.cosine;
            lastSin = t.sine;
        }
        MD_RUN(pred_rms, rows * 32, x, mmg_get_buf(g, t.attentionNorm), buf[MpNormalized]);
        md_linear_tile(e, ps[@"ff"], buf[MpNormalized], mmg_get_buf(g, t.q), buf[MpQ], rows, d, d, 32);
        md_linear_tile(e, ps[@"ff"], buf[MpNormalized], mmg_get_buf(g, t.k), buf[MpK], rows, kv, d, 32);
        md_linear_tile(e, ps[@"ff"], buf[MpNormalized], mmg_get_buf(g, t.v), buf[MpV], rows, kv, d, 32);
        MD_RUN(split_rope, size / 2, buf[MpQ], buf[MpK], buf[MpV], buf[MpAngles], buf[MpRotatedQ], buf[MpRotatedK],
               buf[MpHeadsV]);
        if (mp_tiled_attention(s)) {
            [e setComputePipelineState:ps[@"prefill_sdpa"]];
            [e setBuffer:buf[MpRotatedQ] offset:0 atIndex:0];
            [e setBuffer:buf[MpRotatedK] offset:0 atIndex:1];
            [e setBuffer:buf[MpHeadsV] offset:0 atIndex:2];
            [e setBuffer:buf[MpK] offset:0 atIndex:3];
            [e setBytes:&s length:sizeof(s) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(seq / 16, 1, batch * heads)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            md_mm(e, ps[@"att"], buf[MpRotatedQ], buf[MpRotatedK], buf[MpScores], seq, seq, hd, batch * heads,
                  heads / s.kv);
            MD_RUN(causal, rows * heads * 32, buf[MpScores], buf[MpProb]);
            md_mm(e, ps[@"av"], buf[MpProb], buf[MpHeadsV], buf[MpQ], seq, hd, seq, batch * heads, heads / s.kv);
            MD_RUN(merge, size / 4, buf[MpQ], buf[MpK]);
        }
        md_linear_tile(e, ps[@"ff"], buf[MpK], mmg_get_buf(g, t.attentionOut), buf[MpQ], rows, d, d, 32);
        MD_VEC(pred_add, size / 4, x, buf[MpQ]);
        s.eps = t.feedEps;
        MD_RUN(pred_rms, rows * 32, x, mmg_get_buf(g, t.feedNorm), buf[MpNormalized]);
        md_linear_tile(e, ps[@"ff"], buf[MpNormalized], mmg_get_buf(g, t.gate), buf[MpGate], rows, f, d, 32);
        md_linear_tile(e, ps[@"ff"], buf[MpNormalized], mmg_get_buf(g, t.up), buf[MpUp], rows, f, d, 32);
        MD_VEC(swiglu, rows * f / 4, buf[MpGate], buf[MpUp], buf[MpActivated]);
        md_linear_tile(e, ps[@"ff"], buf[MpActivated], mmg_get_buf(g, t.down), buf[MpQ], rows, d, f, 32);
        MD_VEC(pred_add, size / 4, x, buf[MpQ]);
    }
    s.eps = layout->eps;
    MD_RUN(pred_rms, rows * 32, x, mmg_get_buf(g, layout->norm), x);
    [e endEncoding];
    return YES;
}
