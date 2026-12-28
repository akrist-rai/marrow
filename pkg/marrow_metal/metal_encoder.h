// A post-LayerNorm encoder block is eligible only after the graph compiler
// has checked every constant, shape, permutation stride and arena lifetime.
// Match the data edges as well as the opcodes. Reused arena offsets alone
// are insufficient to identify Q, K, V or the residual.
enum { MiBlockOps = 19, MiQuery = 0, MiKey, MiValue, MiTemp, MiMerged, MiRaw, MiProb, MiHidden };
static BOOL mi_projection(MmgOp *op, uint64_t input, uint64_t rows, uint64_t inDim, uint64_t outDim,
                          int activation) {
    return op->kind == MMG_OP_GEMM && op->p0 == input && op->p4 && op->i[0] == activation && !op->trans_a &&
           op->trans_b && op->u[0] == rows && op->u[1] == outDim && op->u[2] == inDim;
}

static BOOL mi_residual(MmgOp *op, uint64_t x, uint64_t branch, uint64_t rows, uint64_t d) {
    MmgOp *norm = op + 1;
    return op->kind == MMG_OP_BIN && !op->u[2] && op->p0 == x && op->p1 == branch &&
           norm->kind == MMG_OP_LAYERNORM && norm->p0 == op->p2 && norm->p3 == x && norm->p1 && norm->p2 &&
           norm->u[0] == rows && norm->u[1] == d && norm->f[0] > 0;
}

static BOOL mi_block(MmgOp *t, uint64_t x, MdShape s) {
    uint32_t rows = s.seq * s.batch, d = s.dim;
    MmgOp *att = t + 9;
    uint64_t sources[] = {att->p0, att->p1, att->p2};
    if (att->kind != MMG_OP_SDPA || att->i[0] || att->i[1] || !(att->f[0] > 0) || att->u[0] != s.heads ||
        att->u[1] != s.heads || att->u[2] != s.seq || att->u[3] != s.seq || att->u[4] != s.hd ||
        att->u[5] != s.batch || att->p0 == att->p1 || att->p0 == att->p2 || att->p1 == att->p2)
        return NO;
    for (NSUInteger i = 0; i < 3; i++) {
        MmgOp *p = t + i * 3;
        if (!mi_projection(p, x, rows, d, d, 0) || p[1].kind != MMG_OP_COPY || p[1].p0 != p->p2 ||
            p[2].kind != MMG_OP_PERMUTE4D || p[2].p0 != p[1].p1 || p[2].p1 != sources[i] || p[2].u[1] != s.batch ||
            p[2].u[2] != s.heads || p[2].u[3] != s.seq || p[2].u[4] != s.hd)
            return NO;
        // A later projection must not replace a previous attention input.
        for (NSUInteger j = 0; j < i; j++) {
            if (p->p2 == sources[j] || p[1].p1 == sources[j]) return NO;
        }
    }
    for (NSUInteger i = 0; i < 13; i++) {
        uint64_t dst = (i == 9) ? t[i].p3 : (t[i].kind == MMG_OP_GEMM ? t[i].p2 : t[i].p1);
        if (dst == x) return NO;
    }
    return t[10].kind == MMG_OP_PERMUTE4D && t[10].p0 == att->p3 && t[10].u[1] == s.batch && t[10].u[2] == s.seq &&
           t[10].u[3] == s.heads && t[10].u[4] == s.hd && t[11].kind == MMG_OP_COPY && t[11].p0 == t[10].p1 &&
           mi_projection(t + 12, t[11].p1, rows, d, d, 0) && mi_residual(t + 13, x, t[12].p2, rows, d) &&
           mi_projection(t + 15, x, rows, d, s.hidden, 2) && t[15].p2 != x &&
           mi_projection(t + 16, t[15].p2, rows, s.hidden, d, 0) && t[16].p2 != x &&
           mi_residual(t + 17, x, t[16].p2, rows, d);
}

API_AVAILABLE(macos(26.0))
static BOOL mi_tiled_attention(MdShape s) {
    return s.seq == 128 && s.hd == 32;
}

API_AVAILABLE(macos(26.0))
static BOOL mi_prepare(MarrowMetalGraph *g, size_t start, size_t end) {
    const char *enable = getenv("MARROW_METAL_MPP");
    const char *force_m3 = getenv("MARROW_METAL_FORCE_M3");
    if ((enable && !strcmp(enable, "0")) || (force_m3 && force_m3[0] == '1') || ![g_device supportsFamily:MTLGPUFamilyApple10] || end <= start ||
        (end - start) % MiBlockOps || g->ops[start].kind != MMG_OP_GEMM)
        return NO;
    MmgOp *base = g->ops + start, *att = base + 9;
    if (att->kind != MMG_OP_SDPA || base[15].kind != MMG_OP_GEMM) return NO;
    uint64_t batch = att->u[5], seq = att->u[2], heads = att->u[0], hd = att->u[4], d = base->u[2],
             f = base[15].u[1];
    if (!batch || batch > 64 || !seq || seq > 256 || !heads || heads > 128 || !hd || hd > 256 || hd % 16 || !f ||
        f % 16 || f > 32768 || d != heads * hd)
        return NO;
    MdShape s = {batch, seq, heads, heads, hd, d, f, 0, 0, 0, 0, 0};
    for (size_t j = start; j < end; j += MiBlockOps)
        if (!mi_block(g->ops + j, g->arena_handle, s)) return NO;
    NSUInteger elt = g->dtype_mode == 1 ? 2 : 4, rows = batch * seq, size = rows * d, scores = rows * seq * heads;
    NSUInteger lengths[] = {elt * size, elt * size, elt * size,   elt * size,
                            elt * size, 4 * scores, elt * scores, elt * rows * f};
    if (mi_tiled_attention(s)) lengths[MiRaw] = lengths[MiProb] = 0;
    NSUInteger total = 0;
    for (NSUInteger i = 0; i < sizeof(lengths) / sizeof(lengths[0]); i++)
        total += lengths[i];
    if (total > (128u << 20) || !md_pipelines(g->dtype_mode == 1)) return NO;
    NSMutableArray *buffers = [NSMutableArray array];
    for (NSUInteger i = 0; i < sizeof(lengths) / sizeof(lengths[0]); i++) {
        if (!lengths[i]) {
            [buffers addObject:[NSNull null]];
            continue;
        }
        MdBuffer buffer = [g_device newBufferWithLength:lengths[i] options:MTLResourceStorageModePrivate];
        if (!buffer) return NO;
        [buffers addObject:buffer];
    }
    mmg_keep_obj(g, buffers);
    g->encoder_buffers = (__bridge void *)buffers;
    return YES;
}

API_AVAILABLE(macos(26.0))
static BOOL mi_encode(MarrowMetalGraph *g, id<MTLCommandBuffer> cb) {
    MmgOp *base = g->ops + g->stack_begin;
    MmgOp *att = base + 9;
    uint32_t batch = att->u[5], seq = att->u[2], heads = att->u[0], hd = att->u[4], d = base->u[2],
             rows = batch * seq, f = base[15].u[1];
    MdShape s = {batch, seq, heads, heads, hd, d, f, 0, 0, 0, 0, 0};
    BOOL mixed = g->dtype_mode == 1;
    NSDictionary *ps = md_pipelines(mixed);
    if (!ps) return NO;
    NSUInteger size = rows * d;
    NSArray *buf = (__bridge NSArray *)g->encoder_buffers;
    MdBuffer x = mmg_get_buf(g, g->arena_handle);
    MdEncoder e = [cb computeCommandEncoder];
    if (!e) return NO;
    for (NSUInteger j = g->stack_begin; j < g->stack_end; j += MiBlockOps) {
        MmgOp *t = g->ops + j;
        [e setComputePipelineState:ps[@"qkv"]];
        [e setBuffer:x offset:0 atIndex:0];
        for (NSUInteger i = 0; i < 3; i++)
            [e setBuffer:mmg_get_buf(g, t[3 * i].p1) offset:0 atIndex:i + 1];
        for (NSUInteger i = 0; i < 3; ++i) {
            [e setBuffer:buf[MiQuery + i] offset:0 atIndex:i + 4];
            [e setBuffer:mmg_get_buf(g, t[3 * i].p4) offset:0 atIndex:i + 7];
        }
        [e setBytes:&s length:sizeof(s) atIndex:10];
        [e dispatchThreadgroups:MTLSizeMake((d + 15) / 16, (rows + 31) / 32, 3)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        s.scale = t[9].f[0];
        if (mi_tiled_attention(s)) {
            [e setComputePipelineState:ps[@"encoder_sdpa"]];
            [e setBuffer:buf[MiQuery] offset:0 atIndex:0];
            [e setBuffer:buf[MiKey] offset:0 atIndex:1];
            [e setBuffer:buf[MiValue] offset:0 atIndex:2];
            [e setBuffer:buf[MiMerged] offset:0 atIndex:3];
            [e setBytes:&s length:sizeof(s) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(seq / 16, 1, batch * heads)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            md_mm(e, ps[@"att"], buf[MiQuery], buf[MiKey], buf[MiRaw], seq, seq, hd, batch * heads, 1);
            MD_RUN(complete_softmax, rows * heads * 32, buf[MiRaw], buf[MiProb]);
            md_mm(e, ps[@"av"], buf[MiProb], buf[MiValue], buf[MiTemp], seq, hd, seq, batch * heads, 1);
            MD_RUN(merge, size / 4, buf[MiTemp], buf[MiMerged]);
        }
        md_linear_tile(e, ps[@"encoder_ff"], buf[MiMerged], mmg_get_buf(g, t[12].p1), buf[MiTemp], rows, d, d, 16);
        s.eps = t[14].f[0];
        MD_RUN(add_norm, rows * 32, x, buf[MiTemp], mmg_get_buf(g, t[12].p4), mmg_get_buf(g, t[14].p1),
               mmg_get_buf(g, t[14].p2));
        [e setComputePipelineState:ps[@"add_gelu"]];
        [e setBuffer:x offset:0 atIndex:0];
        [e setBuffer:mmg_get_buf(g, t[15].p1) offset:0 atIndex:1];
        [e setBuffer:buf[MiHidden] offset:0 atIndex:2];
        [e setBuffer:mmg_get_buf(g, t[15].p4) offset:0 atIndex:3];
        [e setBytes:&s length:sizeof(s) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(f / 16, (rows + 31) / 32, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        md_linear_tile(e, ps[@"encoder_ff"], buf[MiHidden], mmg_get_buf(g, t[16].p1), buf[MiTemp], rows, d, f, 16);
        s.eps = t[18].f[0];
        MD_RUN(add_norm, rows * 32, x, buf[MiTemp], mmg_get_buf(g, t[16].p4), mmg_get_buf(g, t[18].p1),
               mmg_get_buf(g, t[18].p2));
    }
    [e endEncoding];
    return YES;
}
