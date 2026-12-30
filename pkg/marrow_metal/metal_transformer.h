// Lower a single-entry, single-exit sequence of attention and feed-forward ops.
// The surrounding lookup and output operations retain their native kernels.
static MPSGraphTensor *mmg_view(MPSGraph *graph, MPSGraphTensor *x, NSArray *shape) {
    if (!x || mmg_elements(x.shape) != mmg_elements(shape)) return nil;
    return [x.shape isEqual:shape] ? x : [graph reshapeTensor:x withShape:shape name:nil];
}

static MPSGraphTensor *mmg_norm(MPSGraph *graph, MPSGraphTensor *x, MPSGraphTensor *w,
                                MPSGraphTensor *bias, BOOL rms, float eps) {
    MPSDataType dtype = x.dataType;
    if (dtype != MPSDataTypeFloat32) {
        x = [graph castTensor:x toType:MPSDataTypeFloat32 name:nil];
        if (w) w = [graph castTensor:w toType:MPSDataTypeFloat32 name:nil];
        if (bias) bias = [graph castTensor:bias toType:MPSDataTypeFloat32 name:nil];
    }
    MPSGraphTensor *mean, *variance;
    if (rms) {
        mean = [graph constantWithScalar:0 dataType:MPSDataTypeFloat32];
        variance = [graph meanOfTensor:[graph squareWithTensor:x name:nil] axes:@[@1] name:nil];
    } else {
        mean = [graph meanOfTensor:x axes:@[@1] name:nil];
        variance = [graph varianceOfTensor:x meanTensor:mean axes:@[@1] name:nil];
    }
    MPSGraphTensor *y = [graph normalizationWithTensor:x meanTensor:mean varianceTensor:variance
        gammaTensor:w betaTensor:bias epsilon:eps name:nil];
    return dtype == MPSDataTypeFloat32 ? y : [graph castTensor:y toType:dtype name:nil];
}

static MPSGraphTensor *mmg_attention(MPSGraph *graph, MmgOp *op, MPSGraphTensor *q,
                                    MPSGraphTensor *k, MPSGraphTensor *v) API_AVAILABLE(macos(15.0)) {
    uint64_t *u = op->u;
    if (op->i[1] || !k || !v || u[0] != u[1] ||
        ![q.shape isEqual:@[@(u[5]), @(u[0]), @(u[2]), @(u[4])]] ||
        ![k.shape isEqual:@[@(u[5]), @(u[1]), @(u[3]), @(u[4])]] ||
        ![k.shape isEqual:v.shape]) return nil;
    if (!op->i[0]) {
        return [graph scaledDotProductAttentionWithQueryTensor:q keyTensor:k valueTensor:v
            scale:op->f[0] name:nil];
    }
    if (u[2] != u[3]) return nil;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
    if (@available(macOS 27.0, *)) {
        MPSGraphSDPADescriptor *desc = [MPSGraphSDPADescriptor descriptorWithScale:op->f[0]];
        desc.isCausal = YES;
        return [graph scaledDotProductAttentionWithQueryTensor:q keyTensor:k valueTensor:v
            descriptor:desc name:nil];
    }
#endif
    {
        NSUInteger seq = (NSUInteger)u[2];
        MPSDataType dt = q.dataType;
        MPSGraphTensor *rowIdx = [graph coordinateAlongAxis:2 withShape:@[@1, @1, @(seq), @(seq)] name:nil];
        MPSGraphTensor *colIdx = [graph coordinateAlongAxis:3 withShape:@[@1, @1, @(seq), @(seq)] name:nil];
        MPSGraphTensor *future = [graph greaterThanWithPrimaryTensor:colIdx secondaryTensor:rowIdx name:nil];
        double negVal = (dt == MPSDataTypeFloat16) ? -1.0e4 : -1.0e9;
        MPSGraphTensor *zeroT = [graph constantWithScalar:0.0 dataType:dt];
        MPSGraphTensor *negT = [graph constantWithScalar:negVal dataType:dt];
        MPSGraphTensor *mask = [graph selectWithPredicateTensor:future truePredicateTensor:negT falsePredicateTensor:zeroT name:nil];
        return [graph scaledDotProductAttentionWithQueryTensor:q keyTensor:k valueTensor:v
            maskTensor:mask scale:op->f[0] name:nil];
    }
}

// Recognize three bias-free projections from the same activation, each followed
// by a copy and a head permutation. Materialize the packed weights once. The
// individual buffers remain available for intermediate reads and weight updates.
static NSArray *mmg_pack_projections(MarrowMetalGraph *g, MPSGraph *graph, MPSGraphTensor *x,
                                     MmgOp *op, MPSDataType dtype, NSMutableSet *constants,
                                     NSUInteger *budget) {
    NSUInteger cols = op->u[2], rows = op->u[0], total = 0;
    NSUInteger unit = dtype == MPSDataTypeFloat16 ? 2 : 4;
    if (!cols || !rows || ![x.shape isEqual:@[@(rows),@(cols)]]) return nil;
    for (size_t j = 0; j < 9; j += 3) {
        MmgOp *t = &op[j];
        if (t->kind != MMG_OP_GEMM || t->p0 != op->p0 || t->trans_a || !t->trans_b ||
            t->i[0] || t->p4 || t->u[0] != rows || t->u[2] != cols || !t->u[1] ||
            t[1].kind != MMG_OP_COPY || t[1].p0 != t->p2 ||
            t[2].kind != MMG_OP_PERMUTE4D || t[2].p0 != t[1].p1) return nil;
        id<MTLBuffer> b = mmg_get_buf(g,t->p1);
        if (!b || !b.contents || mmg_buf_off(t->p1) || t->p1 == g->arena_handle ||
            t->p1 == g->scratch_handle || (g->dtype_mode && mmg_is_buf_f32(g,t->p1)) ||
            t->u[1] > b.length/unit/cols || t->u[1] > *budget/unit/cols - total) return nil;
        total += t->u[1];
    }
    if (total > INT32_MAX/rows || op[3].u[1] != op[6].u[1]) return nil;
    NSMutableData *packed = [NSMutableData dataWithCapacity:total*cols*unit];
    for (size_t j = 0; j < 9; j += 3) {
        [packed appendBytes:[mmg_get_buf(g,op[j].p1) contents] length:op[j].u[1]*cols*unit];
        [constants addObject:@(mmg_buf_idx(op[j].p1))];
    }
    *budget -= packed.length;
    MPSGraphTensor *w = [graph constantWithData:packed shape:@[@(total),@(cols)] dataType:dtype];
    w = [graph transposeTensor:w dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *all = [graph matrixMultiplicationWithPrimaryTensor:x secondaryTensor:w name:nil];
    NSMutableArray *slices = [NSMutableArray array];
    NSUInteger start = 0;
    for (size_t j = 0; j < 9; j += 3) {
        [slices addObject:[graph sliceTensor:all dimension:1 start:start length:op[j].u[1] name:nil]];
        start += op[j].u[1];
    }
    return slices;
}

static void mmg_prepare_transformer(MarrowMetalGraph *g) API_AVAILABLE(macos(15.0)) {
    if (g->op_count < 8 || g->ops[0].kind != MMG_OP_EMBEDDING) return;
    const uint64_t arena = g->arena_handle;
    size_t start = 1;
    while (start < g->op_count && (g->ops[start].kind == MMG_OP_EMBEDDING ||
           g->ops[start].kind == MMG_OP_BIN || g->ops[start].kind == MMG_OP_LAYERNORM)) start++;
    if (start >= g->op_count || !arena || mmg_buf_off(arena)) return;
    for (size_t n = 0; n < start; n++) {
        MmgOp *op = &g->ops[n];
        uint64_t out = op->kind == MMG_OP_LAYERNORM ? op->p3 : op->p2;
        if (mmg_buf_idx(out) != mmg_buf_idx(arena)) return;
    }
    MmgOp *initial = &g->ops[start];
    if (initial->p0 != arena || (initial->kind != MMG_OP_GEMM && initial->kind != MMG_OP_RMSNORM)) return;
    size_t end = g->op_count;
    MmgOp *last = &g->ops[end - 1];
    uint64_t result;
    if (last->kind == MMG_OP_GEMM && last->p0 == arena &&
        mmg_buf_idx(last->p1) != mmg_buf_idx(arena) && mmg_buf_idx(last->p4) != mmg_buf_idx(arena)) {
        --end;
        result = last->p2;
    } else if (last->kind == MMG_OP_BCAST_BIN) {
        MmgOp *u = &g->ops[end - 6];
        if (u[0].kind != MMG_OP_SELECT_DIM1 || u[0].p0 != arena ||
            u[1].kind != MMG_OP_BIN || u[1].p0 != u[0].p1 || u[1].p1 != u[0].p1 ||
            u[2].kind != MMG_OP_REDUCE_AXIS || u[2].p0 != u[1].p2 ||
            u[3].kind != MMG_OP_SCALAR || u[3].p0 != u[2].p1 ||
            u[4].kind != MMG_OP_SQRT || u[4].p0 != u[3].p1 ||
            last->p0 != u[0].p1 || last->p1 != u[4].p1) return;
        end -= 6;
        result = last->p2;
    } else return;
    if (end <= start || (g->ops[end-1].kind != MMG_OP_LAYERNORM && g->ops[end-1].kind != MMG_OP_RMSNORM)) return;
    @try {
        const MPSDataType dtype = g->dtype_mode == 1 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        const NSUInteger elemBytes = g->dtype_mode == 1 ? 2 : 4;
        MPSGraph *graph = [MPSGraph new];
        NSMutableDictionary *values = [NSMutableDictionary dictionary];
        NSUInteger capacity = [mmg_get_buf(g, arena) length];
        NSMutableDictionary *feeds = [NSMutableDictionary dictionary];
        NSMutableDictionary *bindings = [NSMutableDictionary dictionary];
        NSMutableSet *constants = [NSMutableSet set];
        MPSGraphTensor *(^weight)(uint64_t, NSArray *) = ^MPSGraphTensor *(uint64_t handle, NSArray *shape) {
            NSUInteger count = mmg_elements(shape);
            id<MTLBuffer> buf = mmg_get_buf(g, handle);
            if (!buf || mmg_buf_off(handle) || handle == arena || handle == g->scratch_handle ||
                ![buf contents] || count > [buf length]/elemBytes ||
                (g->dtype_mode && mmg_is_buf_f32(g, handle))) return nil;
            [constants addObject:@(mmg_buf_idx(handle))];
            // Decoder projections can be much larger than their activations.
            // Reuse the uploaded Metal storage to avoid another copy per weight.
            if (last->kind != MMG_OP_GEMM) {
                NSData *data = [NSData dataWithBytes:[buf contents] length:count*elemBytes];
                return [graph constantWithData:data shape:shape dataType:dtype];
            }
            MPSGraphTensor *w = [graph placeholderWithShape:shape dataType:dtype name:nil];
            feeds[w] = [[MPSGraphShapedType alloc] initWithShape:shape dataType:dtype];
            bindings[w] = [[MPSGraphTensorData alloc] initWithMTLBuffer:buf shape:shape dataType:dtype];
            return w;
        };
        NSUInteger rows = initial->u[0], width = initial->u[initial->kind == MMG_OP_GEMM ? 2 : 1];
        if (!rows || !width || width > capacity / elemBytes / rows) return;
        NSArray *shape = @[@(rows), @(width)];
        MPSGraphTensor *input = [graph placeholderWithShape:shape dataType:dtype name:nil];
        values[@(arena)] = input;
        MPSGraphTensor *y = nil;
        NSUInteger packBudget = g->dtype_mode == 1 ? (64u << 20) : 0;
        const char *packing = getenv("MARROW_METAL_PACK_QKV");
        if (packing && !strcmp(packing,"0")) packBudget = 0;
        NSMutableDictionary *projections = [NSMutableDictionary dictionary];
        NSUInteger layers = 0;
        uint64_t output = 0;
        for (size_t idx = start; idx < end; idx++) {
            MmgOp *op = &g->ops[idx];
            MPSGraphTensor *x = values[@(op->p0)];
            if (!x) return;
            uint64_t *u = op->u;
            int32_t *i = op->i;
            switch (op->kind) {
                case MMG_OP_GEMM: {
                    if (op->trans_a || !op->trans_b || (i[0] != 0 && (i[0] != 2 || !op->p4))) return;
                    x = mmg_view(graph, x, @[@(u[0]), @(u[2])]);
                    if (!x) return;
                    if (packBudget && idx+9 <= end && !projections[@(idx)]) {
                        NSArray *slices = mmg_pack_projections(g,graph,x,op,dtype,constants,&packBudget);
                        if (slices) {
                            g->packed_projections++;
                            for (size_t j = 0; j < 3; j++)
                                projections[@(idx + 3*j)] = @[x, slices[j]];
                        }
                    }
                    // Arena reuse can replace the source between two projections.
                    // Match the actual graph value before using a packed slice.
                    NSArray *pair = projections[@(idx)];
                    if (pair && pair[0] == x) {
                        y = pair[1];
                        output = op->p2;
                        break;
                    }
                    MPSGraphTensor *w = weight(op->p1, @[@(u[1]), @(u[2])]);
                    if (!x || !w) return;
                    w = [graph transposeTensor:w dimension:0 withDimension:1 name:nil];
                    y = [graph matrixMultiplicationWithPrimaryTensor:x secondaryTensor:w name:nil];
                    if (op->p4) {
                        MPSGraphTensor *bias = weight(op->p4, @[@(u[1])]);
                        if (!bias) return;
                        y = [graph additionWithPrimaryTensor:y secondaryTensor:bias name:nil];
                    }
                    if (i[0] == 2) {
                        MPSGraphTensor *scale = [graph constantWithScalar:M_SQRT1_2 dataType:dtype];
                        MPSGraphTensor *z = [graph multiplicationWithPrimaryTensor:y secondaryTensor:scale name:nil];
                        z = [graph erfWithTensor:z name:nil];
                        z = [graph additionWithPrimaryTensor:z secondaryTensor:[graph constantWithScalar:1 dataType:dtype] name:nil];
                        z = [graph multiplicationWithPrimaryTensor:z secondaryTensor:[graph constantWithScalar:0.5 dataType:dtype] name:nil];
                        y = [graph multiplicationWithPrimaryTensor:y secondaryTensor:z name:nil];
                    }
                    output = op->p2;
                    break;
                }
                case MMG_OP_SILU:
                    if (u[0] != mmg_elements(x.shape)) return;
                    y = [graph multiplicationWithPrimaryTensor:x secondaryTensor:[graph sigmoidWithTensor:x name:nil] name:nil];
                    output = op->p1;
                    break;
                case MMG_OP_SLICE3D:
                    if (u[2] != 1 || u[4] != 1 || u[3] > u[1] || u[5] > u[1]-u[3]) return;
                    x = mmg_view(graph, x, @[@(u[0]), @(u[1])]);
                    if (!x) return;
                    y = [graph sliceTensor:x dimension:1 start:u[3] length:u[5] name:nil];
                    output = op->p1;
                    break;
                case MMG_OP_COPY_STRIDED3D: {
                    // A pair of adjacent contiguous writes builds the rotary output.
                    if (idx+1 >= end || u[3] || u[4] != 1) return;
                    MmgOp *second = &g->ops[++idx];
                    if (second->kind != MMG_OP_COPY_STRIDED3D || second->p1 != op->p1 ||
                        second->u[0] != u[0] || second->u[2] != u[2] || second->u[4] != 1 ||
                        second->u[3] != u[1] || second->u[1]+u[1] != u[2]) return;
                    x = mmg_view(graph, x, @[@(u[0]), @(u[1])]);
                    MPSGraphTensor *r = mmg_view(graph, values[@(second->p0)], @[@(u[0]), @(second->u[1])]);
                    if (!x || !r) return;
                    NSUInteger off = mmg_buf_off(op->p1), right = mmg_buf_off(second->p0);
                    if (off < right + mmg_elements(r.shape)*elemBytes &&
                        right < off + u[0]*u[2]*elemBytes) return;
                    y = [graph concatTensors:@[x, r] dimension:1 name:nil];
                    output = op->p1;
                    break;
                }
                case MMG_OP_BCAST_BIN: {
                    if (i[4] != 2 || u[5] || u[1] != 1 || u[6] != u[3]*u[4] || u[7] != u[4] ||
                        u[8] != 1 || i[0] || i[1] || i[2] != u[4] || i[3] != 1) return;
                    x = mmg_view(graph, x, @[@1, @(u[2]), @(u[3]), @(u[4])]);
                    MPSGraphTensor *w = weight(op->p1, @[@1, @1, @(u[3]), @(u[4])]);
                    if (!x || !w) return;
                    y = [graph multiplicationWithPrimaryTensor:x secondaryTensor:w name:nil];
                    output = op->p2;
                    break;
                }
                case MMG_OP_EXPAND_GQA:
                    x = mmg_view(graph, x, @[@(u[0]), @(u[1]), @1, @(u[3]), @(u[4])]);
                    if (!x) return;
                    x = [graph broadcastTensor:x toShape:@[@(u[0]), @(u[1]), @(u[2]), @(u[3]), @(u[4])] name:nil];
                    y = mmg_view(graph, x, @[@(u[0]), @(u[1]*u[2]), @(u[3]), @(u[4])]);
                    output = op->p1;
                    break;
                case MMG_OP_COPY:
                    if (u[0] != mmg_elements(x.shape)) return;
                    y = x;
                    output = op->p1;
                    break;
                case MMG_OP_PERMUTE4D:
                    if (i[0] != u[2]*u[3]*u[4] || i[1] != u[4] || i[2] != u[2]*u[4] || i[3] != 1) return;
                    x = mmg_view(graph, x, @[@(u[1]), @(u[3]), @(u[2]), @(u[4])]);
                    if (!x) return;
                    y = [graph transposeTensor:x dimension:1 withDimension:2 name:nil];
                    output = op->p1;
                    break;
                case MMG_OP_SDPA:
                    x = mmg_view(graph, x, @[@(u[5]), @(u[0]), @(u[2]), @(u[4])]);
                    if (!x) return;
                    y = mmg_attention(graph, op, x, values[@(op->p1)], values[@(op->p2)]);
                    output = op->p3;
                    layers++;
                    break;
                case MMG_OP_BIN: {
                    MPSGraphTensor *rhs = values[@(op->p1)];
                    if (!rhs || u[0] != u[1] || u[0] != mmg_elements(x.shape) || ![x.shape isEqual:rhs.shape]) return;
                    if (u[2] == 0) y = [graph additionWithPrimaryTensor:x secondaryTensor:rhs name:nil];
                    else if (u[2] == 1) y = [graph subtractionWithPrimaryTensor:x secondaryTensor:rhs name:nil];
                    else if (u[2] == 2) y = [graph multiplicationWithPrimaryTensor:x secondaryTensor:rhs name:nil];
                    else return;
                    output = op->p2;
                    break;
                }
                case MMG_OP_LAYERNORM:
                case MMG_OP_RMSNORM: {
                    BOOL rms = op->kind == MMG_OP_RMSNORM;
                    x = mmg_view(graph, x, @[@(u[0]), @(u[1])]);
                    MPSGraphTensor *w = weight(op->p1, @[@(u[1])]);
                    MPSGraphTensor *b = rms ? nil : weight(op->p2, @[@(u[1])]);
                    if (!x || !u[2] || !w || (!rms && (!u[3] || !b))) return;
                    y = mmg_norm(graph, x, w, b, rms, op->f[0]);
                    output = rms ? op->p2 : op->p3;
                    break;
                }
                default: return;
            }
            if (!y || mmg_buf_idx(output) != mmg_buf_idx(arena)) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
                if (@available(macOS 26.0, *)) {
                    if (mp_prepare(g, start, end) || mi_prepare(g, start, end)) {
                        mmg_keep_obj(g, constants);
                        g->stack_constants = (__bridge void *)constants;
                        g->stack_begin = start;
                        g->stack_end = end;
                        g->stack_result = result;
                        if (getenv("MARROW_METAL_REPORT_PATH")) {
                            fprintf(stderr, "marrow_metal_%s=mpp\n", g->prefill_plan ? "prefill" : "encoder");
                        }
                        return;
                    }
                }
#endif
                return;
            }
            // The arena allocator may reuse a subrange while its former handle still exists.
            NSUInteger lo = mmg_buf_off(output), len = mmg_elements(y.shape);
            if (!len || lo > capacity || len > (capacity-lo)/elemBytes) return;
            for (NSNumber *old in values.allKeys) {
                NSUInteger base = mmg_buf_off(old.unsignedLongLongValue);
                MPSGraphTensor *prev = values[old];
                if (lo < base + mmg_elements(prev.shape)*elemBytes && base < lo + len*elemBytes)
                    [values removeObjectForKey:old];
            }
            values[@(output)] = y;
        }
        if (!layers || output != arena || ![y.shape isEqual:shape]) return;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            if (mp_prepare(g, start, end) || mi_prepare(g, start, end)) {
                mmg_keep_obj(g, constants);
                g->stack_constants = (__bridge void *)constants;
                g->stack_begin = start;
                g->stack_end = end;
                g->stack_result = result;
                if (getenv("MARROW_METAL_REPORT_PATH")) {
                    fprintf(stderr, "marrow_metal_%s=mpp\n", g->prefill_plan ? "prefill" : "encoder");
                }
                return;
            }
        }
#endif
        id<MTLBuffer> buffer = mmg_get_buf(g, arena);
        NSUInteger bytes = rows * width * elemBytes;
        if (bytes > [buffer length]) return;
        id<MTLBuffer> dest = [g_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!dest) return;
        MPSGraphShapedType *spec = [[MPSGraphShapedType alloc] initWithShape:shape dataType:dtype];
        feeds[input] = spec;
        bindings[input] = [[MPSGraphTensorData alloc] initWithMTLBuffer:buffer shape:shape dataType:dtype];
        MPSGraphExecutable *exec = [graph compileWithDevice:[MPSGraphDevice deviceWithMTLDevice:g_device]
            feeds:feeds targetTensors:@[y] targetOperations:nil compilationDescriptor:nil];
        if (!exec || exec.feedTensors.count != feeds.count) return;
        NSMutableArray *in = [NSMutableArray array];
        for (MPSGraphTensor *t in exec.feedTensors) [in addObject:bindings[t]];
        NSArray *out = @[[[MPSGraphTensorData alloc] initWithMTLBuffer:dest shape:shape dataType:dtype]];
        mmg_keep_obj(g, constants);
        mmg_keep_obj(g, exec);
        mmg_keep_obj(g, in);
        mmg_keep_obj(g, out);
        mmg_keep_obj(g, dest);
        g->stack_constants = (__bridge void *)constants;
        g->stack_exec = (__bridge void *)exec;
        g->stack_inputs = (__bridge void *)in;
        g->stack_outputs = (__bridge void *)out;
        g->stack_begin = start;
        g->stack_end = end;
        g->stack_tmp = (__bridge void *)dest;
        g->stack_bytes = bytes;
        g->stack_result = result;
    } @catch (NSException *e) {
        g->stack_end = 0;
    }
}
