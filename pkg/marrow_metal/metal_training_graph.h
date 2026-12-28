// Compiled Metal training. Bind current buffers on every step, including gradients.
// The caller owns optimizer state, loss scaling and overflow handling.
typedef MPSGraphTensor *MtTensor;

static MtTensor mt_mm(MPSGraph *g, MtTensor x, MtTensor w, BOOL fp16) {
    if (fp16) {
        x = [g castTensor:x toType:MPSDataTypeFloat16 name:nil];
        w = [g castTensor:w toType:MPSDataTypeFloat16 name:nil];
    }
    w = [g transposeTensor:w dimension:0 withDimension:1 name:nil];
    MtTensor y = [g matrixMultiplicationWithPrimaryTensor:x secondaryTensor:w name:nil];
    return fp16 ? [g castTensor:y toType:MPSDataTypeFloat32 name:nil] : y;
}

static MtTensor mt_rope(MPSGraph *g, MtTensor x, MtTensor c, MtTensor s, NSUInteger half) {
    MtTensor a = [g sliceTensor:x dimension:3 start:0 length:half name:nil];
    MtTensor b = [g sliceTensor:x dimension:3 start:half length:half name:nil];
    MtTensor u = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:a secondaryTensor:c name:nil]
                                 secondaryTensor:[g multiplicationWithPrimaryTensor:b secondaryTensor:s name:nil] name:nil];
    MtTensor v = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:b secondaryTensor:c name:nil]
                              secondaryTensor:[g multiplicationWithPrimaryTensor:a secondaryTensor:s name:nil] name:nil];
    return [g concatTensors:@[u,v] dimension:3 name:nil];
}

static MtTensor mt_loss(MPSGraph *g, MtTensor logits, MtTensor targets, NSUInteger classes) {
    MtTensor labels = [g oneHotWithIndicesTensor:targets depth:classes axis:1 dataType:MPSDataTypeFloat32 name:nil];
    return [g softMaxCrossEntropyWithSourceTensor:logits labelsTensor:labels axis:1
                                  reductionType:MPSGraphLossReductionTypeMean name:nil];
}

static NSArray *mt_compile_step(MPSGraph *g, NSArray *inputs, NSArray *params, MtTensor loss, float scale, NSArray *state, NSArray *updates, NSDictionary *manual) {
    NSMutableDictionary *feeds = [NSMutableDictionary dictionary];
    NSArray *all = [[inputs arrayByAddingObjectsFromArray:params] arrayByAddingObjectsFromArray:state];
    for (MtTensor x in all)
        feeds[x] = [[MPSGraphShapedType alloc] initWithShape:x.shape dataType:x.dataType];
    MtTensor train = loss;
    if (scale != 1.0f)
        train = [g multiplicationWithPrimaryTensor:loss secondaryTensor:[g constantWithScalar:scale dataType:MPSDataTypeFloat32] name:nil];
    NSDictionary *grads = manual ?: [g gradientForPrimaryTensor:train withTensors:params name:nil];
    NSMutableArray *outputs = [NSMutableArray arrayWithObject:loss];
    for (MtTensor w in params) {
        MtTensor grad = grads[w];
        if (!grad || ![grad.shape isEqual:w.shape] || grad.dataType != MPSDataTypeFloat32) {
            return nil;
        }
        [outputs addObject:grad];
    }
    [outputs addObjectsFromArray:updates];
    NSMutableArray *staging = [NSMutableArray array];
    for (MtTensor t in updates) {
        id<MTLBuffer> b = [g_device newBufferWithLength:4*mmg_elements(t.shape) options:MTLResourceStorageModeShared];
        if (!b) return nil;
        [staging addObject:b];
    }
    MPSGraphExecutable *exec = [g compileWithDevice:[MPSGraphDevice deviceWithMTLDevice:g_device]
        feeds:feeds targetTensors:outputs targetOperations:nil compilationDescriptor:nil];
    if (exec.feedTensors.count != all.count || exec.targetTensors.count != outputs.count) return nil;
    NSMutableArray *in = [NSMutableArray array], *out = [NSMutableArray array];
    for (MtTensor t in exec.feedTensors) [in addObject:@([all indexOfObject:t])];
    for (MtTensor t in exec.targetTensors) [out addObject:@([outputs indexOfObject:t])];
    return @[exec, in, out, staging];
}

static int mt_encode_step(NSArray *plan, const uint64_t *pairs, NSUInteger count, uint64_t x, uint64_t y, uint64_t loss, const uint64_t *stats) {
    if (!plan || !g_mt_cb) return 0;
    MPSGraphExecutable *exec = plan[0];
    NSArray *staging = plan[3];
    NSMutableArray *inputs = [NSMutableArray array], *outputs = [NSMutableArray array];
    for (NSNumber *n in plan[1]) {
        NSUInteger i = n.unsignedIntegerValue;
        if (i >= count+2+staging.count) return 0;
        uint64_t ptr = (i==0) ? x : (i==1) ? y : i < count+2 ? pairs[2*(i-2)] : stats[i-count-2];
        id<MTLBuffer> b = mt_buf(ptr);
        MtTensor t = exec.feedTensors[inputs.count];
        if (!b || b.length/4 < mmg_elements(t.shape)) return 0;
        [inputs addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:b shape:t.shape dataType:t.dataType]];
    }
    for (NSNumber *n in plan[2]) {
        NSUInteger i = n.unsignedIntegerValue;
        if (i > count+staging.count) return 0;
        id<MTLBuffer> b = i > count ? staging[i-count-1] : mt_buf(i ? pairs[2*i-1] : loss);
        MtTensor t = exec.targetTensors[outputs.count];
        if (!b || b.length/4 < mmg_elements(t.shape)) return 0;
        [outputs addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:b shape:t.shape dataType:t.dataType]];
    }
    mt_end_enc();
    g_mt_cb_used_mpsgraph = 1;
    [exec encodeToCommandBuffer:g_mt_cb inputsArray:inputs resultsArray:outputs executionDescriptor:nil];
    if (staging.count) {
        id<MTLBlitCommandEncoder> blit = [g_mt_cb blitCommandEncoder];
        NSUInteger j = 0;
        for (id<MTLBuffer> src in staging) {
            [blit copyFromBuffer:src sourceOffset:0 toBuffer:mt_buf(stats[j++]) destinationOffset:0 size:src.length];
        }
        [blit endEncoding];
    }
    return 1;
}

// Use the same guard on the SDK and the device. Older targets keep MPSGraph.
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
#include "metal_decoder.h"
#endif

int32_t marrow_metal_train_llama_graph(const uint64_t *pairs, uint64_t count, uint64_t tokens, uint64_t targets, uint64_t loss,
    uint64_t layers, uint64_t batch, uint64_t seq, uint64_t dim, uint64_t heads, uint64_t kv, uint64_t hd,
    uint64_t hidden, uint64_t vocab, float eps, float theta, int32_t prec, float scale) {
    // Keep long contexts on the streaming SDPA kernels. Graph backpropagation
    // materializes dense scores. Bound the aggregate number of score elements.
    if (!mmg_compile_enabled()) return 0;
    if (!pairs || !g_mt_cb || !batch || !layers || !seq || !dim || !hidden || !vocab ||
        count != 3+9*layers || !kv || !heads || heads%kv || !hd || hd%2 || seq > 1024 ||
        batch > (16u << 20)/layers/heads/seq/seq || theta <= 0 || eps <= 0) return 0;
    @autoreleasepool {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            const char *enable = getenv("MARROW_METAL_MPP");
            const char *force_m3 = getenv("MARROW_METAL_FORCE_M3");
            // Products in the shader use 32-bit offsets. Limit the largest slab
            // before narrowing dimensions or computing byte counts.
            if ((!enable || strcmp(enable, "0") != 0) && (!force_m3 || force_m3[0] != '1') && (prec == 0 || prec == 2) &&
                layers <= 256 && seq <= 256 && batch <= 256 && heads <= 128 && hd <= 256 &&
                hd % 16 == 0 && dim == heads * hd && hidden % 16 == 0 && vocab % 16 == 0 &&
                MAX(batch * seq, dim) <= (1u << 28) / MAX(MAX(dim, hidden), vocab) &&
                [g_device supportsFamily:MTLGPUFamilyApple10]) {
                MdShape shape = {batch, seq, heads, kv, hd, dim, hidden, vocab,
                                 eps, theta, 1.f / sqrtf(hd), scale};
                if (md_encode(pairs, layers, tokens, targets, loss, shape, prec == 2)) return 1;
            }
        }
#endif
        static NSArray *key, *plan;
        BOOL fp16 = prec == 2;
        NSArray *next = @[@(layers),@(batch),@(seq),@(dim),@(heads),@(kv),@(hd),@(hidden),@(vocab),@(eps),@(theta),@(fp16),@(scale)];
        if (![key isEqual:next]) {
            plan = nil;
            key = next;
            @try {
                MPSGraph *g = [MPSGraph new];
                NSMutableArray *params = [NSMutableArray array];
                MtTensor (^param)(NSArray *) = ^MtTensor(NSArray *shape) {
                    MtTensor p = [g placeholderWithShape:shape dataType:MPSDataTypeFloat32 name:nil];
                    [params addObject:p];
                    return p;
                };
                NSUInteger bs = batch*seq, half = hd/2;
                MtTensor ids = [g placeholderWithShape:@[@(bs)] dataType:MPSDataTypeInt32 name:nil];
                MtTensor labels = [g placeholderWithShape:@[@(bs)] dataType:MPSDataTypeInt32 name:nil];
                MtTensor x = [g gatherWithUpdatesTensor:param(@[@(vocab),@(dim)]) indicesTensor:ids axis:0 batchDimensions:0 name:nil];
                NSMutableData *cs = [NSMutableData dataWithLength:seq*half*4], *sn = [NSMutableData dataWithLength:seq*half*4];
                NSMutableData *msk = [NSMutableData dataWithLength:seq*seq*4];
                for (NSUInteger j = 0; j < seq; j++) {
                    for (NSUInteger d = 0; d < half; d++) {
                        float angle = j * powf(theta,-2.0f*d/hd);
                        ((float *)cs.mutableBytes)[j*half+d] = cosf(angle);
                        ((float *)sn.mutableBytes)[j*half+d] = sinf(angle);
                    }
                    for (NSUInteger k=j+1; k<seq; k++) ((float *)msk.mutableBytes)[j*seq+k] = -INFINITY;
                }
                NSArray *angles = @[@1,@1,@(seq),@(half)];
                MtTensor c = [g constantWithData:cs shape:angles dataType:MPSDataTypeFloat32];
                MtTensor s = [g constantWithData:sn shape:angles dataType:MPSDataTypeFloat32];
                MtTensor mask = [g constantWithData:msk shape:@[@1,@1,@(seq),@(seq)] dataType:MPSDataTypeFloat32];
                MtTensor factor = [g constantWithScalar:1.0f/sqrtf(hd) dataType:MPSDataTypeFloat32];
                MtTensor (^project)(MtTensor,NSUInteger) = ^MtTensor(MtTensor input,NSUInteger n) {
                    MtTensor t = mt_mm(g,input,param(@[@(n*hd),@(dim)]),fp16);
                    t = [g reshapeTensor:t withShape:@[@(batch),@(seq),@(n),@(hd)] name:nil];
                    return [g transposeTensor:t dimension:1 withDimension:2 name:nil];
                };
                MtTensor (^repeat)(MtTensor) = ^MtTensor(MtTensor t) {
                    if (heads==kv) return t;
                    t = [g reshapeTensor:t withShape:@[@(batch),@(kv),@1,@(seq),@(hd)] name:nil];
                    // MPSGraph has no broadcast gradient on this path. Concatenation
                    // also accumulates the repeated heads back into their shared K/V.
                    NSMutableArray *parts = [NSMutableArray array];
                    for (NSUInteger i=0;i<heads/kv;i++) [parts addObject:t];
                    t = [g concatTensors:parts dimension:2 name:nil];
                    return [g reshapeTensor:t withShape:@[@(batch),@(heads),@(seq),@(hd)] name:nil];
                };
                for (NSUInteger i=0; i<layers; i++) {
                    MtTensor n = mmg_norm(g,x,param(@[@(dim)]),nil,YES,eps);
                    MtTensor q = mt_rope(g,project(n,heads),c,s,half);
                    MtTensor k = repeat(mt_rope(g,project(n,kv),c,s,half));
                    MtTensor v = repeat(project(n,kv));
                    MtTensor kt = [g transposeTensor:k dimension:2 withDimension:3 name:nil];
                    MtTensor a = [g matrixMultiplicationWithPrimaryTensor:q secondaryTensor:kt name:nil];
                    a = [g multiplicationWithPrimaryTensor:a secondaryTensor:factor name:nil];
                    a = [g additionWithPrimaryTensor:a secondaryTensor:mask name:nil];
                    a = [g softMaxWithTensor:a axis:3 name:nil];
                    a = [g matrixMultiplicationWithPrimaryTensor:a secondaryTensor:v name:nil];
                    a = [g transposeTensor:a dimension:1 withDimension:2 name:nil];
                    a = [g reshapeTensor:a withShape:@[@(bs),@(heads*hd)] name:nil];
                    a = mt_mm(g,a,param(@[@(dim),@(heads*hd)]),fp16);
                    x = [g additionWithPrimaryTensor:x secondaryTensor:a name:nil];
                    n = mmg_norm(g,x,param(@[@(dim)]),nil,YES,eps);
                    MtTensor gate = mt_mm(g,n,param(@[@(hidden),@(dim)]),fp16);
                    MtTensor up = mt_mm(g,n,param(@[@(hidden),@(dim)]),fp16);
                    gate = [g multiplicationWithPrimaryTensor:gate secondaryTensor:[g sigmoidWithTensor:gate name:nil] name:nil];
                    MtTensor sw = [g multiplicationWithPrimaryTensor:gate secondaryTensor:up name:nil];
                    MtTensor down = mt_mm(g,sw,param(@[@(dim),@(hidden)]),fp16);
                    x = [g additionWithPrimaryTensor:x secondaryTensor:down name:nil];
                }
                x = mmg_norm(g,x,param(@[@(dim)]),nil,YES,eps);
                x = mt_mm(g,x,param(@[@(vocab),@(dim)]),fp16);
                plan = mt_compile_step(g,@[ids,labels],params,mt_loss(g,x,labels,vocab),scale,@[],@[],nil);
            } @catch (NSException *e) {
                return 0;
            }
        }
        if (!mt_encode_step(plan,pairs,count,tokens,targets,loss,NULL)) return 0;
        // Record one completed graph submission. The compiler may fuse operators.
        if (fp16) g_mt_f16_hits++;
        else g_mt_f32_hits++;
        return 1;
    }
}

int32_t marrow_metal_train_resnet_graph(const uint64_t *pairs, uint64_t count, const uint64_t *stats, uint64_t xh,
                                        uint64_t targets, uint64_t loss, uint64_t batch, uint64_t ci, uint64_t ch,
                                        uint64_t height, uint64_t width, uint64_t classes, float eps,
                                        float momentum, int32_t prec) {
    if (!mmg_compile_enabled()) return 0;
    if (!pairs || !stats || !g_mt_cb || count != 17 || !batch || !ci || !ch || !height || !width) return 0;
    @autoreleasepool {
        static NSArray *key, *plan;
        BOOL fp16 = prec == 2;
        NSArray *next = @[ @(batch), @(ci), @(ch), @(height), @(width), @(classes), @(eps), @(momentum), @(fp16) ];
        if (![key isEqual:next]) {
            key = next;
            plan = nil;
            @try {
                MPSGraph *g = [MPSGraph new];
                MPSGraphConvolution2DOpDescriptor *conv =
                    [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1
                                                                     strideInY:1
                                                               dilationRateInX:1
                                                               dilationRateInY:1
                                                                        groups:1
                                                                   paddingLeft:1
                                                                  paddingRight:1
                                                                    paddingTop:1
                                                                 paddingBottom:1
                                                                  paddingStyle:MPSGraphPaddingStyleExplicit
                                                                    dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                                                                 weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
                NSMutableArray *params = [NSMutableArray array], *state = [NSMutableArray array],
                               *updates = [NSMutableArray array];
                MtTensor (^param)(NSArray *) = ^MtTensor(NSArray *shape) {
                  MtTensor p = [g placeholderWithShape:shape dataType:MPSDataTypeFloat32 name:nil];
                  [params addObject:p];
                  return p;
                };
                MtTensor input = [g placeholderWithShape:@[ @(batch), @(ci), @(height), @(width) ]
                                                dataType:MPSDataTypeFloat32
                                                    name:nil];
                MtTensor labels = [g placeholderWithShape:@[ @(batch) ] dataType:MPSDataTypeInt32 name:nil];
                MtTensor x = [g transposeTensor:input dimension:1 withDimension:2 name:nil];
                x = [g transposeTensor:x dimension:2 withDimension:3 name:nil];
                MtTensor skip = nil;
                NSMutableArray *cache = [NSMutableArray array];
                NSUInteger n = batch * height * width;
                for (NSUInteger i = 0; i < 5; i++) {
                    MtTensor w = param(@[ @(ch), @(i ? ch : ci), @3, @3 ]);
                    MtTensor gamma = param(@[ @(ch) ]), bias = param(@[ @(ch) ]);
                    if (fp16) {
                        x = [g castTensor:x toType:MPSDataTypeFloat16 name:nil];
                        w = [g castTensor:w toType:MPSDataTypeFloat16 name:nil];
                    }
                    MtTensor before = x;
                    x = [g convolution2DWithSourceTensor:x weightsTensor:w descriptor:conv name:nil];
                    if (fp16) x = [g castTensor:x toType:MPSDataTypeFloat32 name:nil];
                    // NHWC already stores channels in the innermost dimension.
                    // Normalize one [N*H*W, C] view and reuse its statistics below.
                    x = [g reshapeTensor:x withShape:@[ @(n), @(ch) ] name:nil];
                    MtTensor mean = [g meanOfTensor:x axes:@[ @0 ] name:nil];
                    // Subtract the mean before squaring to avoid cancellation.
                    // Reducing the [batch, spatial, channel] view avoids the
                    // slow flat variance kernel on Apple Silicon.
                    MtTensor centered = [g subtractionWithPrimaryTensor:x secondaryTensor:mean name:nil];
                    MtTensor squares = [g squareWithTensor:centered name:nil];
                    squares = [g reshapeTensor:squares withShape:@[ @(batch), @(height * width), @(ch) ] name:nil];
                    MtTensor var = [g meanOfTensor:squares axes:@[ @0, @1 ] name:nil];
                    var = [g reshapeTensor:var withShape:mean.shape name:nil];
                    for (NSUInteger j = 0; j < 2; j++) {
                        MtTensor old = [g placeholderWithShape:@[ @(ch) ] dataType:MPSDataTypeFloat32 name:nil];
                        [state addObject:old];
                        float alpha = (j && n > 1) ? momentum * ((float)n / (n - 1)) : momentum;
                        MtTensor a = [g multiplicationWithPrimaryTensor:old
                                                        secondaryTensor:[g constantWithScalar:1 - momentum
                                                                                     dataType:MPSDataTypeFloat32]
                                                                   name:nil];
                        MtTensor b = [g multiplicationWithPrimaryTensor:(j ? var : mean)
                                                        secondaryTensor:[g constantWithScalar:alpha
                                                                                     dataType:MPSDataTypeFloat32]
                                                                   name:nil];
                        [updates addObject:[g additionWithPrimaryTensor:a secondaryTensor:b name:nil]];
                    }
                    MtTensor inv = [g reciprocalSquareRootWithTensor:
                                          [g additionWithPrimaryTensor:var
                                                       secondaryTensor:[g constantWithScalar:eps
                                                                                    dataType:MPSDataTypeFloat32]
                                                                  name:nil]
                                                                name:nil];
                    MtTensor normalized = [g multiplicationWithPrimaryTensor:centered
                                                             secondaryTensor:inv
                                                                        name:nil];
                    x = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:normalized
                                                                        secondaryTensor:gamma
                                                                                   name:nil]
                                     secondaryTensor:bias
                                                name:nil];
                    x = [g reshapeTensor:x withShape:@[ @(batch), @(height), @(width), @(ch) ] name:nil];
                    if (skip && i % 2 == 0) x = [g additionWithPrimaryTensor:x secondaryTensor:skip name:nil];
                    x = [g reLUWithTensor:x name:nil];
                    if (i % 2 == 0) skip = x;
                    [cache addObject:@[ before, w, x, inv, normalized ]];
                }
                MtTensor features = x;
                x = [g meanOfTensor:x axes:@[ @1, @2 ] name:nil];
                x = [g reshapeTensor:x withShape:@[ @(batch), @(ch) ] name:nil];
                x = mt_mm(g, x, param(@[ @(classes), @(ch) ]), fp16);
                x = [g additionWithPrimaryTensor:x secondaryTensor:param(@[ @(classes) ]) name:nil];
                MtTensor loss = mt_loss(g, x, labels, classes);
                // Differentiate the classifier and pooling with AD. Reuse dGamma and
                // dBeta in each normalization gradient to avoid duplicate reductions.
                NSMutableDictionary *grad = [[g gradientForPrimaryTensor:loss
                                                             withTensors:@[ params[15], params[16], features ]
                                                                    name:nil] mutableCopy];
                MtTensor dy = grad[features], ds = nil;
                NSArray *axes = @[ @0 ];
                for (NSInteger i = 4; i >= 0; i--) {
                    NSArray *saved = cache[i];
                    MtTensor src = saved[0], w = saved[1], inv = saved[3], normalized = saved[4];
                    MtTensor gamma = params[3 * i + 1];
                    // A residual branch rejoins the preceding block before its ReLU backward.
                    if (!(i % 2) && ds) dy = [g additionWithPrimaryTensor:dy secondaryTensor:ds name:nil];
                    dy = [g reLUGradientWithIncomingGradient:dy sourceTensor:saved[2] name:nil];
                    if (!(i % 2)) ds = dy;
                    dy = [g reshapeTensor:dy withShape:normalized.shape name:nil];
                    // dX = gamma * inv * (dy - (dBeta + normalized * dGamma) / n).
                    // Both reductions also supply the parameter gradients.
                    MtTensor dg = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:dy
                                                                               secondaryTensor:normalized
                                                                                          name:nil]
                                                       axes:axes
                                                       name:nil];
                    MtTensor db = [g reductionSumWithTensor:dy axes:axes name:nil];
                    MtTensor a = [g multiplicationWithPrimaryTensor:normalized secondaryTensor:dg name:nil];
                    a = [g additionWithPrimaryTensor:a secondaryTensor:db name:nil];
                    a = [g multiplicationWithPrimaryTensor:a
                                           secondaryTensor:[g constantWithScalar:1.0 / (double)n
                                                                        dataType:MPSDataTypeFloat32]
                                                      name:nil];
                    MtTensor dz = [g subtractionWithPrimaryTensor:dy secondaryTensor:a name:nil];
                    dz = [g multiplicationWithPrimaryTensor:dz
                                            secondaryTensor:[g multiplicationWithPrimaryTensor:gamma
                                                                               secondaryTensor:inv
                                                                                          name:nil]
                                                       name:nil];
                    grad[gamma] = [g reshapeTensor:dg withShape:gamma.shape name:nil];
                    grad[params[3 * i + 2]] = [g reshapeTensor:db withShape:gamma.shape name:nil];
                    dz = [g reshapeTensor:dz withShape:@[ @(batch), @(height), @(width), @(ch) ] name:nil];
                    if (fp16) dz = [g castTensor:dz toType:MPSDataTypeFloat16 name:nil];
                    // The RGB weight gradient is expensive with three channels.
                    // Zero extension leaves the original filter derivatives unchanged.
                    BOOL padChannels = !i && !fp16 && ci < 4;
                    if (padChannels) {
                        src = [g padTensor:src
                            withPaddingMode:MPSGraphPaddingModeConstant
                                leftPadding:@[ @0, @0, @0, @0 ]
                               rightPadding:@[ @0, @0, @0, @(4 - ci) ]
                              constantValue:0
                                       name:nil];
                    }
                    MtTensor dw =
                        [g convolution2DWeightsGradientWithIncomingGradientTensor:dz
                                                                     sourceTensor:src
                                                                      outputShape:(padChannels
                                                                                       ? @[ @(ch), @4, @3, @3 ]
                                                                                       : w.shape)
                                                                      forwardConvolutionDescriptor:conv
                                                                             name:nil];
                    if (padChannels) dw = [g sliceTensor:dw dimension:1 start:0 length:ci name:nil];
                    grad[params[3 * i]] = fp16 ? [g castTensor:dw toType:MPSDataTypeFloat32 name:nil] : dw;
                    if (i) {
                        // For stride one and symmetric padding, dX is a forward
                        // convolution with the spatially reversed, transposed kernel.
                        MtTensor flipped = [g reverseTensor:w axes:@[ @2, @3 ] name:nil];
                        flipped = [g transposeTensor:flipped dimension:0 withDimension:1 name:nil];
                        dy = [g convolution2DWithSourceTensor:dz weightsTensor:flipped descriptor:conv name:nil];
                        if (fp16) dy = [g castTensor:dy toType:MPSDataTypeFloat32 name:nil];
                    }
                }
                plan = mt_compile_step(g, @[ input, labels ], params, loss, 1.0f, state, updates, grad);
            } @catch (NSException *e) {
                return 0;
            }
        }
        if (!mt_encode_step(plan, pairs, count, xh, targets, loss, stats)) return 0;
        // Record one completed graph submission. The compiler may fuse operators.
        if (fp16)
            g_mt_f16_hits++;
        else
            g_mt_f32_hits++;
        return 1;
    }
}
