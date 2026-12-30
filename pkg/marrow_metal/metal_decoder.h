// Training on Metal 4. Bind existing master parameters and gradient outputs on each step.
#include "metal_decoder_kernels.h"

// Order of the saved activations in each layer. All other temporaries are shared.
enum {
    MdAttentionInput,
    MdAttentionInv,
    MdQuery,
    MdKey,
    MdValue,
    MdProbability,
    MdMerged,
    MdResidual,
    MdFeedInput,
    MdFeedInv,
    MdGate,
    MdUp,
    MdActivated,
    MdOutput,
    MdSlotCount
};

typedef id<MTLBuffer> MdBuffer;
typedef id<MTLComputePipelineState> MdPipeline;
typedef id<MTLComputeCommandEncoder> MdEncoder;
typedef struct {
    uint32_t batch, seq, heads, kv, hd, dim, hidden, vocab;
    float eps, theta, scale, loss_scale;
} MdShape;

API_AVAILABLE(macos(26.0))
static NSDictionary *md_pipelines(BOOL mixed) {
    static NSDictionary *compiled[2];
    static BOOL tried[2];
    if (tried[mixed]) return compiled[mixed];
    tried[mixed] = YES;
    NSError *err = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion4_0;
    opts.preprocessorMacros = @{@"MD_MIXED" : @(mixed ? 1 : 0)};
    id<MTLLibrary> lib = [g_device newLibraryWithSource:md_source options:opts error:&err];
    if (!lib) {
        fprintf(stderr, "marrow Metal 4 decoder unavailable: %s\n", err.localizedDescription.UTF8String);
        return nil;
    }
    NSMutableDictionary *table = [NSMutableDictionary dictionary];
    NSArray *kernels = @[
        @"proj",         @"dx",       @"dw",     @"att",      @"av",       @"at",        @"cast_w", @"embed",
        @"rms",          @"residual", @"swiglu", @"swiglu_b", @"rms_b",    @"sum_gamma", @"angles", @"split_rope",
        @"combine_rope", @"merge",    @"split",  @"causal",   @"causal_b", @"ce",        @"embed_b",
        @"qkv", @"ff", @"encoder_ff", @"encoder_sdpa", @"prefill_sdpa", @"add_norm", @"add_gelu", @"complete_softmax",
        @"pred_rms", @"pred_add", @"cs_load"
    ];
    static MarrowBinArchive md_arch[2];
    mm_archive_open(&md_arch[mixed], @"decoder_m4", md_source, mixed ? @"MD_MIXED=1" : @"MD_MIXED=0");
    for (NSString *name in kernels) {
        MdPipeline ps = mm_archive_pso(lib, &md_arch[mixed], name);
        if (!ps || ps.threadExecutionWidth != 32 || ps.maxTotalThreadsPerThreadgroup < 128) {
            fprintf(stderr, "marrow Metal 4 decoder unavailable: %s\n", [name UTF8String]);
            return nil;
        }
        table[name] = ps;
    }
    mm_archive_flush_one(&md_arch[mixed]);
    compiled[mixed] = table;
    return table;
}

// One SIMD group per square output tile. Keep the prefill and encoder
// dispatch dimensions in sync with their respective MPP descriptors.
static inline void md_linear_tile_mn(MdEncoder e, MdPipeline ps, MdBuffer x, MdBuffer w, MdBuffer y,
                                uint32_t m, uint32_t n, uint32_t k,
                                uint32_t tile_m, uint32_t tile_n, uint32_t threads) {
    uint32_t args[4] = {m, n, k, 1};
    [e setComputePipelineState:ps];
    [e setBuffer:x offset:0 atIndex:0];
    [e setBuffer:w offset:0 atIndex:1];
    [e setBuffer:y offset:0 atIndex:2];
    [e setBytes:args length:sizeof(args) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake((n + tile_n - 1) / tile_n, (m + tile_m - 1) / tile_m, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

static inline void md_linear_tile(MdEncoder e, MdPipeline ps, MdBuffer x, MdBuffer w, MdBuffer y,
                             uint32_t m, uint32_t n, uint32_t k, uint32_t tile) {
    md_linear_tile_mn(e, ps, x, w, y, m, n, k, tile, tile, 32);
}

static inline void md_mm(MdEncoder e, MdPipeline ps, MdBuffer a, MdBuffer b, MdBuffer c, uint32_t m, uint32_t n,
                         uint32_t k, uint32_t count, uint32_t repeat) {
    uint32_t args[4] = {m, n, k, repeat};
    [e setComputePipelineState:ps];
    [e setBuffer:a offset:0 atIndex:0];
    [e setBuffer:b offset:0 atIndex:1];
    [e setBuffer:c offset:0 atIndex:2];
    [e setBytes:args length:16 atIndex:3];
    uint32_t cols = count ? 32 : 64;
    [e dispatchThreadgroups:MTLSizeMake((n + cols - 1) / cols, (m + 31) / 32, count ? count : 1)
        threadsPerThreadgroup:MTLSizeMake(2 * cols, 1, 1)];
}

static inline void md_op(MdEncoder e, MdPipeline ps, NSUInteger length, const void *args, NSUInteger bytes,
                         MdBuffer const *buffers, NSUInteger count) {
    [e setComputePipelineState:ps];
    for (NSUInteger j = 0; j < count; j++)
        [e setBuffer:buffers[j] offset:0 atIndex:j];
    if (bytes) [e setBytes:args length:bytes atIndex:count];
    [e dispatchThreads:MTLSizeMake(length, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

#define MD_OP(name, n, args, size, ...)                                                                           \
    do {                                                                                                          \
        MdBuffer const entries[] = {__VA_ARGS__};                                                                 \
        md_op(e, ps[@ #name], n, args, size, entries, sizeof(entries) / sizeof(entries[0]));                      \
    } while (0)
#define MD_RUN(name, n, ...) MD_OP(name, n, &s, sizeof(s), __VA_ARGS__)
#define MD_VEC(name, n, ...) MD_OP(name, n, NULL, 0, __VA_ARGS__)

API_AVAILABLE(macos(26.0))
static int md_encode(const uint64_t *pairs, uint32_t layers, uint64_t tokens, uint64_t targets, uint64_t loss,
                     MdShape s, BOOL mixed) {
    NSDictionary *ps = md_pipelines(mixed);
    if (!ps) return 0;
    uint32_t rows = s.batch * s.seq, d = s.dim, f = s.hidden, kv = s.kv * s.hd, width = s.vocab;
    uint32_t channels = s.batch * s.heads, group = s.heads / s.kv;
    uint32_t size = rows * d, kv_size = rows * kv, scores = channels * s.seq * s.seq, inner = rows * f;
    uint32_t count = 3 + 9 * layers;
    NSUInteger elt = mixed ? 2 : 4;
    // All allocations are complete before command encoding. Rebind weights and IDs every step.
    NSArray *next =
        @[ @(mixed), @(layers), @(s.batch), @(s.seq), @(s.heads), @(s.kv), @(s.hd), @(d), @(f), @(width) ];
    if (![next isEqual:g_md_shape]) {
        g_md_workspace = [NSMutableArray array];
        g_md_shape = next;
    }
    // Use a single bounded workspace. If any buffer fails, encode nothing and
    // give MPSGraph the original inputs and optimizer state.
    __block NSUInteger remaining = MIN((NSUInteger)1 << 30, g_device.recommendedMaxWorkingSetSize / 4);
    __block NSUInteger slot = 0;
    __block BOOL failed = NO;
    MdBuffer (^reserve)(NSUInteger) = ^MdBuffer(NSUInteger n) {
      if (failed) return nil;
      if (!n || n > remaining) {
          g_md_shape = nil;
          g_md_workspace = nil;
          failed = YES;
          return nil;
      }
      remaining -= n;
      if (slot == g_md_workspace.count) {
          MdBuffer b = [g_device newBufferWithLength:n options:MTLResourceStorageModePrivate];
          if (!b) {
              g_md_workspace = nil;
              g_md_shape = nil;
              failed = YES;
              return nil;
          }
          [g_md_workspace addObject:b];
      }
      return g_md_workspace[slot++];
    };
    NSMutableArray *weights = [NSMutableArray array], *params = [NSMutableArray array],
                   *grads = [NSMutableArray array];
    NSMutableArray *states = [NSMutableArray array];
    uint32_t stride[] = {d, d * d, kv * d, kv * d, d * d, d, f * d, f * d, f * d};
    for (uint32_t j = 0; j < count; j++) {
        NSUInteger n = j == 0 || j == count - 1 ? d * width : j == count - 2 ? d : stride[(j - 1) % 9];
        MdBuffer p = mt_buf(pairs[2 * j]), g = mt_buf(pairs[2 * j + 1]);
        if (!p || !g || p.length < 4 * n || g.length < 4 * n) return 0;
        MdBuffer w = mixed && j && n > d ? reserve(elt * n) : p;
        if (!w) return 0;
        [params addObject:p];
        [grads addObject:g];
        [weights addObject:w];
    }
    MdBuffer x = reserve(4 * size), angles = reserve(4 * s.seq * s.hd);
    MdBuffer q = reserve(elt * size), k = reserve(elt * size), v = reserve(elt * size);
    MdBuffer out = reserve(elt * size), tmp = reserve(4 * size);
    MdBuffer a = reserve(elt * size), b = reserve(elt * size), c = reserve(elt * size);
    MdBuffer da = reserve(elt * size), dp = reserve(elt * scores);
    MdBuffer dy = reserve(4 * size), dyh = mixed ? reserve(elt * size) : dy;
    MdBuffer dg = reserve(elt * inner), du = reserve(elt * inner), ds = reserve(elt * inner);
    MdBuffer norm = reserve(elt * size), inv = reserve(4 * rows);
    MdBuffer logits = reserve(elt * rows * width), dl = reserve(elt * rows * width);
    if (failed) return 0;
    for (uint32_t i = 0; i < layers; i++) {
        NSUInteger bytes[MdSlotCount] = {
            [MdAttentionInput] = elt * size, [MdAttentionInv] = 4 * rows, [MdQuery] = elt * size,
            [MdKey] = elt * kv_size,         [MdValue] = elt * kv_size,   [MdProbability] = elt * scores,
            [MdMerged] = elt * size,         [MdResidual] = 4 * size,     [MdFeedInput] = elt * size,
            [MdFeedInv] = 4 * rows,          [MdGate] = elt * inner,      [MdUp] = elt * inner,
            [MdActivated] = elt * inner,     [MdOutput] = 4 * size};
        NSMutableArray *buffers = [NSMutableArray array];
        for (NSUInteger j = 0; j < MdSlotCount; j++) {
            MdBuffer buffer = reserve(bytes[j]);
            if (!buffer) return 0;
            [buffers addObject:buffer];
        }
        [states addObject:buffers];
    }
    MdBuffer ids = mt_buf(tokens), labels = mt_buf(targets), value = mt_buf(loss);
    if (!ids || !labels || !value || value.length < 4 || ids.length < 4 * rows || labels.length < 4 * rows)
        return 0;

    MdBuffer raw = reserve(4 * scores);
    if (!raw) return 0;
    MdEncoder e = mt_enc();
    if (!e) return 0;
    // Forward. Keep each rounded weight for the matching input gradient.
    MD_RUN(angles, s.seq * s.hd / 2, angles);
    MD_RUN(embed, size / 4, params[0], ids, x);
    for (uint32_t j = 1; j < count; j++) {
        if (weights[j] != params[j]) {
            NSUInteger n = j == count - 1 ? d * width : stride[(j - 1) % 9];
            MD_VEC(cast_w, n / 4, params[j], weights[j]);
        }
    }
    MdBuffer current = x;
    for (uint32_t i = 0; i < layers; i++) {
        NSArray *layer = states[i];
        uint32_t j = 1 + i * 9;
        MD_RUN(rms, rows * 32, current, params[j], layer[MdAttentionInput], layer[MdAttentionInv]);
        md_mm(e, ps[@"proj"], layer[MdAttentionInput], weights[j + 1], q, rows, d, d, 0, 1);
        md_mm(e, ps[@"proj"], layer[MdAttentionInput], weights[j + 2], k, rows, kv, d, 0, 1);
        md_mm(e, ps[@"proj"], layer[MdAttentionInput], weights[j + 3], v, rows, kv, d, 0, 1);
        MD_RUN(split_rope, size / 2, q, k, v, angles, layer[MdQuery], layer[MdKey], layer[MdValue]);
        md_mm(e, ps[@"att"], layer[MdQuery], layer[MdKey], raw, s.seq, s.seq, s.hd, channels, group);
        MD_RUN(causal, rows * s.heads * 32, raw, layer[MdProbability]);
        md_mm(e, ps[@"av"], layer[MdProbability], layer[MdValue], out, s.seq, s.hd, s.seq, channels, group);
        MD_RUN(merge, size / 4, out, layer[MdMerged]);
        md_mm(e, ps[@"proj"], layer[MdMerged], weights[j + 4], out, rows, d, d, 0, 1);
        MD_VEC(residual, size / 4, current, out, layer[MdResidual]);
        MD_RUN(rms, rows * 32, layer[MdResidual], params[j + 5], layer[MdFeedInput], layer[MdFeedInv]);
        md_mm(e, ps[@"proj"], layer[MdFeedInput], weights[j + 6], layer[MdGate], rows, f, d, 0, 1);
        md_mm(e, ps[@"proj"], layer[MdFeedInput], weights[j + 7], layer[MdUp], rows, f, d, 0, 1);
        MD_VEC(swiglu, inner / 4, layer[MdGate], layer[MdUp], layer[MdActivated]);
        md_mm(e, ps[@"proj"], layer[MdActivated], weights[j + 8], out, rows, d, f, 0, 1);
        MD_VEC(residual, size / 4, layer[MdResidual], out, layer[MdOutput]);
        current = layer[MdOutput];
    }
    MD_RUN(rms, rows * 32, current, params[count - 2], norm, inv);
    md_mm(e, ps[@"proj"], norm, weights[count - 1], logits, rows, width, d, 0, 1);
    marrow_metal_train_zero(loss, 1);
    MD_RUN(ce, rows * 32, logits, labels, dl, value);

    // Backward. Parameter gradients and the running residual stay in float.
    uint32_t n1[2] = {d, 1}, n2[2] = {d, 2}, n3[2] = {d, 3};
    md_mm(e, ps[@"dw"], dl, norm, grads[count - 1], width, d, rows, 0, 1);
    md_mm(e, ps[@"dx"], dl, weights[count - 1], a, rows, d, width, 0, 1);
    MD_OP(rms_b, rows * 32, n1, 8, current, params[count - 2], inv, a, a, a, dy, tmp);
    MD_RUN(sum_gamma, d * 32, tmp, grads[count - 2]);
    for (uint32_t i = layers; i > 0; i--) {
        NSArray *layer = states[i - 1];
        uint32_t j = 1 + (i - 1) * 9;
        if (mixed) MD_VEC(cast_w, size / 4, dy, dyh);
        md_mm(e, ps[@"dw"], dyh, layer[MdActivated], grads[j + 8], d, f, rows, 0, 1);
        md_mm(e, ps[@"dx"], dyh, weights[j + 8], ds, rows, f, d, 0, 1);
        MD_VEC(swiglu_b, inner / 4, layer[MdGate], layer[MdUp], ds, dg, du);
        md_mm(e, ps[@"dw"], dg, layer[MdFeedInput], grads[j + 6], f, d, rows, 0, 1);
        md_mm(e, ps[@"dw"], du, layer[MdFeedInput], grads[j + 7], f, d, rows, 0, 1);
        md_mm(e, ps[@"dx"], dg, weights[j + 6], a, rows, d, f, 0, 1);
        md_mm(e, ps[@"dx"], du, weights[j + 7], b, rows, d, f, 0, 1);
        MD_OP(rms_b, rows * 32, n2, 8, layer[MdResidual], params[j + 5], layer[MdFeedInv], a, b, b, dy, tmp);
        MD_RUN(sum_gamma, d * 32, tmp, grads[j + 5]);
        if (mixed) MD_VEC(cast_w, size / 4, dy, dyh);
        md_mm(e, ps[@"dw"], dyh, layer[MdMerged], grads[j + 4], d, d, rows, 0, 1);
        md_mm(e, ps[@"dx"], dyh, weights[j + 4], out, rows, d, d, 0, 1);
        MD_RUN(split, size / 4, out, da);
        md_mm(e, ps[@"at"], layer[MdProbability], da, v, s.seq, s.hd, s.seq, channels, 1);
        md_mm(e, ps[@"att"], da, layer[MdValue], raw, s.seq, s.seq, s.hd, channels, group);
        MD_RUN(causal_b, rows * s.heads * 32, layer[MdProbability], raw, dp);
        md_mm(e, ps[@"av"], dp, layer[MdKey], q, s.seq, s.hd, s.seq, channels, group);
        md_mm(e, ps[@"at"], dp, layer[MdQuery], k, s.seq, s.hd, s.seq, channels, 1);
        MD_RUN(combine_rope, size / 2, q, k, v, angles, a, b, c);
        md_mm(e, ps[@"dw"], a, layer[MdAttentionInput], grads[j + 1], d, d, rows, 0, 1);
        md_mm(e, ps[@"dw"], b, layer[MdAttentionInput], grads[j + 2], kv, d, rows, 0, 1);
        md_mm(e, ps[@"dw"], c, layer[MdAttentionInput], grads[j + 3], kv, d, rows, 0, 1);
        md_mm(e, ps[@"dx"], a, weights[j + 1], q, rows, d, d, 0, 1);
        md_mm(e, ps[@"dx"], b, weights[j + 2], k, rows, d, kv, 0, 1);
        md_mm(e, ps[@"dx"], c, weights[j + 3], v, rows, d, kv, 0, 1);
        MdBuffer input = i == 1 ? x : states[i - 2][MdOutput];
        MD_OP(rms_b, rows * 32, n3, 8, input, params[j], layer[MdAttentionInv], q, k, v, dy, tmp);
        MD_RUN(sum_gamma, d * 32, tmp, grads[j]);
    }
    marrow_metal_train_zero(pairs[1], d * width);
    MD_RUN(embed_b, size, dy, ids, grads[0]);
    g_mt_mpp_hits++;
    if (mixed)
        g_mt_f16_hits++;
    else
        g_mt_f32_hits++;
    return 1;
}
#include "metal_encoder.h"
#include "metal_prefill.h"
#undef MD_VEC
#undef MD_RUN
#undef MD_OP
