// Build this standalone test with ARC and the same frameworks as marrow_metal.
#import "../pkg/marrow_metal/metal_shim.m"
#include <assert.h>

static void check_output(uint64_t graph, uint64_t ptr, float expected) {
    float values[16];
    assert(!marrow_mg_run_once(graph, ptr, values, 16, NULL));
    for (int i = 0; i < 16; i++) assert(values[i] == expected);
}

static void test_stack(int half) {
    uint64_t graph, x, w, intermediate, result;
    float values[16];
    for (int i = 0; i < 16; i++) values[i] = 2.0f;
    assert(!marrow_mg_create(half, 256, 256, &graph));
    MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)graph;
    int32_t (*upload)(uint64_t, const float *, uint64_t, uint64_t *) =
        half ? marrow_mg_upload_f16_from_f32 : marrow_mg_upload_f32;
    assert(!upload(graph, values, 16, &x));
    assert(!upload(graph, values, 1, &w));
    assert(!upload(graph, values, 16, &intermediate));
    assert(!upload(graph, values, 16, &result));
    assert(!marrow_mg_add_conv2d_mps(graph, x, w, 0, intermediate,
        1, 1, 4, 4, 1, 1, 1, 4, 4, 1, 1, 0, 0, 1, 1, 1, 0, 0));
    assert(!marrow_mg_add_conv2d_mps(graph, intermediate, w, 0, result,
        1, 1, 4, 4, 1, 1, 1, 4, 4, 1, 1, 0, 0, 1, 1, 1, 0, 0));
    check_output(graph, result, 8);
    assert(g->stack_end == 2);
    for (int i = 0; i < 16; i++) values[i] = 3.0f;
    if (half) assert(!marrow_mg_update_f16_from_f32(graph, x, values, 16));
    else assert(!marrow_mg_update_f32(graph, x, values, 16));
    check_output(graph, result, 12);
    assert(g->stack_end == 2);
    check_output(graph, intermediate, 6);
    if (half) assert(!marrow_mg_update_f16_from_f32(graph, w, values, 1));
    else assert(!marrow_mg_update_bytes(graph, w, (const uint8_t *)values, sizeof(float)));
    assert(!g->stack_end);
    check_output(graph, result, 27);
    marrow_mg_destroy(graph);
}

// A tiny decoder with identity projections. Replaying after swapping token IDs
// must read new embeddings. Updating the final norm must force a native replay.
static void test_transformer(int half) {
    uint64_t h, w, ids, proj, norm;
    float table[16*16] = {0}, ones[16];
    int64_t indices[2] = {0,1};
    for (int i=0; i<16; i++) {
        table[i*16+i] = 1;
        ones[i] = 1;
    }
    assert(!marrow_mg_create(half, 4096, 4096, &h));
    MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)h;
    int32_t (*upload)(uint64_t, const float *, uint64_t, uint64_t *) =
        half ? marrow_mg_upload_f16_from_f32 : marrow_mg_upload_f32;
    assert(!upload(h, table, 256, &w));
    assert(!upload(h, table, 256, &proj));
    assert(!upload(h, ones, 16, &norm));
    assert(!marrow_mg_upload_bytes(h, (const uint8_t *)indices, sizeof(indices), &ids));
    uint64_t x = g->arena_handle, a = x+256, b = x+512, q = x+768, y = x+1024;
    assert(!marrow_mg_add_simple(h, MMG_OP_EMBEDDING, w, ids, x, 0, 2,16,0,0,0,0));
    assert(!marrow_mg_add_simple(h, MMG_OP_RMSNORM, x, norm, a, 0, 2,16,1,0,0,1e-5f));
    assert(!marrow_mg_add_gemm(h,0,1,2,16,16,a,proj,b,0,0));
    assert(!marrow_mg_add_ext(h,MMG_OP_PERMUTE4D,b,q,0,32,1,1,2,16,0,0,0,0,32,16,16,1,0,0));
    assert(!marrow_mg_add_sdpa(h,q,q,q,y,g->scratch_handle,1,1,2,2,16,0,0.25f));
    assert(!marrow_mg_add_simple(h, MMG_OP_COPY, y, b, 0, 0, 32,0,0,0,0,0));
    assert(!marrow_mg_add_simple(h, MMG_OP_RMSNORM, b, norm, x, 0, 2,16,1,0,0,1e-5f));
    assert(!marrow_mg_add_gemm(h,0,1,2,16,16,x,proj,a,0,0));
    float original[32], changed[32], native[32];
    assert(!marrow_mg_run_once(h,a,original,32,NULL));
    assert(g->stack_begin == 1 && g->stack_end == 7);
    assert(original[0] > 3.9f && original[17] > 3.9f);
    indices[0] = 1;
    indices[1] = 0;
    assert(!marrow_mg_update_bytes(h,ids,(uint8_t *)indices,sizeof(indices)));
    assert(!marrow_mg_run_once(h,a,changed,32,NULL));
    assert(g->stack_end == 7);
    for (int i=0; i<32; i++) assert(fabsf(changed[i]-original[i^16]) < 0.001f);
    if (half) assert(!marrow_mg_update_f16_from_f32(h,norm,ones,16));
    else assert(!marrow_mg_update_f32(h,norm,ones,16));
    assert(!g->stack_end);
    assert(!marrow_mg_run_once(h,a,native,32,NULL));
    for (int i=0; i<32; i++) assert(fabsf(changed[i]-native[i]) < (half ? 0.01f : 1e-4f));
    marrow_mg_destroy(h);
}

// Three distinct projections share an activation. Mutating V after compilation
// must discard all cached projections, including slices with an unchanged input.
static void test_packed_qkv(void) API_AVAILABLE(macos(15.0)) {
    uint64_t h, w, ids, proj[3], norm;
    float table[16*16] = {0}, ones[16];
    int64_t indices[2] = {0,1};
    for (int i=0; i<16; i++) {
        table[i*16+i] = 1;
        ones[i] = 1;
    }
    assert(!marrow_mg_create(1, 8192, 4096, &h));
    MarrowMetalGraph *g = (MarrowMetalGraph *)(uintptr_t)h;
    assert(!marrow_mg_upload_f16_from_f32(h, table, 256, &w));
    assert(!marrow_mg_upload_f16_from_f32(h, ones, 16, &norm));
    assert(!marrow_mg_upload_bytes(h, (const uint8_t *)indices, sizeof(indices), &ids));
    uint64_t x = g->arena_handle, a = x+256, b = x+512, c = x+768, q = x+1024, y = x+2048;
    assert(!marrow_mg_add_simple(h, MMG_OP_EMBEDDING, w, ids, x, 0, 2,16,0,0,0,0));
    assert(!marrow_mg_add_simple(h, MMG_OP_RMSNORM, x, norm, a, 0, 2,16,1,0,0,1e-5f));
    for (int j=0; j<3; j++) {
        assert(!marrow_mg_upload_f16_from_f32(h, table, 256, &proj[j]));
        assert(!marrow_mg_add_gemm(h,0,1,2,16,16,a,proj[j],b,0,0));
        assert(!marrow_mg_add_simple(h,MMG_OP_COPY,b,c,0,0,32,0,0,0,0,0));
        assert(!marrow_mg_add_ext(h,MMG_OP_PERMUTE4D,c,q+256*j,0,32,1,1,2,16,0,0,0,0,32,16,16,1,0,0));
    }
    assert(!marrow_mg_add_sdpa(h,q,q+256,q+512,y,g->scratch_handle,1,1,2,2,16,0,0.25f));
    assert(!marrow_mg_add_simple(h,MMG_OP_COPY,y,b,0,0,32,0,0,0,0,0));
    assert(!marrow_mg_add_simple(h,MMG_OP_RMSNORM,b,norm,x,0,2,16,1,0,0,1e-5f));
    assert(!marrow_mg_add_gemm(h,0,1,2,16,16,x,w,a,0,0));
    float original[32], updated[32];
    assert(!marrow_mg_run_once(h,a,original,32,NULL));
    assert(g->stack_end == 14 && g->packed_projections == 1);
    assert(original[0] > 3.9f && original[17] > 3.9f);
    for (int i=0; i<16; i++) table[i*16+i] = -1;
    assert(!marrow_mg_update_f16_from_f32(h,proj[2],table,256));
    assert(!g->stack_end);
    assert(!marrow_mg_run_once(h,a,updated,32,NULL));
    for (int i=0; i<32; i++) assert(fabsf(original[i]+updated[i]) < 0.01f);
    marrow_mg_destroy(h);
}

int main(void) {
    @autoreleasepool {
        uint64_t h = 0;
        float data[65] = {0};
        assert(!marrow_metal_train_alloc(256, &h));
        assert(!marrow_metal_train_h2d_f32(h, data, 64));
        assert(marrow_metal_train_d2h_f32(data, h, 65) == -2);
        assert(marrow_metal_train_h2d_f32(h, data, 65) == -2);
        marrow_metal_train_free(h);
        assert(marrow_metal_train_d2h_f32(data, h, 1) == -1);
        test_stack(0);
        test_stack(1);
        if (@available(macOS 15.0, *)) {
            test_transformer(0);
            test_transformer(1);
            test_packed_qkv();
        }
        puts("Metal stack PASS");
    }
    return 0;
}
