/* Both paged backends rebuild their device tables from these host rows on
 * every step. Drop whole tail pages here, retaining a partial page for the
 * next append. Its unused tail is invisible to attention at the new position. */
int32_t marrow_run_kv_batch_truncate_slot(uint64_t handle, uint64_t slot, uint64_t keep) {
#ifdef __APPLE__
    MetalKvPagedPool *p = mp_get_pool(handle);
    const uint64_t page_size = METAL_KV_PAGE_TOKENS;
#else
    CudaKvPagedPool *p = kv_get_paged(handle);
    const uint64_t page_size = CUDA_KV_PAGE_TOKENS;
#endif
    if (!p || slot >= p->max_batch || keep > p->h_slot_pos[slot]) return -1;
    const uint64_t first = (keep + page_size - 1u) / page_size;
    const uint64_t end = (p->h_slot_pos[slot] + page_size - 1u) / page_size;
    int32_t *row = p->h_block_table + slot * p->max_blocks_per_seq;
    for (uint64_t i = first; i < end; ++i) {
        const int32_t page = row[i];
        if (page < 0 || (uint64_t)page >= p->total_pages || !p->h_page_refcount[page]) return -1;
        p->h_page_refcount[page] -= 1u;
        if (!p->h_page_refcount[page]) p->pages_used -= 1u;
        row[i] = -1;
    }
    p->h_slot_pos[slot] = (uint32_t)keep;
    return 0;
}
