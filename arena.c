#include "arena.h"

#define ARENA_BASE_POS (sizeof(memory_arena))
#define ARENA_ALIGN (sizeof(void *))

memory_arena *arena_create (u64 reserve_size, u64 commit_size) {
    u32 pagesize = platform_get_pagesize();

    reserve_size = ALIGN_UP_POW2(reserve_size, pagesize);
    commit_size = ALIGN_UP_POW2(commit_size, pagesize);

    void *raw_mem = platform_memory_reserve(reserve_size);
    if (raw_mem == NULL)
        return NULL;

    if (!platform_memory_commit(raw_mem, commit_size)) {
        platform_memory_release(raw_mem, reserve_size);
        return NULL;
    }

    memory_arena *arena = (memory_arena *)raw_mem;

    arena->reserve_size = reserve_size;
    arena->commit_size = commit_size;
    arena->pos = ARENA_BASE_POS;
    arena->commit_pos = commit_size;

    return arena;
}

void arena_destroy (memory_arena *arena) {
    platform_memory_release(arena, arena->reserve_size);
}

void *arena_push (memory_arena *arena, u64 size, b32 non_zero) {
    u64 pos_aligned = ALIGN_UP_POW2(arena->pos, ARENA_ALIGN);
    u64 new_pos = pos_aligned + size;

    if (new_pos > arena->reserve_size) 
        return NULL;

    if (new_pos > arena->commit_pos) {
        u64 new_commit_pos = new_pos;
        new_commit_pos += arena->commit_size - 1;
        new_commit_pos -= new_commit_pos % arena->commit_size;
        new_commit_pos = MIN(new_commit_pos, arena->reserve_size);

        u8 *mem = (u8 *)arena + arena->commit_pos;
        u64 commit_size = new_commit_pos - arena->commit_pos;

        if (!platform_memory_commit(mem, commit_size))
            return NULL;

        arena->commit_pos = new_commit_pos;
    }

    arena->pos = new_pos;

    u8 *out = (u8 *)arena + pos_aligned;
    
    if (!non_zero)
        memset(out, 0, size);

    return out;
}

void arena_pop (memory_arena *arena, u64 size) {
    size = MIN(size, arena->pos - ARENA_BASE_POS);
    arena->pos -= size;
}

void arena_pop_to (memory_arena *arena, u64 pos) {
    u64 size = pos < arena->pos ? arena->pos - pos : 0;
    arena_pop(arena, size);
}

void arena_clear (memory_arena *arena) {
    arena_pop_to(arena, ARENA_BASE_POS);
}

memory_arena_temp arena_temp_begin (memory_arena *arena) {
    return (memory_arena_temp){
        .arena = arena,
        .start_pos = arena->pos
    };
}

void arena_temp_end (memory_arena_temp temp) {
    arena_pop_to(temp.arena, temp.start_pos);
}

static __thread memory_arena *_scratch_arenas[2] = {NULL, NULL};

memory_arena_temp arena_scratch_get (memory_arena **conflicts, u32 num_conflicts) {
    i32 scratch_index = -1;

    for (i32 i = 0; i < 2; ++i) {
        b32 conflict_found = false;

        for (u32 j = 0; j < num_conflicts; ++j) {
            if (_scratch_arenas[i] == conflicts[j]) {
                conflict_found = true;
                break;
            }
        }

        if (!conflict_found) {
            scratch_index = i;
            break;
        }
    }

    if (scratch_index == -1)
        return (memory_arena_temp){0};

    memory_arena **selected = &_scratch_arenas[scratch_index];

    if (*selected == NULL)
        *selected = arena_create(MiB(64), MiB(1));

    return arena_temp_begin(*selected);
}

void arena_scratch_release (memory_arena_temp scratch) {
    arena_temp_end(scratch);
}

#if defined(__linux__)

#include <unistd.h>
#include <sys/mman.h>

u32 platform_get_pagesize (void) {
    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) 
        return 4096;

    return (u32)page_size;
}

void *platform_memory_reserve (u64 size) {
    void *ret = mmap(NULL, size, PROT_NONE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
    
    if (ret == MAP_FAILED)
        return NULL;

    return ret;
}

b32 platform_memory_commit (void *ptr, u64 size) {
    int ret = mprotect(ptr, size, PROT_READ | PROT_WRITE);
    return ret == 0;
}

b32 platform_memory_decommit (void *ptr, u64 size) {
    int adv_ret = madvise(ptr, size, MADV_DONTNEED);
    int prot_ret = mprotect(ptr, size, PROT_NONE);
    return (adv_ret == 0) && (prot_ret == 0);
}

b32 platform_memory_release (void *ptr, u64 size) {
    int ret = munmap(ptr, size);
    return ret == 0;
}

#elif defined(_WIN32)

#include <windows.h>

u32 platform_get_pagesize (void) {
    SYSTEM_INFO system_info = {0};
    GetSystemInfo(&system_info);

    return system_info.dwPageSize;
}

void *platform_memory_reserve (u64 size) {
    return VirtualAlloc(NULL, size, MEM_RESERVE, PAGE_READWRITE);
}

b32 platform_memory_commit (void *ptr, u64 size) {
    void *ret = VirtualAlloc(ptr, size, MEM_COMMIT, PAGE_READWRITE);
    return ret != NULL;
}

b32 platform_memory_decommit (void *ptr, u64 size) {
    return VirtualFree(ptr, size, MEM_DECOMMIT);
}

b32 platform_memory_release (void *ptr, u64 size) {
    return VirtualFree(ptr, size, MEM_RELEASE);
}

#endif
