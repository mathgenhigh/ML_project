#pragma once 

#include "defines.h" 

typedef struct memory_arena {
    u64 reserve_size;  
    u64 commit_size;   
    u64 commit_pos;     
    u64 pos;
} memory_arena;

typedef struct memory_arena_temp {
    memory_arena *arena;
    u64 start_pos;
} memory_arena_temp;

#define PUSH_STRUCT(arena, T)      (T *)arena_push((arena), sizeof(T), false)
#define PUSH_STRUCT_NZ(arena, T)   (T *)arena_push((arena), sizeof(T), true)
#define PUSH_ARRAY(arena, T, n)    (T *)arena_push((arena), sizeof(T) * (n), false)
#define PUSH_ARRAY_NZ(arena, T, n) (T *)arena_push((arena), sizeof(T) * (n), true)

memory_arena *arena_create (u64 reserve_size, u64 commit_size);
void arena_destroy (memory_arena *arena);

void *arena_push (memory_arena *arena, u64 size, b32 non_zero);
void arena_pop (memory_arena *arena, u64 size);
void arena_pop_to (memory_arena *arena, u64 pos);
void arena_clear (memory_arena *arena);

memory_arena_temp arena_temp_begin (memory_arena *arena);
void arena_temp_end (memory_arena_temp temp);

memory_arena_temp arena_scratch_get (memory_arena **conflicts, u32 num_conflicts);
void arena_scratch_release (memory_arena_temp scratch);

u32 platform_get_pagesize (void);

void *platform_memory_reserve (u64 size);
b32 platform_memory_commit (void *ptr, u64 size);
b32 platform_memory_decommit (void *ptr, u64 size);
b32 platform_memory_release (void *ptr, u64 size);
