// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// External dice plug-in for one exact XG build, 2.10.199.2658.
// Only the dedicated Python-launched instance has a request channel.
#include <windows.h>
#include <cstdio>
#include <cstring>
#include <cstdint>
#ifndef _M_IX86
#error Build this plug-in for x86.
#endif
#pragma comment(linker, "/EXPORT:Dice=_Dice@0")
extern "C" int __stdcall Dice() { return 0; }  // leave dice generation to XG

struct Slot {
    DWORD kind;
    unsigned char data[2184];
};
struct Batch {
    DWORD count, status;
    Slot slots[32];
};
static_assert(sizeof(Batch) == 70024);

static char session[64];
static constexpr uintptr_t checker = 0x9d9510, cube = 0x9d87d0;
static bool compatible() {
    if ((uintptr_t)GetModuleHandleW(nullptr) != 0x400000) return false;
    return !memcmp((void*)checker, "\x55\x8b\xec\x81\xc4\x08\xf6\xff\xff\x53\x56\x57\x89\x4d\xf4\x89",16)
        && !memcmp((void*)cube, "\x55\x8b\xec\x81\xc4\x04\xf0\xff\xff\x50\x81\xc4\xa0\xfd\xff\xff",16)
        && !memcmp((void*)0x9d3f12,"TEngineThread",13);
}

static uintptr_t engine() {
    auto ptr = *reinterpret_cast<uintptr_t volatile*>(0xa127dc);
    if (!ptr) return 0;
    auto obj = *reinterpret_cast<uintptr_t volatile*>(ptr);
    if (!obj || *reinterpret_cast<uintptr_t*>(obj) != 0x9d2000) return 0;
    return obj;
}

// Delphi register convention (Self, Thread, var E). Remaining arguments
// are pushed left to right and popped by the callee. Use XG's default
// checker search interval and force the requested cube depth.
static void evaluate(uintptr_t self, Slot& slot) {
    void* record = slot.data;
    if (slot.kind == 1) {
        __asm {
            push 0
            push 0
            mov eax, self
            mov edx, 1
            mov ecx, record
            mov esi, 09d9510h
            call esi
        }
    } else {
        __asm {
            push 1
            mov eax, self
            mov edx, 1
            mov ecx, record
            mov esi, 09d87d0h
            call esi
        }
    }
}

static DWORD run(Batch* batch, HANDLE request, HANDLE done) {
    if (!compatible()) return 2;
    for (int i=0; !engine() && i<600; ++i) Sleep(50);
    if (!engine()) return 3;
    batch->status = 0;
    SetEvent(done);
    while (WaitForSingleObject(request, INFINITE) == WAIT_OBJECT_0) {
        DWORD count = batch->count;
        if (!count || count > 32) return 4;
        for (DWORD i=0; i<count; ++i) {
            auto obj = engine();
            if (!obj || *reinterpret_cast<volatile BYTE*>(obj+0x90c)
                     || *reinterpret_cast<volatile BYTE*>(obj+0x928)) return 5;
            Slot& slot = batch->slots[i];
            if (slot.kind != 1 && slot.kind != 2) return 6;
            evaluate(obj, slot);
        }
        batch->status = 0;
        SetEvent(done);
    }
    return 7;
}

static DWORD WINAPI worker(void*) {
    char name[96];
    sprintf_s(name, "Local\\XG-%s",session);
    HANDLE mapping = OpenFileMappingA(FILE_MAP_WRITE, FALSE, name);
    if (!mapping) return 1;
    auto batch = (Batch*)MapViewOfFile(mapping, FILE_MAP_WRITE,0,0,sizeof(Batch));
    sprintf_s(name, "Local\\XG-%s-request",session);
    HANDLE request = OpenEventA(SYNCHRONIZE,FALSE,name);
    sprintf_s(name, "Local\\XG-%s-done",session);
    HANDLE done = OpenEventA(EVENT_MODIFY_STATE,FALSE,name);
    if (batch && request && done) {
        __try {
            batch->status = run(batch,request,done);
        } __except(EXCEPTION_EXECUTE_HANDLER) {
            batch->status = GetExceptionCode();
        }
        SetEvent(done);
    }
    if (batch) UnmapViewOfFile(batch);
    CloseHandle(mapping);
    if (request) CloseHandle(request);
    if (done) CloseHandle(done);
    return 0;
}

BOOL WINAPI DllMain(HINSTANCE, DWORD why, void*) {
    if (why == DLL_PROCESS_ATTACH &&
        GetEnvironmentVariableA("XG_LOCAL_ANALYSIS_SESSION",session,sizeof session) == 32) {
        HANDLE thread = CreateThread(nullptr, 8*1024*1024, worker, nullptr,
                                     STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
        if (thread) CloseHandle(thread);
    }
    return TRUE;
}
