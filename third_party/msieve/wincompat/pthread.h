/* Minimal pthread API used by Msieve (common/thread.c), implemented with native Win32.
 * No POSIX runtime DLL is needed. Linux uses its system pthread implementation.
 */
#pragma once
#include <windows.h>
#include <process.h>
#include <stdlib.h>
#include <errno.h>
typedef HANDLE pthread_t;
typedef CRITICAL_SECTION pthread_mutex_t;
typedef CONDITION_VARIABLE pthread_cond_t;
static inline int pthread_mutex_init(pthread_mutex_t *m, const void *a) { (void)a; InitializeCriticalSection(m); return 0; }
static inline int pthread_mutex_destroy(pthread_mutex_t *m) { DeleteCriticalSection(m); return 0; }
static inline int pthread_mutex_lock(pthread_mutex_t *m) { EnterCriticalSection(m); return 0; }
static inline int pthread_mutex_unlock(pthread_mutex_t *m) { LeaveCriticalSection(m); return 0; }
static inline int pthread_cond_init(pthread_cond_t *c, const void *a) { (void)a; InitializeConditionVariable(c); return 0; }
static inline int pthread_cond_destroy(pthread_cond_t *c) { (void)c; return 0; }
static inline int pthread_cond_signal(pthread_cond_t *c) { WakeConditionVariable(c); return 0; }
static inline int pthread_cond_broadcast(pthread_cond_t *c) { WakeAllConditionVariable(c); return 0; }
static inline int pthread_cond_wait(pthread_cond_t *c, pthread_mutex_t *m) { return SleepConditionVariableCS(c,m,INFINITE) ? 0 : EINVAL; }
struct gnfs_thread_start { void *(*fn)(void *); void *arg; };
static unsigned __stdcall gnfs_thread_entry(void *p) {
    struct gnfs_thread_start start = *(struct gnfs_thread_start *)p;
    free(p); start.fn(start.arg); return 0;
}
static inline int pthread_create(pthread_t *t, const void *attrs, void *(*fn)(void *), void *arg) {
    (void)attrs; struct gnfs_thread_start *s = malloc(sizeof(*s));
    if (!s) return ENOMEM;
    s->fn=fn; s->arg=arg;
    *t=(HANDLE)_beginthreadex(NULL,0,gnfs_thread_entry,s,0,NULL);
    if (!*t) { free(s); return EAGAIN; } return 0;
}
static inline int pthread_join(pthread_t t, void **value) {
    DWORD status=WaitForSingleObject(t,INFINITE);
    if(status!=WAIT_OBJECT_0) return EINVAL;
    CloseHandle(t); if(value) *value=NULL; return 0;
}
