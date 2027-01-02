"""Trusted child bootstrap, started with python -I -S -B, no inherited credentials."""

import ctypes as c
import os
import resource
import sys

lib = c.CDLL(None, use_errno=True)
sec = c.CDLL("libseccomp.so.2")
sec.seccomp_init.restype = c.c_void_p
ctx = c.c_void_p(sec.seccomp_init(0x00050001))
if not ctx:
    raise OSError("seccomp")
for name in (
    "read write close fstat newfstatat stat lstat openat open readlink readlinkat access faccessat "
    "lseek getdents64 getcwd mmap mprotect munmap mremap madvise brk futex rt_sigreturn rt_sigaction "
    "rt_sigprocmask sigaltstack getrandom getpid gettid getuid geteuid getgid getegid arch_prctl "
    "clock_gettime clock_nanosleep gettimeofday time exit exit_group prlimit64 getrusage fcntl "
    "ioctl pread64 sched_yield uname"
).split():
    n = sec.seccomp_syscall_resolve_name(name.encode())
    if n < 0 or sec.seccomp_rule_add(ctx, 0x7FFF0000, n, 0):
        raise OSError(name)
for what, limit in (
    (resource.RLIMIT_AS, 512 << 20),
    (resource.RLIMIT_CPU, 2),
    (resource.RLIMIT_FSIZE, 1 << 20),
    (resource.RLIMIT_NOFILE, 32),
    (resource.RLIMIT_CORE, 0),
    (resource.RLIMIT_NPROC, 0),
):
    resource.setrlimit(what, (limit, limit))
if lib.unshare(0x40000000) != 0:
    raise OSError(c.get_errno(), "netns")
os.chroot(sys.argv[1])
os.chdir("/")
os.setgroups([])
os.setgid(65534)
os.setuid(65534)
if lib.prctl(38, 1, 0, 0, 0) or sec.seccomp_load(ctx):
    raise OSError("sandbox")
os.write(2, b"READY\n")
code = sys.argv[2]
sys.argv = ["main.py"]
exec(compile(code, "main.py", "exec"), {"__name__": "__main__", "__file__": "main.py"})
