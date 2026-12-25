/*
 * Native-host unit test for regular-file bounce-buffered I/O
 *
 * Copyright 2026 elfuse contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises io_bounce_read() and io_bounce_write() directly against real
 * regular files and MAP_SHARED mappings. Reproducing the live APFS krwlock
 * deadlock against backupd requires colliding with a Time Machine snapshot and
 * panics the host via watchdogd after 120s on an unfixed binary, so this suite
 * validates the safe, deterministic invariants instead:
 * - multi-chunk round-trips between APFS MAP_SHARED mappings and regular files
 * - positional vs non-positional cursor semantics
 * - zero-length fd validation, negative offsets, and signed off_t overflow
 * - truncated MAP_SHARED overlay SIGBUS recovery reporting EFAULT
 */

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "host-test-util.h"

#include "syscall/io.h"
#include "syscall/signal.h"

#define TEST_MULTI_CHUNK_LEN (200U * 1024U)
#define TEST_PAGE_LEN (16U * 1024U)

static int make_temp_file(void)
{
    char path[] = "/tmp/elfuse-bounce-test-XXXXXX";
    int fd = mkstemp(path);
    if (fd >= 0)
        unlink(path);
    return fd;
}

static void fill_pattern(uint8_t *buf, size_t len, uint8_t seed)
{
    for (size_t i = 0; i < len; i++)
        buf[i] = (uint8_t) ((seed + (i & 0xffU)) ^ ((i >> 8) & 0xffU));
}

int main(void)
{
    signal_init();

    int fd = make_temp_file();
    host_check(fd >= 0, "open temp file", "mkstemp failed");
    if (fd < 0)
        return host_summary("test-io-bounce-host");

    /* Zero-length transfers still validate fd and offset. */
    uint8_t dummy = 0;
    errno = 0;
    host_check(io_bounce_write(fd, &dummy, 0, 0, false) == 0,
               "write count=0 valid fd", "expected 0");
    host_check(io_bounce_read(fd, &dummy, 0, 0, true) == 0,
               "pread count=0 valid fd", "expected 0");
    errno = 0;
    host_check(io_bounce_read(-1, &dummy, 0, 0, false) == -1 && errno == EBADF,
               "read count=0 invalid fd", "expected -1/EBADF");
    errno = 0;
    host_check(
        io_bounce_write(fd, &dummy, 0, -1, true) == -1 && errno == EINVAL,
        "pwrite count=0 negative offset", "expected -1/EINVAL");

    /* Negative offset guards on nonzero positional calls. */
    errno = 0;
    host_check(
        io_bounce_write(fd, &dummy, 1, -4, true) == -1 && errno == EINVAL,
        "pwrite negative offset", "expected -1/EINVAL");
    errno = 0;
    host_check(io_bounce_read(fd, &dummy, 1, -4, true) == -1 && errno == EINVAL,
               "pread negative offset", "expected -1/EINVAL");

    /* Multi-chunk write and read round-trip (crosses 64 KiB bounce size). */
    uint8_t *src = malloc(TEST_MULTI_CHUNK_LEN);
    uint8_t *dst = calloc(1, TEST_MULTI_CHUNK_LEN);
    host_check(src != NULL && dst != NULL, "alloc test buffers",
               "malloc failed");

    fill_pattern(src, TEST_MULTI_CHUNK_LEN, 0x37);

    ssize_t nw = io_bounce_write(fd, src, TEST_MULTI_CHUNK_LEN, 0, false);
    host_check(nw == (ssize_t) TEST_MULTI_CHUNK_LEN,
               "non-positional multi-chunk write", "short or failed write");
    host_check(lseek(fd, 0, SEEK_CUR) == (off_t) TEST_MULTI_CHUNK_LEN,
               "write advances cursor", "cursor mismatch");

    /* Positional read at offset 0 must leave cursor unchanged. */
    ssize_t nr = io_bounce_read(fd, dst, TEST_MULTI_CHUNK_LEN, 0, true);
    host_check(nr == (ssize_t) TEST_MULTI_CHUNK_LEN &&
                   memcmp(src, dst, TEST_MULTI_CHUNK_LEN) == 0,
               "positional multi-chunk read matches", "data mismatch");
    host_check(lseek(fd, 0, SEEK_CUR) == (off_t) TEST_MULTI_CHUNK_LEN,
               "pread leaves cursor unchanged", "cursor moved");

    /* Short read at EOF returns exact remaining bytes. */
    memset(dst, 0, 128);
    nr =
        io_bounce_read(fd, dst, 128, (off_t) (TEST_MULTI_CHUNK_LEN - 17), true);
    host_check(
        nr == 17 && memcmp(src + TEST_MULTI_CHUNK_LEN - 17, dst, 17) == 0,
        "short read at EOF", "expected 17 matching bytes");

    /* Positional write at offset 4096 must not move cursor. */
    uint8_t patch[64];
    fill_pattern(patch, sizeof(patch), 0xa5);
    nw = io_bounce_write(fd, patch, sizeof(patch), 4096, true);
    host_check(nw == (ssize_t) sizeof(patch), "positional write",
               "short or failed pwrite");
    host_check(lseek(fd, 0, SEEK_CUR) == (off_t) TEST_MULTI_CHUNK_LEN,
               "pwrite leaves cursor unchanged", "cursor moved");

    /* Large offset overflow check must fail cleanly without wrapping. */
    errno = 0;
    nw = io_bounce_write(fd, src, TEST_MULTI_CHUNK_LEN, INT64_MAX - 10, true);
    host_check(nw == -1 && (errno == EINVAL || errno == EFBIG),
               "pwrite offset overflow", "expected -1/(EINVAL|EFBIG)");

    /* MAP_SHARED APFS file backing (mirrors g->shm_fd) <-> regular file. */
    int slab_fd = make_temp_file();
    int out_fd = make_temp_file();
    host_check(slab_fd >= 0 && out_fd >= 0, "open slab and out files",
               "mkstemp failed");
    if (slab_fd >= 0 && out_fd >= 0) {
        host_check(ftruncate(slab_fd, (off_t) TEST_MULTI_CHUNK_LEN) == 0,
                   "size slab file", "ftruncate failed");
        uint8_t *slab = mmap(NULL, TEST_MULTI_CHUNK_LEN, PROT_READ | PROT_WRITE,
                             MAP_SHARED, slab_fd, 0);
        host_check(slab != MAP_FAILED, "mmap MAP_SHARED slab", "mmap failed");
        if (slab != MAP_FAILED) {
            fill_pattern(slab, TEST_MULTI_CHUNK_LEN, 0x5c);
            msync(slab, TEST_MULTI_CHUNK_LEN, MS_SYNC);
            (void) madvise(slab, TEST_MULTI_CHUNK_LEN, MADV_DONTNEED);

            nw = io_bounce_write(out_fd, slab, TEST_MULTI_CHUNK_LEN, 0, true);
            host_check(nw == (ssize_t) TEST_MULTI_CHUNK_LEN,
                       "write from MAP_SHARED slab", "short or failed write");

            memset(slab, 0, TEST_MULTI_CHUNK_LEN);
            nr = io_bounce_read(out_fd, slab, TEST_MULTI_CHUNK_LEN, 0, true);
            host_check(nr == (ssize_t) TEST_MULTI_CHUNK_LEN,
                       "read into MAP_SHARED slab", "short or failed read");

            fill_pattern(dst, TEST_MULTI_CHUNK_LEN, 0x5c);
            host_check(memcmp(slab, dst, TEST_MULTI_CHUNK_LEN) == 0,
                       "MAP_SHARED round-trip bytes match", "data mismatch");

            /* Truncating the backing file causes SIGBUS on host memcpy;
             * HOST_SIGBUS_GUARD must convert it cleanly to EFAULT.
             */
            host_check(ftruncate(slab_fd, 0) == 0, "truncate slab to zero",
                       "ftruncate failed");
            errno = 0;
            nw = io_bounce_write(out_fd, slab, TEST_PAGE_LEN, 0, false);
            host_check(nw == -1 && errno == EFAULT,
                       "truncated MAP_SHARED write returns EFAULT",
                       "expected -1/EFAULT");

            errno = 0;
            nr = io_bounce_read(out_fd, slab, TEST_PAGE_LEN, 0, true);
            host_check(nr == -1 && errno == EFAULT,
                       "truncated MAP_SHARED read returns EFAULT",
                       "expected -1/EFAULT");

            munmap(slab, TEST_MULTI_CHUNK_LEN);
        }
    }
    if (slab_fd >= 0)
        close(slab_fd);
    if (out_fd >= 0)
        close(out_fd);

    free(src);
    free(dst);
    close(fd);
    return host_summary("test-io-bounce-host");
}
