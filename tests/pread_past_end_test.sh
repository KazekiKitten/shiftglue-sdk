#!/usr/bin/env bash
# Runs the Switch's pread (src/core/switch_libc_supplement.c) on a PC against a file whose read() does what libnx's
# fsdev_read_safe does: 4 KB steps, and no stop when a step gives 0 bytes. A request past the end of the file would then
# never return; the test ends it after 100 empty steps and fails.
#   bash tests/pread_past_end_test.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d)
trap 'rm -r "$out"' EXIT

cat > "$out/test.c" <<'EOF'
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

typedef int Mutex;
static Mutex g_band;
static Mutex* Band(int fd) { (void)fd; return &g_band; }
static void mutexLock(Mutex* m) { if ((*m)++) { puts("FAILED: locked twice"); exit(1); } }
static void mutexUnlock(Mutex* m) { --*m; }

#define FILE_SIZE 10000
static unsigned char g_file[FILE_SIZE];
static off_t g_pos;

static off_t test_lseek(int fd, off_t offset, int whence) {
  (void)fd;
  g_pos = whence == SEEK_SET ? offset : whence == SEEK_CUR ? g_pos + offset : FILE_SIZE + offset;
  return g_pos;
}

static ssize_t test_read(int fd, void* buf, size_t len) {
  (void)fd;
  size_t done = 0;
  int empty = 0;
  while (len > 0) {
    size_t step = len > 0x1000 ? 0x1000 : len;
    const size_t left = g_pos < FILE_SIZE ? (size_t)(FILE_SIZE - g_pos) : 0;
    if (step > left) step = left;
    memcpy((char*)buf + done, g_file + g_pos, step);
    g_pos += step;
    done += step;
    len -= step;
    if (!step && ++empty == 100) { puts("FAILED: read past the end of the file, it never returns"); exit(1); }
  }
  return (ssize_t)done;
}

#define lseek test_lseek
#define read test_read
#define pread switch_pread
#include "pread.inc"

static void Check(off_t offset, size_t len, ssize_t expected) {
  static unsigned char buf[3 * FILE_SIZE];
  memset(buf, 0xEE, sizeof(buf));
  g_pos = 123;
  const ssize_t got = pread(3, buf, len, offset);
  const size_t n = got > 0 ? (size_t)got : 0;
  if (got != expected || (n && memcmp(buf, g_file + offset, n)) || buf[n] != 0xEE || g_pos != 123 || g_band) {
    printf("FAILED: %zu bytes at %lld gave %zd, expected %zd\n", len, (long long)offset, got, expected);
    exit(1);
  }
}

int main(void) {
  for (int i = 0; i < FILE_SIZE; ++i) g_file[i] = (unsigned char)(i * 7 + i / 256);
  Check(0, 100, 100);
  Check(0, FILE_SIZE, FILE_SIZE);
  Check(1000, 2 * FILE_SIZE, FILE_SIZE - 1000);  // over the end, more than one step
  Check(FILE_SIZE - 1, 0x800, 1);
  Check(FILE_SIZE, 0x800, 0);
  Check(FILE_SIZE + 5, 0x800, 0);
  Check(50, 0, 0);
  Check(-1, 10, -1);
  puts("pread past the end: all passed");
}
EOF

awk '/^ssize_t pread\(/{p=1} p{print} p&&/^}/{exit}' "$here/../src/core/switch_libc_supplement.c" > "$out/pread.inc"
[ -s "$out/pread.inc" ] || { echo "FAILED: pread not found in switch_libc_supplement.c"; exit 1; }
"${CC:-cc}" -std=gnu11 -Wall -Wextra -Werror -O1 "$out/test.c" -o "$out/test"
"$out/test"
