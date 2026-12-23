# ReXGlue SDK fork with the Horizon (Nintendo Switch) layer

This is a fork of the [ReXGlue SDK](https://github.com/rexglue/rexglue-sdk) v0.10.0 (commit `c94f5eb`) used by the
Sonic Adventure 2 Xbox 360 to Nintendo Switch static-recompilation port (it came from masseffect-nx's fork, with the
fixes of the other ports). `patches/rexglue-sdk-v0.10.0.patch` at the root of the repository is the whole fork as one
diff against upstream. It adds:

- **Horizon layer** (`src/**/*_switch.*`, `src/ui/switch_*.cpp`, `src/input/switch/`, `src/audio/switch/`,
  `cmake/rexglue_switch.cmake`, `switch_compat/`): guest memory, exception handling, clock, threading, filesystem,
  input, audio, presentation and performance profile for devkitA64 + libnx. The Horizon layer is by StevensND (nfsmw-nx).
- **Codegen options** of the `rexglue` tool that shrink and speed up the recompiled C++ (arguments passed in
  registers, "diet" lowerings of single PPC instructions, registers as C++ locals, sharded registration, and so on).
  They are selected from the game's TOML configuration; see `src/codegen/codegen_flags.*` and
  `include/rex/codegen/config.h`.
- Console tuning of the Vulkan graphics backend, XMA audio, the VFS read caches and the kernel I/O path. The cvars
  added by the fork are prefixed `sa2_` (for example `sa2_io_ranges_mb`).

## Third-party sources

`thirdparty/` is git submodules. The Switch build also needs this fork's FFmpeg changes (the Switch configuration, the
WMV3 decoder, the FFT/MDCT table cache and an XMA frame flush), which are a patch on the pinned FFmpeg:

    git submodule update --init --depth 1 --jobs 8
    git -C thirdparty/FFmpeg apply ../../patches/ffmpeg-0604b46-switch.patch

## Host code generator

    cmake -S . -B out/host -G Ninja -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++
    cmake --build out/host --target rexglue

## Building FH1-nx with it

FH1-nx (https://github.com/KazekiKitten/fh1-nx, `docs/building.md`) expects this repository next to it as `sdk-fh1nx`,
with the FFmpeg patch above applied. Its `tools/codegen_post.sh` also reads the game's images, which the generator
writes when it is asked to:

    mkdir -p out/images
    REXGLUE_DUMP_IMAGE=out/images/default_image.bin ../sdk-fh1nx/out/linux-amd64/Release/rexglue \
        --log-level info --log-file out/codegen.log codegen config/rexglue/fh1_manifest.toml

## Licensing

BSD-3-Clause, see `LICENSE`. All upstream and third-party copyright notices are kept intact. The original upstream
README is in `README.upstream.md`.
