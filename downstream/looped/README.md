# Flash-Next recurrent adapter

From the repository root, use a dedicated CUDA build directory.

    export CUDA_VISIBLE_DEVICES=""
    cmake -S engine -B build/flash -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_GEOMETRY=flash_next -DAMPERE_LOOPED_FLASH_NEXT=ON \
      -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86-real \
      -DCMAKE_CUDA_FLAGS=-Xptxas=-v -DSTRATA_BUILD_CONVERSATION_TESTS=ON \
      -DSTRATA_BUILD_TESTS=ON
    cmake --build build/flash --target strata loop_adapter_test conversation_file_test
    ctest --test-dir build/flash -R '^(loop_adapter_test|conversation_file_test)$'
    c++ -std=c++20 -pthread -Iengine/include downstream/looped/identity_test.cpp \
      engine/src/core/conversation_file.cpp -o build/flash/identity_test
    build/flash/identity_test "$(mktemp -d)"

Use --loop-adapter PATH.safetensors --loop-passes 2 with the compatible
Flash-Next model. Leave batch off. The default geometry selection is unchanged.
The prompt follows the complete loop. Skipping the second pass loses its
prompt KV and can hurt retrieval. Per-request loop_passes=1 bypasses both
prompt and decode. Count this as a different configuration.

Disk sessions use the existing sampled model fingerprint (size and first
and last MiB per file), including the adapter and optional adjacent JSON.
Keep weights immutable. An equal-size edit in the middle can escape sampling.
Run real-model cache restore, greedy ID, tool, thinking and vision checks
before qualifying a profile.
