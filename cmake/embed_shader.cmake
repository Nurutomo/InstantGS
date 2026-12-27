file(READ "${INPUT}" bytes HEX)
# SPIR-V files produced by glslang are little-endian on all supported hosts.
string(REGEX REPLACE "(..)(..)(..)(..)" "0x\\4\\3\\2\\1u,\n" words "${bytes}")
file(WRITE "${OUTPUT}" "static constexpr std::uint32_t ${SYMBOL}[] = {\n${words}};\n")
