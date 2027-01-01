#pragma once
#include <filesystem>
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

inline bool hasAvx2() { return IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE); }

inline std::filesystem::path modulePath(HMODULE module)
{
	wchar_t path[MAX_PATH];
	return {path, path + GetModuleFileNameW(module, path, MAX_PATH)};
}

inline std::filesystem::path executablePath() { return modulePath(nullptr); }

inline std::filesystem::path libraryPath(const void* function)
{
	HMODULE module;
	GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
		static_cast<const wchar_t*>(function), &module);
	return modulePath(module);
}
#else
#include <dlfcn.h>

inline bool hasAvx2() { return __builtin_cpu_supports("avx2"); }

inline std::filesystem::path executablePath() { return std::filesystem::read_symlink("/proc/self/exe"); }

inline std::filesystem::path libraryPath(const void* function)
{
	Dl_info library;
	dladdr(function, &library);
	return library.dli_fname;
}
#endif
